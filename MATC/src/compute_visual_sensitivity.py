"""MATC: Visual Representation Jacobian Energy Omega^Z via Hutchinson-Rademacher (Eqs. 11, 27-29).

Measures how strongly each ViT MLP channel changes the normalized visual representation
Z_tilde_v(I) across ALL representation directions (including directions unobserved by the
current task's text readout):

    F_{s, q}^Z = (1 / e_ch) * E_{I ~ D_s, u ~ Unif({-1, +1})} [ || grad_{v_q} <u, vec(Z_tilde_v(I))> ||_2^2 ]
               = (1 / e_ch) * E_{I ~ D_s} [ || D_tilde_q(I) ||_F^2 ]

Runs ONLY through `model.visual` (zero LLM forward/backward, zero text generation),
making it fast and lightweight even on 15 GB GPUs. Stores one float32 scalar per ViT MLP
channel (< 1 MB on disk across the entire stream), which aggregates cleanly to any
channel bundle size B_ch at selection time.

Launch:
  python src/compute_visual_sensitivity.py --model_path ... --data_path ... --image_folder ... --out ...
  torchrun --nproc_per_node=$NGPU src/compute_visual_sensitivity.py ...
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (REPO_ROOT, os.path.join(REPO_ROOT, "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch
import torch.distributed as dist

from src.matc_utils import (
    ModuleUnitGroup,
    collect_shapes_from_model,
    discover_vision_unit_groups,
    get_visual_module,
    is_vision_mlp_param,
    reduce_tensor_to_channels,
)
from src.matc_visual import (
    compute_image_token_splits,
    extract_visual_tensors,
    normalize_visual_features,
)


def compute_visual_sensitivity_from_batches(
    model: torch.nn.Module,
    image_batches: Iterable[Tuple[torch.Tensor, torch.Tensor]],
    num_rademacher: int = 2,
    delta_z: float = 1e-6,
    seed: int = 0,
    device: Optional[torch.device] = None,
    distributed: bool = False,
    rank: int = 0,
    log_every: int = 32,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Estimate per-channel visual Jacobian Frobenius energy F_q^Z on a stream of image batches.

    Args:
        model:           HF VLM (or its visual module directly).
        image_batches:   Iterable yielding `(pixel_values, image_grid_thw)` tuples.
                         Each batch may contain 1 image (lowest variance, Eq. 29) or
                         multiple images (still unbiased under independent Rademacher u).
        num_rademacher:  Number of Rademacher probes K_rad per batch.
        delta_z:         Stabilizer in token unit normalization (Eq. 27).
        seed:            RNG seed for Rademacher sign vectors (offset by rank).
        device:          Compute device (inferred from model params if None).
        distributed:     Whether torch.distributed is active for all_reduce.
        rank:            Process rank for logging / RNG offset.

    Returns:
        (per_channel_F, stats_meta):
          per_channel_F: `{group_id: FloatTensor(num_channels,)}` giving
                         `(1 / elems_per_channel) * E_I[||D_tilde_q(I)||_F^2]` per ViT MLP channel.
          stats_meta:    summary dictionary (`n_images`, `num_rademacher`, `mean_F`, `num_channels`).
    """
    if num_rademacher < 1:
        raise ValueError(f"num_rademacher must be >= 1, got {num_rademacher}")

    visual = get_visual_module(model)
    if visual is None:
        raise RuntimeError("Could not locate `visual` submodule on model.")

    vis_shapes = collect_shapes_from_model(model, branch="vision")
    groups: List[ModuleUnitGroup] = discover_vision_unit_groups(vis_shapes, bundle_size=1)
    if not groups:
        raise RuntimeError("No eligible ViT MLP parameters found on model.")

    eligible_names = {spec.name for grp in groups for spec in grp.tensors}
    params = dict(model.named_parameters())

    # Save previous requires_grad state so we restore cleanly if called in-process
    prev_req_grad = {n: p.requires_grad for n, p in params.items()}
    for n, p in params.items():
        p.requires_grad_(n in eligible_names)

    if device is None:
        device = next(visual.parameters()).device
    vis_dtype = next(visual.parameters()).dtype
    merge_size = int(getattr(visual, "spatial_merge_size", 1))

    # Accumulators in fp64 on CPU per ViT MLP block channel
    accum: Dict[str, torch.Tensor] = {
        grp.group_id: torch.zeros(grp.num_channels, dtype=torch.float64)
        for grp in groups
    }

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed) + 10007 * int(rank))

    n_images = 0
    n_batches = 0
    t0 = time.time()

    was_training = visual.training
    visual.train()  # ensures backward-compatible path (e.g. gradient checkpointing)

    try:
        for batch_idx, (pixel_values, image_grid_thw) in enumerate(image_batches):
            if pixel_values is None or image_grid_thw is None:
                continue
            pv = pixel_values.to(device=device, dtype=vis_dtype)
            thw = image_grid_thw.to(device=device)
            batch_n_img = int(thw.shape[0])
            if batch_n_img == 0:
                continue

            for _ in range(num_rademacher):
                for n in eligible_names:
                    params[n].grad = None

                vis_out = visual(pv, grid_thw=thw)
                pooler, deepstack = extract_visual_tensors(vis_out)
                splits = compute_image_token_splits(thw, merge_size, pooler.shape[0])
                norm_branches = normalize_visual_features(pooler, deepstack, splits, delta_z=delta_z)

                # Scalar Hutchinson probe h = sum_b <u_b, norm_branch_b>
                probe_scalar = torch.zeros((), dtype=torch.float32, device=device)
                for nb in norm_branches:
                    # Rademacher {-1, +1} uniform signs
                    u = torch.empty(nb.shape, dtype=torch.float32, device=device).bernoulli_(0.5, generator=gen)
                    u = u.mul_(2.0).sub_(1.0)
                    probe_scalar = probe_scalar + (nb * u).sum()

                probe_scalar.backward()

                with torch.no_grad():
                    for grp in groups:
                        ch_sq = torch.zeros(grp.num_channels, dtype=torch.float64)
                        for spec in grp.tensors:
                            g = params[spec.name].grad
                            if g is not None:
                                g_sq = g.detach().float().pow(2).cpu()
                                ch_sq = ch_sq + reduce_tensor_to_channels(g_sq, spec).double()
                        accum[grp.group_id].add_(ch_sq)

                del vis_out, pooler, deepstack, norm_branches, probe_scalar

            n_images += batch_n_img
            n_batches += 1
            if rank == 0 and log_every > 0 and (n_batches % log_every == 0):
                print(
                    f"[visual_sens] rank0 processed {n_images} images "
                    f"({num_rademacher} probes/img), {time.time() - t0:.1f}s",
                    flush=True,
                )
    finally:
        for n in eligible_names:
            params[n].grad = None
        for n, req in prev_req_grad.items():
            params[n].requires_grad_(req)
        visual.train(was_training)

    # Distributed reduction across ranks
    n_t = torch.tensor([float(n_images)], dtype=torch.float64, device=device)
    if distributed and dist.is_available() and dist.is_initialized():
        dist.all_reduce(n_t)
    n_total_images = int(round(n_t.item()))

    per_channel_F: Dict[str, torch.Tensor] = {}
    weighted_sum = 0.0
    total_params = 0

    denom_probes = max(float(n_total_images) * float(num_rademacher), 1.0)
    for grp in groups:
        acc = accum[grp.group_id]
        if distributed and dist.is_available() and dist.is_initialized():
            acc_dev = acc.to(device)
            dist.all_reduce(acc_dev)
            acc = acc_dev.cpu()
            del acc_dev
        # Divide by (n_images * K_rad * elems_per_channel) -> exact per-param Frobenius energy Eq. (29)
        f_ch = (acc / (denom_probes * float(grp.elems_per_channel))).float()
        per_channel_F[grp.group_id] = f_ch
        weighted_sum += float(f_ch.double().sum().item()) * float(grp.elems_per_channel)
        total_params += grp.num_channels * grp.elems_per_channel

    mean_F = weighted_sum / max(float(total_params), 1.0)
    meta = {
        "n_images": n_total_images,
        "num_rademacher": int(num_rademacher),
        "delta_z": float(delta_z),
        "mean_F": mean_F,
        "num_groups": len(groups),
        "num_channels": sum(g.num_channels for g in groups),
        "total_vision_mlp_params": total_params,
    }
    return per_channel_F, meta


def load_vlm_for_visual(path: str, dtype: torch.dtype, attn: str) -> torch.nn.Module:
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(path)
    if cfg.model_type == "qwen3_vl":
        from transformers import Qwen3VLForConditionalGeneration as Cls
    elif cfg.model_type == "qwen3_vl_moe":
        from transformers import Qwen3VLMoeForConditionalGeneration as Cls
    elif cfg.model_type == "qwen2_5_vl":
        from transformers import Qwen2_5_VLForConditionalGeneration as Cls
    else:
        from transformers import Qwen2VLForConditionalGeneration as Cls
    return Cls.from_pretrained(path, dtype=dtype, attn_implementation=attn)


def _iter_dataset_image_batches(
    ds,
    processor,
    indices: List[int],
    batch_size: int = 1,
):
    """Yield `(pixel_values, image_grid_thw)` directly from dataset images (no text gen)."""
    buf_imgs = []
    for i in indices:
        item = ds[i]
        imgs = item.get("images", None)
        if not imgs:
            continue
        for img in imgs:
            buf_imgs.append(img)
            if len(buf_imgs) >= batch_size:
                enc = processor.image_processor(images=buf_imgs, return_tensors="pt")
                yield enc["pixel_values"], enc["image_grid_thw"]
                buf_imgs = []
    if buf_imgs:
        enc = processor.image_processor(images=buf_imgs, return_tensors="pt")
        yield enc["pixel_values"], enc["image_grid_thw"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute MATC visual Jacobian energy Omega^Z (Eqs. 11, 27-29).")
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--data_path", required=True)
    ap.add_argument("--image_folder", required=True)
    ap.add_argument("--prompt_path", default="src/dataset/prompts_2.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prev_omega_z", default=None, help="Previous cumulative omega_z_{t-1}.pt")
    ap.add_argument("--weight", type=float, default=1.0, help="Scalar weight (e.g. gamma_0 for pretrained anchor F_0^Z)")
    ap.add_argument("--num_samples", type=int, default=256, help="Number of samples n_F")
    ap.add_argument("--num_rademacher", type=int, default=2, help="Number of Rademacher probes K_rad per batch")
    ap.add_argument("--batch_size", type=int, default=1, help="Images per ViT forward/backward (1 = lowest variance)")
    ap.add_argument("--delta_z", type=float, default=1e-6)
    ap.add_argument("--image_min_pixels", type=int, default=128 * 32 * 32)
    ap.add_argument("--image_max_pixels", type=int, default=512 * 32 * 32)
    ap.add_argument("--disable_flash_attn2", action="store_true")
    ap.add_argument("--normalize_per_task", action="store_true",
                    help="Rescale each task's F^Z to mean 1 before accumulating (App. C.2)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from transformers import AutoProcessor
    from src.dataset.grpo_dataset import GRPODataset
    from src.params import DataArguments

    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    use_cuda = torch.cuda.is_available()
    if distributed:
        dist.init_process_group("nccl" if use_cuda else "gloo")
        rank, world = dist.get_rank(), dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
    else:
        rank, world, local_rank = 0, 1, 0

    if use_cuda:
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    else:
        device = torch.device("cpu")
        dtype = torch.float32

    t0 = time.time()
    attn_impl = "sdpa" if (args.disable_flash_attn2 or not use_cuda) else "flash_attention_2"
    model = load_vlm_for_visual(args.model_path, dtype, attn_impl).to(device)
    model.config.use_cache = False

    processor = AutoProcessor.from_pretrained(
        args.model_path,
        min_pixels=args.image_min_pixels,
        max_pixels=args.image_max_pixels,
    )
    data_args = DataArguments(
        data_path=args.data_path,
        prompt_path=args.prompt_path,
        image_folder=args.image_folder,
        image_min_pixels=args.image_min_pixels,
        image_max_pixels=args.image_max_pixels,
    )
    ds = GRPODataset(data_path=args.data_path, processor=processor, data_args=data_args, model_id=args.model_path)

    idx = list(range(len(ds)))
    random.Random(args.seed).shuffle(idx)
    idx = idx[: min(args.num_samples, len(idx))]
    my_idx = idx[rank::world]

    batches = _iter_dataset_image_batches(ds, processor, my_idx, batch_size=args.batch_size)
    cur_F, stats_meta = compute_visual_sensitivity_from_batches(
        model=model,
        image_batches=batches,
        num_rademacher=args.num_rademacher,
        delta_z=args.delta_z,
        seed=args.seed,
        device=device,
        distributed=distributed,
        rank=rank,
    )

    if rank == 0:
        prev = None
        if args.prev_omega_z and os.path.exists(args.prev_omega_z):
            prev = torch.load(args.prev_omega_z, map_location="cpu", weights_only=True)

        mean_F = stats_meta["mean_F"]
        scale = float(args.weight) * ((1.0 / max(mean_F, 1e-38)) if args.normalize_per_task else 1.0)
        omega_z: Dict[str, torch.Tensor] = {}
        for gid, f_ch in cur_F.items():
            val = (f_ch.float() * scale).cpu()
            if prev is not None and gid in prev["omega_z"]:
                val = val + prev["omega_z"][gid].float()
            omega_z[gid] = val

        prev_means = list(prev["meta"].get("mean_F_per_task", [])) if prev is not None else []
        n_tasks = (prev["meta"].get("n_tasks", 0) + 1) if prev is not None else 1
        meta = {
            **stats_meta,
            "model_path": args.model_path,
            "data_path": args.data_path,
            "weight": float(args.weight),
            "normalize_per_task": bool(args.normalize_per_task),
            "mean_F_per_task": prev_means + [mean_F],
            "n_tasks": n_tasks,
            "seconds": time.time() - t0,
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        torch.save({"omega_z": omega_z, "meta": meta}, args.out)
        print(f"[visual_sens] saved {args.out}: {meta}")

    if distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
