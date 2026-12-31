"""IAT-CL: Fisher of the task-t policy on the ticket-eligible LLM weights (Sec. 5.1).

  F_t = E_{x ~ D_t^train, y ~ pi_{theta_t}(.|x), temperature T} [ (grad_theta log pi(y|x))^2 ]

Per-sample gradients (one backward per rollout), sequence log-prob with logits / T,
exactly the policy that GSPO trains.  Omega_t = F_t / mean(F_t) so every task has
the same total weight; the cumulative Omega_{<=t} = Omega_{<t} + Omega_t is saved.

Launch:  torchrun --nproc_per_node=$NGPU src/compute_fisher.py ...
"""
import argparse
import os
import random
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (REPO_ROOT, os.path.join(REPO_ROOT, "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch
import torch.distributed as dist
from transformers import AutoConfig, AutoProcessor, GenerationConfig

from src.iat_utils import is_ticket_eligible
from src.matc_utils import is_matc_eligible, is_vision_mlp_param
from src.params import DataArguments
from src.dataset.grpo_dataset import GRPODataset


def load_model(path, dtype, attn):
    cfg = AutoConfig.from_pretrained(path)
    if cfg.model_type == "qwen3_vl":
        from transformers import Qwen3VLForConditionalGeneration as C
    elif cfg.model_type == "qwen3_vl_moe":
        from transformers import Qwen3VLMoeForConditionalGeneration as C
    elif cfg.model_type == "qwen2_5_vl":
        from transformers import Qwen2_5_VLForConditionalGeneration as C
    else:
        from transformers import Qwen2VLForConditionalGeneration as C
    return C.from_pretrained(path, dtype=dtype, attn_implementation=attn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--data_path", required=True)
    ap.add_argument("--image_folder", required=True)
    ap.add_argument("--prompt_path", default="src/dataset/prompts_2.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prev_fisher", default=None)
    ap.add_argument("--num_samples", type=int, default=256)
    ap.add_argument("--gen_batch", type=int, default=16)
    ap.add_argument("--max_new_tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--image_min_pixels", type=int, default=128 * 32 * 32)
    ap.add_argument("--image_max_pixels", type=int, default=512 * 32 * 32)
    ap.add_argument("--disable_flash_attn2", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--normalize_per_task", action="store_true",
                    help="old behaviour: rescale each task's Fisher to mean 1 before accumulating")
    ap.add_argument("--include_vision_mlp", action="store_true",
                    help="MATC: also compute diagonal behavioral Fisher Omega^pi on eligible ViT MLP params")
    args = ap.parse_args()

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
    else:  # CPU fallback, only meant for smoke tests
        device = torch.device("cpu")
    torch.manual_seed(args.seed + rank)
    # bf16 only on GPUs with native support (sm80+); torch.cuda.is_bf16_supported() is also True on T4 via emulation.
    if use_cuda:
        dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    else:
        dtype = torch.bfloat16
    model = load_model(args.model_path, dtype,
                       "sdpa" if args.disable_flash_attn2 else "flash_attention_2").to(device)
    model.config.use_cache = False
    names = []
    branch_mode = "both" if args.include_vision_mlp else "text"
    for n, p in model.named_parameters():
        eligible = is_matc_eligible(n, tuple(p.shape), branch=branch_mode) if args.include_vision_mlp else is_ticket_eligible(n, tuple(p.shape))
        if eligible:
            p.requires_grad_(True)
            names.append(n)
        else:
            p.requires_grad_(False)
    params = dict(model.named_parameters())
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    processor = AutoProcessor.from_pretrained(args.model_path, min_pixels=args.image_min_pixels,
                                              max_pixels=args.image_max_pixels)
    tok = processor.tokenizer
    data_args = DataArguments(data_path=args.data_path, prompt_path=args.prompt_path,
                              image_folder=args.image_folder, image_min_pixels=args.image_min_pixels,
                              image_max_pixels=args.image_max_pixels)
    ds = GRPODataset(data_path=args.data_path, processor=processor, data_args=data_args, model_id=args.model_path)

    idx = list(range(len(ds)))
    random.Random(args.seed).shuffle(idx)
    idx = idx[: min(args.num_samples, len(idx))]
    my_idx = idx[rank::world]

    eos_ids = model.generation_config.eos_token_id
    eos_ids = set(eos_ids if isinstance(eos_ids, (list, tuple)) else [eos_ids])
    eos_ids.add(tok.eos_token_id)
    gen_cfg = GenerationConfig(
        max_new_tokens=args.max_new_tokens, do_sample=True, temperature=args.temperature,
        top_p=1.0, top_k=0, repetition_penalty=1.0,
        pad_token_id=tok.pad_token_id, bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id,
    )

    F = {n: torch.zeros(params[n].shape, dtype=torch.float32, device="cpu") for n in names}
    n_done, tok_count = 0, 0
    t0 = time.time()

    def chat(prompts, pad):
        kw = dict(conversation=prompts, add_generation_prompt=True, tokenize=True,
                  return_tensors="pt", return_dict=True)
        if pad:
            kw.update(padding=True, padding_side="left")
        return processor.apply_chat_template(**kw)

    for bstart in range(0, len(my_idx), args.gen_batch):
        items = [ds[i] for i in my_idx[bstart: bstart + args.gen_batch]]
        prompts = [it["prompt"] for it in items]

        # ---- 1) on-policy rollouts (same sampling params as GSPO training) ----
        model.eval()
        enc = chat(prompts, pad=True).to(device)
        with torch.no_grad():
            out = model.generate(**enc, generation_config=gen_cfg, use_cache=True, disable_compile=True)
        completions = out[:, enc["input_ids"].shape[1]:].cpu()
        del enc, out

        # ---- 2) per-sample gradient of the sequence log-prob ----
        model.train()
        for prompt, comp in zip(prompts, completions):
            comp = comp.tolist()
            cut = next((j for j, t in enumerate(comp) if t in eos_ids), None)
            comp = comp[: cut + 1] if cut is not None else comp
            comp = [t for t in comp if t != tok.pad_token_id or t in eos_ids]
            if len(comp) == 0:
                continue
            single = chat([prompt], pad=False).to(device)
            p_ids = single["input_ids"]
            c_ids = torch.tensor([comp], dtype=p_ids.dtype, device=device)
            ids = torch.cat([p_ids, c_ids], dim=1)
            inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "use_cache": False,
                      "logits_to_keep": c_ids.shape[1] + 1}
            for k in ("pixel_values", "image_grid_thw", "pixel_attention_mask", "image_sizes", "token_type_ids"):
                if k in single:
                    inputs[k] = single[k]
            logits = model(**inputs).logits[:, :-1, :]
            logits = logits[:, -c_ids.shape[1]:, :].float() / args.temperature
            logp = torch.log_softmax(logits, dim=-1).gather(-1, c_ids.unsqueeze(-1)).sum()
            logp.backward()
            with torch.no_grad():
                for n in names:
                    g = params[n].grad
                    if g is not None:
                        g_cpu = g.detach().float().cpu()
                        F[n].addcmul_(g_cpu, g_cpu)
                        params[n].grad = None
            n_done += 1
            tok_count += c_ids.shape[1]
            del logits, logp, inputs, single
        if rank == 0:
            print(f"[fisher] rank0 {min(bstart + args.gen_batch, len(my_idx))}/{len(my_idx)} samples, "
                  f"avg completion len {tok_count / max(n_done, 1):.0f}, {time.time() - t0:.0f}s", flush=True)

    n_t = torch.tensor([float(n_done)], dtype=torch.float64, device=device)
    if distributed:
        dist.all_reduce(n_t)
    n_total = n_t.item()
    tot, cnt = 0.0, 0
    tot_v, cnt_v = 0.0, 0
    tot_l, cnt_l = 0.0, 0
    for n in names:
        if distributed:
            fn_dev = F[n].to(device)
            dist.all_reduce(fn_dev)
            F[n] = fn_dev.cpu()
            del fn_dev
        F[n].div_(max(n_total, 1.0))
        s_val = float(F[n].double().sum().item())
        tot += s_val
        cnt += F[n].numel()
        if is_vision_mlp_param(n, tuple(F[n].shape)):
            tot_v += s_val
            cnt_v += F[n].numel()
        else:
            tot_l += s_val
            cnt_l += F[n].numel()
    mean_F = tot / max(cnt, 1)
    mean_F_text = tot_l / max(cnt_l, 1) if cnt_l > 0 else 0.0
    mean_F_vision = tot_v / max(cnt_v, 1) if cnt_v > 0 else 0.0

    if rank == 0:
        prev = None
        if args.prev_fisher and os.path.exists(args.prev_fisher):
            prev = torch.load(args.prev_fisher, map_location="cpu", weights_only=True)
        omega = {}
        for n in names:
            is_vis = is_vision_mlp_param(n, tuple(F[n].shape))
            if args.normalize_per_task:
                ref_mean = mean_F_vision if (args.include_vision_mlp and is_vis and mean_F_vision > 0) else (
                    mean_F_text if (args.include_vision_mlp and not is_vis and mean_F_text > 0) else mean_F
                )
                scale = 1.0 / max(ref_mean, 1e-38)
            else:
                scale = 1.0
            o = (F[n] * scale).cpu()
            if prev is not None and n in prev["omega"]:
                o = o + prev["omega"][n].float()
            # Keep fp32 precision on small ViT MLP Fisher tensors; bf16 on large LLM weights
            omega[n] = o.float() if is_vis else o.to(torch.bfloat16)
        prev_means = list(prev["meta"].get("mean_F_per_task", [prev["meta"].get("mean_F")])) if prev is not None else []
        meta = {"model_path": args.model_path, "data_path": args.data_path, "n_samples": int(n_total),
                "mean_F": mean_F, "mean_F_text": mean_F_text, "mean_F_vision": mean_F_vision,
                "include_vision_mlp": bool(args.include_vision_mlp),
                "mean_F_per_task": prev_means + [mean_F],
                "normalize_per_task": bool(args.normalize_per_task), "temperature": args.temperature,
                "n_tasks": (prev["meta"]["n_tasks"] + 1) if prev is not None else 1}
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        torch.save({"omega": omega, "meta": meta}, args.out)
        print(f"[fisher] saved {args.out}: {meta} ({time.time() - t0:.0f}s)")

    if distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
