"""Visual-domain signal processing primitives for MATC (Sections 4.1 & 4.3, Appendices C.1 & C.2).

Implements:
  1. Architecture-agnostic extraction and reconstruction of vision-tower outputs
     (supporting Qwen3-VL DeepStack ModelOutput in transformers 5.x, tuple output in
     transformers 4.57.x, and single-tensor output in Qwen2/2.5-VL).
  2. `SpatialMeanVisualHook`: forward hook replacing each image's visual tokens
     (including DeepStack feature branches) with their per-image spatial mean Z_bar_v(I)
     to compute token-level visual sensitivity delta_{msu} (Eq. 5).
  3. `normalize_visual_features`: per-token unit normalization scaled by 1/sqrt(M) and
     equal branch weighting 1/sqrt(L_ds + 1) for Jacobian Frobenius energy Omega^Z (Eq. 27).
  4. `compute_visual_token_weights`: clipped, prompt-group-normalized visual focus
     weights w_{msu}^{vis} (Eq. 25).
  5. `compute_per_token_logps` & `compute_weighted_rlvr_loss`: memory-efficient
     log-probability computation and visual-weighted GSPO/GRPO surrogate loss (Eq. 6).
"""
from __future__ import annotations

import copy
import inspect
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from src.matc_utils import get_visual_module

# Multimodal tensor keys that TRL GRPOTrainer places inside `inputs` for VLMs
MULTIMODAL_INPUT_KEYS = (
    "pixel_values",
    "image_grid_thw",
    "pixel_attention_mask",
    "image_sizes",
    "pixel_values_videos",
    "video_grid_thw",
    "second_per_grid_ts",
    "token_type_ids",
)


def extract_visual_tensors(visual_output: Any) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """Extract `(pooler_output, deepstack_features)` from any Qwen-VL visual forward output."""
    if torch.is_tensor(visual_output):
        return visual_output, []

    if isinstance(visual_output, tuple):
        if len(visual_output) == 0:
            raise ValueError("Empty tuple returned by visual module")
        pooler = visual_output[0]
        deepstack: List[torch.Tensor] = []
        if len(visual_output) >= 2 and isinstance(visual_output[1], (list, tuple)):
            deepstack = [t for t in visual_output[1] if torch.is_tensor(t)]
        return pooler, deepstack

    # HuggingFace ModelOutput (e.g. BaseModelOutputWithDeepstackFeatures / BaseModelOutputWithPooling)
    pooler = getattr(visual_output, "pooler_output", None)
    if pooler is None:
        pooler = getattr(visual_output, "last_hidden_state", None)
    if pooler is None:
        raise TypeError(f"Unsupported visual output type: {type(visual_output)}")
    if isinstance(pooler, (list, tuple)):
        pooler = torch.cat(list(pooler), dim=0)

    raw_ds = getattr(visual_output, "deepstack_features", None)
    deepstack = [t for t in raw_ds if torch.is_tensor(t)] if raw_ds else []
    return pooler, deepstack


def rebuild_visual_output(
    original_output: Any,
    new_pooler: torch.Tensor,
    new_deepstack: List[torch.Tensor],
) -> Any:
    """Reconstruct a visual output matching the exact container type of `original_output`."""
    if torch.is_tensor(original_output):
        return new_pooler

    if isinstance(original_output, tuple):
        if len(original_output) == 1:
            return (new_pooler,)
        ds_container = type(original_output[1])(new_deepstack) if isinstance(original_output[1], (list, tuple)) else original_output[1]
        return (new_pooler, ds_container, *original_output[2:])

    # ModelOutput is a dict-like dataclass in transformers
    cloned = copy.copy(original_output)
    if hasattr(cloned, "pooler_output") and getattr(cloned, "pooler_output", None) is not None:
        cloned["pooler_output"] = new_pooler
    elif hasattr(cloned, "last_hidden_state"):
        cloned["last_hidden_state"] = new_pooler
    if hasattr(cloned, "deepstack_features") and getattr(cloned, "deepstack_features", None) is not None:
        cloned["deepstack_features"] = new_deepstack
    return cloned


def compute_image_token_splits(
    grid_thw: Optional[torch.Tensor],
    spatial_merge_size: int,
    total_tokens: int,
) -> List[int]:
    """Compute per-image merged token counts M_m from `image_grid_thw`."""
    if grid_thw is None or grid_thw.numel() == 0:
        return [total_tokens]
    merge_area = max(int(spatial_merge_size) ** 2, 1)
    splits = (grid_thw.prod(dim=-1) // merge_area).to(torch.int64).tolist()
    if sum(splits) != total_tokens:
        # Fallback if a non-standard architecture produced a different token count
        return [total_tokens]
    return splits


def spatial_flatten_tokens(feat: torch.Tensor, split_sizes: Sequence[int]) -> torch.Tensor:
    """Replace each image's token embeddings with their per-image spatial mean (Eq. 5).

    Preserves exact sequence length, RoPE positions, and mean feature magnitude without
    pushing decoder inputs out of distribution.
    """
    if feat.ndim < 2 or feat.shape[0] == 0:
        return feat
    if len(split_sizes) == 1 and split_sizes[0] == feat.shape[0]:
        return feat.mean(dim=0, keepdim=True).expand_as(feat).contiguous()

    chunks = torch.split(feat, list(split_sizes), dim=0)
    flat_chunks = [c.mean(dim=0, keepdim=True).expand_as(c) for c in chunks]
    return torch.cat(flat_chunks, dim=0)


class SpatialMeanVisualHook:
    """Context manager attaching a forward hook on `visual` to produce Z_bar_v(I)."""

    def __init__(self, visual_module: torch.nn.Module):
        self.visual_module = visual_module
        self._handle = None
        self.invoked_count = 0

    def _hook(self, module, args, kwargs, output):
        self.invoked_count += 1
        grid_thw = kwargs.get("grid_thw", None)
        if grid_thw is None and len(args) >= 2:
            grid_thw = args[1]

        pooler, deepstack = extract_visual_tensors(output)
        merge_size = int(getattr(module, "spatial_merge_size", 1))
        splits = compute_image_token_splits(grid_thw, merge_size, pooler.shape[0])

        flat_pooler = spatial_flatten_tokens(pooler, splits)
        flat_deepstack = [spatial_flatten_tokens(ds, splits) for ds in deepstack]
        return rebuild_visual_output(output, flat_pooler, flat_deepstack)

    def __enter__(self) -> "SpatialMeanVisualHook":
        self._handle = self.visual_module.register_forward_hook(self._hook, with_kwargs=True)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


def normalize_visual_features(
    pooler: torch.Tensor,
    deepstack: Sequence[torch.Tensor],
    split_sizes: Sequence[int],
    delta_z: float = 1e-6,
) -> List[torch.Tensor]:
    """Normalize visual token outputs according to Appendix C.2 Eq. (27).

    Each visual token z_r(I) of image m (having M_m tokens) is normalized by:
        z_tilde_r = (1 / sqrt(M_m)) * z_r / sqrt(||z_r||_2^2 + delta_z^2)
    and every branch (final pooler + L_ds DeepStack branches) is scaled by
    1 / sqrt(L_ds + 1) so each image has unit Frobenius scale independent of
    resolution M_m and architecture depth.
    """
    branches = [pooler] + list(deepstack)
    branch_scale = 1.0 / math.sqrt(len(branches))
    out: List[torch.Tensor] = []

    for br in branches:
        x = br.float()
        norms = torch.sqrt((x * x).sum(dim=-1, keepdim=True) + (delta_z * delta_z))
        unit = x / norms
        # Per-image 1 / sqrt(M_m) scaling
        scales = torch.empty((x.shape[0], 1), dtype=torch.float32, device=x.device)
        offset = 0
        for m_tokens in split_sizes:
            end = offset + int(m_tokens)
            scales[offset:end] = branch_scale / math.sqrt(max(int(m_tokens), 1))
            offset = end
        out.append(unit * scales)

    return out


def compute_visual_token_weights(
    delta: torch.Tensor,
    completion_mask: torch.Tensor,
    delta_max: float = 5.0,
    eps_w: float = 0.0,
    eps_0: float = 1e-8,
    group_size: Optional[int] = None,
) -> torch.Tensor:
    """Compute smoothed, prompt-group-normalized visual token weights w_{msu}^{vis} (Eq. 25).

    Args:
        delta:           (B, T) non-negative visual log-prob shifts |log p(Z) - log p(Z_bar)|.
        completion_mask: (B, T) binary mask of valid completion tokens.
        delta_max:       upper cap on delta_{msu} to prevent single-token outlier dominance.
        eps_w:           small uniform floor in [0, 1). Default 0.0 silences non-visual tokens.
        eps_0:           denominator stabilizer.
        group_size:      number of completions G per prompt. When B is divisible by G,
                         normalization is performed per prompt group (Eq. 25); otherwise
                         across the full microbatch.

    Returns:
        (B, T) float32 tensor of visual token weights, zeroed on padding positions.
    """
    if not (0.0 <= eps_w < 1.0):
        raise ValueError(f"eps_w must be in [0, 1), got {eps_w}")
    mask = completion_mask.float()
    delta_tilde = delta.float().clamp(min=0.0, max=float(delta_max)) * mask

    B, T = delta_tilde.shape
    if group_size is not None and group_size > 0 and B >= group_size and B % group_size == 0:
        n_groups = B // group_size
        g_size = group_size
    else:
        n_groups = 1
        g_size = B

    dt_g = delta_tilde.view(n_groups, g_size, T)
    m_g = mask.view(n_groups, g_size, T)

    z_m = m_g.sum(dim=(1, 2), keepdim=True)     # (n_groups, 1, 1) valid tokens in prompt m
    s_m = dt_g.sum(dim=(1, 2), keepdim=True)    # (n_groups, 1, 1) total clipped sensitivity

    has_signal = s_m > 0.0
    normed = torch.where(
        has_signal,
        (1.0 - eps_w) * (z_m * dt_g) / (s_m + eps_0) + eps_w,
        torch.full_like(dt_g, eps_w),
    )
    return (normed * m_g).view(B, T)


def selective_log_softmax(logits: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Memory-efficient log_softmax(logits).gather(-1, index) evaluated row-by-row in fp32."""
    if logits.dtype in (torch.float32, torch.float64):
        selected_logits = torch.gather(logits, dim=-1, index=index.unsqueeze(-1)).squeeze(-1)
        logsumexp = torch.stack([torch.logsumexp(lg, dim=-1) for lg in logits])
        return selected_logits - logsumexp
    # bf16 / fp16: compute per-row in fp32 to keep peak VRAM small
    per_token_logps = []
    for row_logits, row_labels in zip(logits, index):
        row_logps = F.log_softmax(row_logits.float(), dim=-1)
        per_token_logps.append(row_logps.gather(dim=-1, index=row_labels.unsqueeze(-1)).squeeze(-1))
    return torch.stack(per_token_logps)


def _model_accepts_logits_to_keep(model: torch.nn.Module) -> bool:
    base = model.module if hasattr(model, "module") else model
    try:
        sig = inspect.signature(base.forward)
        return "logits_to_keep" in sig.parameters
    except (ValueError, TypeError):
        return False


def extract_multimodal_kwargs(inputs: Dict[str, Any]) -> Dict[str, Any]:
    """Extract all recognized multimodal tensors present in a TRL GRPO batch dict."""
    mm: Dict[str, Any] = {}
    for key in MULTIMODAL_INPUT_KEYS:
        val = inputs.get(key, None)
        if val is not None:
            mm[key] = val
    return mm


def compute_per_token_logps(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    completion_ids: torch.Tensor,
    temperature: float = 1.0,
    multimodal_kwargs: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    """Compute per-token log-probabilities for `completion_ids` given full `input_ids`."""
    logits_to_keep = completion_ids.size(1)
    fwd_kwargs: Dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "use_cache": False,
    }
    if multimodal_kwargs:
        fwd_kwargs.update(multimodal_kwargs)
    if _model_accepts_logits_to_keep(model):
        fwd_kwargs["logits_to_keep"] = logits_to_keep + 1

    logits = model(**fwd_kwargs).logits
    # Drop the final next-token logit and align with the completion tokens
    logits = logits[:, :-1, :]
    logits = logits[:, -logits_to_keep:, :]
    if temperature != 1.0:
        logits = logits / float(temperature)
    return selective_log_softmax(logits, completion_ids)


def compute_weighted_rlvr_loss(
    per_token_logps: torch.Tensor,
    old_per_token_logps: Optional[torch.Tensor],
    completion_mask: torch.Tensor,
    advantages: torch.Tensor,
    token_weights: Optional[torch.Tensor] = None,
    ref_per_token_logps: Optional[torch.Tensor] = None,
    importance_sampling_level: str = "sequence",
    loss_type: str = "grpo",
    epsilon_low: float = 3e-4,
    epsilon_high: float = 4e-4,
    beta: float = 0.0,
) -> torch.Tensor:
    """Compute visual-weighted GSPO/GRPO clipped surrogate loss (Eqs. 6, 16, 17).

    Crucially, in `importance_sampling_level="sequence"` (GSPO), `token_weights`
    weights the per-token log-probability ratios *inside* the sequence log-ratio
    so that non-visual tokens (w_{msu}^{vis} = 0) contribute exact zero gradient
    to the Vision parameters. When `token_weights` is None or all ones, this
    reduces identically to standard TRL GSPO/GRPO.
    """
    mask = completion_mask.float()
    w = mask if token_weights is None else (token_weights.float() * mask)
    old_logps = per_token_logps.detach() if old_per_token_logps is None else old_per_token_logps.float()
    cur_logps = per_token_logps.float()
    adv = advantages.float()
    if adv.ndim == 2:
        adv = adv.squeeze(-1)

    log_ratio = cur_logps - old_logps
    seq_lens = mask.sum(dim=-1).clamp(min=1.0)

    if importance_sampling_level == "sequence":
        seq_log_ratio = (log_ratio * w).sum(dim=-1) / seq_lens
        coef_1 = torch.exp(seq_log_ratio)
        coef_2 = torch.clamp(coef_1, 1.0 - epsilon_low, 1.0 + epsilon_high)
        seq_loss = -torch.min(coef_1 * adv, coef_2 * adv)
        if beta != 0.0 and ref_per_token_logps is not None:
            ref_diff = ref_per_token_logps.float() - cur_logps
            per_token_kl = torch.exp(ref_diff) - ref_diff - 1.0
            seq_kl = (per_token_kl * w).sum(dim=-1) / seq_lens
            seq_loss = seq_loss + float(beta) * seq_kl
        if loss_type in ("bnpo", "dapo"):
            return (seq_loss * seq_lens).sum() / seq_lens.sum().clamp(min=1.0)
        return seq_loss.mean()

    if importance_sampling_level == "token":
        coef_1 = torch.exp(log_ratio)
        coef_2 = torch.clamp(coef_1, 1.0 - epsilon_low, 1.0 + epsilon_high)
        adv_2d = adv.unsqueeze(1)
        per_token_loss = -torch.min(coef_1 * adv_2d, coef_2 * adv_2d)
        if beta != 0.0 and ref_per_token_logps is not None:
            ref_diff = ref_per_token_logps.float() - cur_logps
            per_token_kl = torch.exp(ref_diff) - ref_diff - 1.0
            per_token_loss = per_token_loss + float(beta) * per_token_kl
        if loss_type in ("bnpo", "dapo"):
            return (per_token_loss * w).sum() / mask.sum().clamp(min=1.0)
        return ((per_token_loss * w).sum(dim=-1) / seq_lens).mean()

    raise ValueError(f"Unsupported importance_sampling_level: {importance_sampling_level!r}")


def compute_flat_per_token_logps(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    completion_ids: torch.Tensor,
    temperature: float = 1.0,
    multimodal_kwargs: Optional[Dict[str, Any]] = None,
) -> Optional[torch.Tensor]:
    """Run a no-grad forward pass with spatially flattened visual tokens Z_bar_v(I).

    Running this *before* the differentiable forward pass ensures temporary no-grad
    activations are freed before autograd allocates activation checkpoints, cutting
    peak GPU memory during Vision calibration.
    Returns None when the batch has no images (`pixel_values` missing or hook unused).
    """
    if not multimodal_kwargs or multimodal_kwargs.get("pixel_values") is None:
        return None

    visual_module = get_visual_module(model)
    if visual_module is None:
        raise RuntimeError("Could not locate `visual` submodule on VLM for spatial-mean ablation.")

    with torch.no_grad(), SpatialMeanVisualHook(visual_module) as hook:
        flat_logps = compute_per_token_logps(
            model=model,
            input_ids=input_ids,
            attention_mask=attention_mask,
            completion_ids=completion_ids,
            temperature=temperature,
            multimodal_kwargs=multimodal_kwargs,
        )
        if hook.invoked_count == 0:
            return None
    return flat_logps


def compute_visual_sensitivity_delta(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    completion_ids: torch.Tensor,
    per_token_logps_detached: torch.Tensor,
    temperature: float = 1.0,
    multimodal_kwargs: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    """Compute per-token visual sensitivity delta_{msu} via spatial mean ablation (Eq. 5)."""
    flat_logps = compute_flat_per_token_logps(
        model=model,
        input_ids=input_ids,
        attention_mask=attention_mask,
        completion_ids=completion_ids,
        temperature=temperature,
        multimodal_kwargs=multimodal_kwargs,
    )
    if flat_logps is None:
        return torch.zeros_like(per_token_logps_detached)
    return (per_token_logps_detached.float() - flat_logps.float()).abs()
