"""Modality-Aware Calibration Trainer for MATC (Sections 3.1, 4.1, 4.2, Appendix C.1).

Runs the unchanged RLVR rollout pipeline at lr=0, wd=0 without updating model weights:
  * `calib_branch="text"`: collects full-sequence GSPO/GRPO gradient moments on LLM
    linear weights (P_L).
  * `calib_branch="vision"`: collects token-level visually de-diluted gradient moments
    g^{vis} (Eqs. 5, 6, 25) on ViT MLP channel parameters (P_V). Each microbatch
    runs a no-grad spatially flattened forward pass Z_bar_v(I) via SpatialMeanVisualHook
    to isolate visually dependent tokens before computing the weighted RLVR loss.

Gradient statistics (sum(g), sum(g^2)) are accumulated on CPU in fp32 via tensor hooks
that return zeros to the optimizer, keeping GPU memory overhead negligible (T4-safe)
and guaranteeing bit-identical weights across calibration.

Output (`calib_stats_out`, saved on rank 0):
  {
      "mean": {name: bf16 E_mb[g]},
      "m2":   {name: bf16 E_mb[g^2]},
      "n_micro": int,
      "B": int (grad_accum * world_size),
      "calib_steps": int,
      "branch": "text" | "vision",
      "visual_dedilute": bool,
      "n_contrast_micro": int,
      "visual_delta_mean": float,
      "visual_active_token_frac": float,
  }
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import torch
import torch.distributed as dist

try:
    from trl import GRPOTrainer as _BaseGRPOTrainer
except ImportError:  # pragma: no cover - allows offline unit tests without trl installed
    class _BaseGRPOTrainer:  # type: ignore[no-redef]
        def __init__(self, **kwargs):
            self.model = kwargs.get("model")
            self.args = kwargs.get("args")
            self.accelerator = kwargs.get("accelerator")
            self.num_generations = getattr(self.args, "num_generations", 1) if self.args is not None else 1
            self.temperature = getattr(self.args, "temperature", 1.0) if self.args is not None else 1.0
            self.beta = getattr(self.args, "beta", 0.0) if self.args is not None else 0.0
            self.epsilon_low = getattr(self.args, "epsilon", 3e-4) if self.args is not None else 3e-4
            self.epsilon_high = getattr(self.args, "epsilon_high", None) or self.epsilon_low
            self.importance_sampling_level = getattr(self.args, "importance_sampling_level", "sequence")
            self.loss_type = getattr(self.args, "loss_type", "grpo")

from src.matc_utils import is_matc_eligible, param_shape
from src.matc_visual import (
    compute_flat_per_token_logps,
    compute_per_token_logps,
    compute_visual_token_weights,
    compute_weighted_rlvr_loss,
    extract_multimodal_kwargs,
)


class MATCCalibGRPOTrainer(_BaseGRPOTrainer):
    """Calibration trainer supporting both Text (full-sequence) and Vision (de-diluted)."""

    def __init__(
        self,
        calib_stats_out: str,
        calib_branch: str = "text",
        visual_dedilute: bool = True,
        delta_max: float = 5.0,
        weight_floor: float = 0.0,
        stats_dtype: Optional[str] = None,
        **kwargs,
    ):
        if calib_branch not in ("text", "vision"):
            raise ValueError(f"calib_branch must be 'text' or 'vision', got {calib_branch!r}")

        self.calib_stats_out = calib_stats_out
        self.calib_branch = calib_branch
        self.visual_dedilute = bool(visual_dedilute) and (calib_branch == "vision")
        self.delta_max = float(delta_max)
        self.weight_floor = float(weight_floor)
        # Preserve full fp32 significand for low-SNR Vision gradients to prevent bf16
        # cancellation in (m2 - mean^2); keep bf16 default for large LLM tensors.
        if stats_dtype is None:
            self.stats_dtype = torch.float32 if calib_branch == "vision" else torch.bfloat16
        elif stats_dtype == "fp32":
            self.stats_dtype = torch.float32
        elif stats_dtype == "bf16":
            self.stats_dtype = torch.bfloat16
        else:
            raise ValueError(f"Unsupported stats_dtype={stats_dtype!r}; expected 'fp32' or 'bf16'.")

        self._s1: Dict[str, torch.Tensor] = {}
        self._s2: Dict[str, torch.Tensor] = {}
        self._n_micro = 0
        self._n_contrast_micro = 0
        self._delta_sum = 0.0
        self._delta_tokens = 0.0
        self._active_tokens = 0.0
        self._hook_handles: List[Any] = []

        model = kwargs["model"]
        self._calib_names: List[str] = []
        for name, p in model.named_parameters():
            if is_matc_eligible(name, param_shape(p), branch=calib_branch):
                p.requires_grad_(True)
                self._calib_names.append(name)
            else:
                p.requires_grad_(False)

        if not self._calib_names:
            raise RuntimeError(
                f"[MATCCalibGRPOTrainer] No eligible parameters found for branch={calib_branch!r}"
            )

        names_set = set(self._calib_names)
        first = next(p for n, p in model.named_parameters() if n in names_set)
        if hasattr(first, "ds_tensor"):
            raise NotImplementedError(
                "MATC calibration is implemented for ZeRO-2 / DDP / single-GPU only (use scripts/zero2.json)."
            )

        # Register gradient hooks BEFORE super().__init__ so they intercept gradients
        # before DeepSpeed's reduce hooks.
        for name, p in model.named_parameters():
            if name in names_set:
                self._hook_handles.append(p.register_hook(self._make_hook(name)))

        super().__init__(**kwargs)
        n_coords = sum(
            torch.Size(param_shape(p)).numel()
            for n, p in model.named_parameters()
            if n in names_set
        )
        print(
            f"[MATCCalibGRPOTrainer] branch={self.calib_branch} "
            f"visual_dedilute={self.visual_dedilute} | "
            f"{len(self._calib_names)} tensors ({n_coords:,} coords)"
        )

    def _make_hook(self, name: str):
        def hook(grad: torch.Tensor) -> torch.Tensor:
            g = grad.detach().float().cpu()
            if name not in self._s1:
                self._s1[name] = torch.zeros_like(g)
                self._s2[name] = torch.zeros_like(g)
            self._s1[name].add_(g)
            self._s2[name].addcmul_(g, g)
            return torch.zeros_like(grad)

        return hook

    def _record_contrast(self, inputs: Dict[str, Any]) -> None:
        adv = inputs.get("advantages", None)
        if adv is not None and torch.is_tensor(adv):
            if bool((adv.detach().abs() > 1e-12).any()):
                self._n_contrast_micro += 1

    def _compute_loss(self, model, inputs):
        self._record_contrast(inputs)
        if not self.visual_dedilute:
            return super()._compute_loss(model, inputs)

        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        mm_kwargs = extract_multimodal_kwargs(inputs)
        temperature = float(getattr(self, "temperature", getattr(self.args, "temperature", 1.0)))

        # 1) No-grad spatially flattened forward pass FIRST so its temporary activations are
        #    released before the differentiable forward pass allocates autograd checkpoints.
        flat_logps = compute_flat_per_token_logps(
            model=model,
            input_ids=input_ids,
            attention_mask=attention_mask,
            completion_ids=completion_ids,
            temperature=temperature,
            multimodal_kwargs=mm_kwargs,
        )

        # 2) Differentiable forward pass on original image features Z_v(I)
        per_token_logps = compute_per_token_logps(
            model=model,
            input_ids=input_ids,
            attention_mask=attention_mask,
            completion_ids=completion_ids,
            temperature=temperature,
            multimodal_kwargs=mm_kwargs,
        )

        # Per-token visual sensitivity delta_{msu} (Eq. 5)
        if flat_logps is None:
            delta = torch.zeros_like(per_token_logps.detach())
        else:
            delta = (per_token_logps.detach().float() - flat_logps.float()).abs()

        # 3) Clipped, prompt-group-normalized visual token weights w_{msu}^{vis} (Eq. 25)
        group_size = getattr(self, "num_generations", getattr(self.args, "num_generations", None))
        w_vis = compute_visual_token_weights(
            delta=delta,
            completion_mask=completion_mask,
            delta_max=self.delta_max,
            eps_w=self.weight_floor,
            group_size=group_size,
        )

        # Track diagnostics (Eq. 5 statistics)
        with torch.no_grad():
            valid = completion_mask.float()
            d_sum = float((delta * valid).sum().item())
            d_tok = float(valid.sum().item())
            a_tok = float(((delta > 1e-4).float() * valid).sum().item())
            self._delta_sum += d_sum
            self._delta_tokens += d_tok
            self._active_tokens += a_tok
            if hasattr(self, "_metrics") and isinstance(self._metrics, dict) and d_tok > 0:
                mode = "train" if getattr(self.model, "training", True) else "eval"
                if mode in self._metrics:
                    self._metrics[mode]["matc/visual_delta_mean"].append(d_sum / d_tok)
                    self._metrics[mode]["matc/visual_active_frac"].append(a_tok / d_tok)

        # 4) Visually weighted RLVR loss (Eq. 6)
        eps_low = float(getattr(self, "epsilon_low", getattr(self.args, "epsilon", 3e-4)))
        eps_high = getattr(self, "epsilon_high", None)
        if eps_high is None:
            eps_high = getattr(self.args, "epsilon_high", None)
        eps_high = float(eps_low if eps_high is None else eps_high)
        beta = float(getattr(self, "beta", getattr(self.args, "beta", 0.0)))
        imp_level = getattr(
            self,
            "importance_sampling_level",
            getattr(self.args, "importance_sampling_level", "sequence"),
        )
        loss_type = getattr(self, "loss_type", getattr(self.args, "loss_type", "grpo"))

        return compute_weighted_rlvr_loss(
            per_token_logps=per_token_logps,
            old_per_token_logps=inputs.get("old_per_token_logps", None),
            completion_mask=completion_mask,
            advantages=inputs["advantages"],
            token_weights=w_vis,
            ref_per_token_logps=inputs.get("ref_per_token_logps", None),
            importance_sampling_level=imp_level,
            loss_type=loss_type,
            epsilon_low=eps_low,
            epsilon_high=eps_high,
            beta=beta,
        )

    def training_step(self, model, inputs, num_items_in_batch=None):
        self._n_micro += 1
        return super().training_step(model, inputs, num_items_in_batch)

    def remove_hooks(self) -> None:
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()

    @torch.no_grad()
    def save_calibration_stats(self) -> Dict[str, Any]:
        distributed = dist.is_available() and dist.is_initialized()
        device = (
            self.accelerator.device
            if getattr(self, "accelerator", None) is not None
            else next(self.model.parameters()).device
        )
        world = dist.get_world_size() if distributed else 1

        scalars = torch.tensor(
            [
                float(self._n_micro),
                float(self._n_contrast_micro),
                float(self._delta_sum),
                float(self._delta_tokens),
                float(self._active_tokens),
            ],
            dtype=torch.float64,
            device=device,
        )
        if distributed:
            dist.all_reduce(scalars)
        n_total = scalars[0].item()
        n_contrast = int(round(scalars[1].item()))
        delta_mean = (scalars[2].item() / scalars[3].item()) if scalars[3].item() > 0 else 0.0
        active_frac = (scalars[4].item() / scalars[3].item()) if scalars[3].item() > 0 else 0.0

        if n_total <= 0:
            raise RuntimeError("[MATCCalibGRPOTrainer] No micro-batches were processed during calibration.")

        missing = [nm for nm in self._calib_names if nm not in self._s1]
        if missing:
            raise RuntimeError(
                f"[MATCCalibGRPOTrainer] Gradient hooks never fired for {len(missing)} tensors "
                f"(branch={self.calib_branch}), e.g. {missing[:3]}"
            )

        out_mean: Dict[str, torch.Tensor] = {}
        out_m2: Dict[str, torch.Tensor] = {}
        is_main = (not distributed) or dist.get_rank() == 0

        for name in self._calib_names:
            s1, s2 = self._s1[name], self._s2[name]
            if distributed:
                s1_dev = s1.to(device)
                s2_dev = s2.to(device)
                dist.all_reduce(s1_dev)
                dist.all_reduce(s2_dev)
                s1 = s1_dev.cpu()
                s2 = s2_dev.cpu()
                del s1_dev, s2_dev
            if is_main:
                out_mean[name] = (s1 / n_total).to(self.stats_dtype).cpu()
                out_m2[name] = (s2 / n_total).to(self.stats_dtype).cpu()
            del self._s1[name], self._s2[name]

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        grad_accum = int(getattr(self.args, "gradient_accumulation_steps", 1))
        calib_steps = int(getattr(self.args, "max_steps", 0))
        payload: Dict[str, Any] = {
            "mean": out_mean,
            "m2": out_m2,
            "n_micro": int(round(n_total)),
            "B": int(grad_accum * world),
            "calib_steps": calib_steps,
            "branch": self.calib_branch,
            "visual_dedilute": self.visual_dedilute,
            "delta_max": self.delta_max,
            "weight_floor": self.weight_floor,
            "n_contrast_micro": n_contrast,
            "visual_delta_mean": delta_mean,
            "visual_active_token_frac": active_frac,
        }
        if is_main:
            os.makedirs(os.path.dirname(os.path.abspath(self.calib_stats_out)), exist_ok=True)
            torch.save(payload, self.calib_stats_out)
            print(
                f"[MATCCalibGRPOTrainer] saved {self.calib_branch} stats to {self.calib_stats_out} "
                f"(n_micro={payload['n_micro']}, B={payload['B']}, contrast={n_contrast}, "
                f"delta_mean={delta_mean:.4f}, vis_active={100.0 * active_frac:.1f}%)"
            )
        if distributed:
            dist.barrier()
        return payload
