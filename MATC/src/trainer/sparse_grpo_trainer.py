"""Sparse (ticket-restricted) GSPO/GRPO training for IAT-CL and MATC (Appendix A.2).

Only the coordinates of the active ticket m_t are trainable:
  * every parameter that has no active ticket coordinate gets requires_grad=False;
  * for every parameter containing active coordinates (2-D LLM weights, 2-D ViT MLP
    weights, and 1-D ViT MLP per-channel biases), a tensor hook multiplies the gradient
    by m_t *before* DeepSpeed reduces / accumulates it.
With weight_decay = 0, AdamW's first/second moments of every non-ticket coordinate stay
exact 0, so its update is exact 0 -> the fp32 master copy and saved weights of every
coordinate outside the ticket are bit-identical before and after training (checked by
src/verify_freeze.py).
"""
from __future__ import annotations

from typing import Dict

import torch

try:
    from trl import GRPOTrainer as _BaseGRPOTrainer
except ImportError:  # pragma: no cover - allows offline unit tests without trl installed
    class _BaseGRPOTrainer:  # type: ignore[no-redef]
        def __init__(self, **kwargs):
            self.model = kwargs.get("model")
            self.args = kwargs.get("args")
            self.accelerator = kwargs.get("accelerator")

        def _compute_loss(self, model, inputs):
            raise NotImplementedError

from src.matc_utils import canon_param_name, is_vision_mlp_param


class SparseGRPOTrainer(_BaseGRPOTrainer):
    def __init__(self, ticket_mask_path: str, **kwargs):
        raw = torch.load(ticket_mask_path, map_location="cpu", weights_only=True)
        ticket = raw["ticket"] if isinstance(raw, dict) and "ticket" in raw else raw
        raw_ticket = {k: v.bool().contiguous() for k, v in ticket.items()}
        canon_map = {canon_param_name(k): k for k in raw_ticket}

        self._mask_dev: Dict[str, torch.Tensor] = {}
        self._zero3_hooks_registered = False

        args = kwargs["args"]
        if args.weight_decay != 0.0:
            print(
                f"[SparseGRPOTrainer] WARNING: weight_decay={args.weight_decay} would move frozen "
                f"coordinates; forcing weight_decay=0.0"
            )
            args.weight_decay = 0.0

        model = kwargs["model"]
        # Map ticket keys to live model parameter names (exact match first, canonical fallback)
        model_param_names = {n for n, _ in model.named_parameters()}
        resolved_ticket: Dict[str, torch.Tensor] = {}
        for tk_name, mask in raw_ticket.items():
            if tk_name in model_param_names:
                resolved_ticket[tk_name] = mask
            else:
                ck = canon_param_name(tk_name)
                matched = next((mn for mn in model_param_names if canon_param_name(mn) == ck), None)
                if matched is not None:
                    resolved_ticket[matched] = mask
                elif bool(mask.any()):
                    resolved_ticket[tk_name] = mask

        active = {n for n, m in resolved_ticket.items() if bool(m.any())}
        found = set()
        n_tensor_params, n_ticket, n_vis_ticket, n_txt_ticket = 0, 0, 0, 0

        for name, p in model.named_parameters():
            if name in active:
                p.requires_grad_(True)
                found.add(name)
                p_numel = p.numel() if not hasattr(p, "ds_numel") else p.ds_numel
                k_active = int(resolved_ticket[name].sum().item())
                n_tensor_params += p_numel
                n_ticket += k_active
                if is_vision_mlp_param(name, tuple(resolved_ticket[name].shape)):
                    n_vis_ticket += k_active
                else:
                    n_txt_ticket += k_active
            else:
                p.requires_grad_(False)

        missing = active - found
        if missing:
            raise RuntimeError(
                f"[SparseGRPOTrainer] {len(missing)} active ticket tensors not found in model, "
                f"e.g. {sorted(missing)[:3]}"
            )

        # Keep only tensors with at least one active coordinate
        self.ticket = {n: resolved_ticket[n] for n in found}
        self.has_vision_ticket = n_vis_ticket > 0

        if found:
            first = next(p for n, p in model.named_parameters() if n in found)
            self._is_zero3_at_init = hasattr(first, "ds_tensor")
            if not self._is_zero3_at_init:
                for name, p in model.named_parameters():
                    if name in found:
                        p.register_hook(self._make_hook(name))
                self._zero3_hooks_registered = True
        else:
            self._is_zero3_at_init = False
            self._zero3_hooks_registered = True
            print("[SparseGRPOTrainer] WARNING: active ticket is empty (0 trainable coords).")

        super().__init__(**kwargs)
        print(
            f"[SparseGRPOTrainer] ticket: {len(found)} tensors, {n_ticket:,} trainable coords "
            f"(text={n_txt_ticket:,}, vision={n_vis_ticket:,} | "
            f"{100.0 * n_ticket / max(n_tensor_params, 1):.2f}% of active tensors)"
        )

    def _make_hook(self, name: str):
        def hook(grad: torch.Tensor) -> torch.Tensor:
            m = self._mask_dev.get(name)
            if m is None or m.device != grad.device:
                m = self.ticket[name].to(grad.device, non_blocking=True)
                self._mask_dev[name] = m
            if m.numel() != grad.numel():
                raise RuntimeError(
                    f"[SparseGRPOTrainer] grad of {name} has {grad.numel()} elems, mask has {m.numel()}"
                )
            return grad * m.view(grad.shape)

        return hook

    def _compute_loss(self, model, inputs):
        if not self._zero3_hooks_registered:
            # ZeRO-3: parameters are replaced by partitioned objects inside deepspeed.initialize;
            # the hook receives the full (pre reduce-scatter) gradient, same as CLGRPOTrainer.
            unwrapped = self.accelerator.unwrap_model(model)
            for name, p in unwrapped.named_parameters():
                if name in self.ticket and p.requires_grad:
                    p.register_hook(self._make_hook(name))
            self._zero3_hooks_registered = True
        return super()._compute_loss(model, inputs)
