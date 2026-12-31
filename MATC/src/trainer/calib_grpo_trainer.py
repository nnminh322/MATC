"""Calibration pass for IAT-CL (Sec. 5.2 of the proposal).

Runs the *unchanged* GSPO pipeline (same rollouts, rewards, loss, batch) at
theta_{t-1} on task t, but never updates the model:
  * every ticket-eligible gradient is intercepted by a tensor hook, which
    accumulates sum(g) and sum(g^2) over micro-batches (fp32, on GPU) and then
    returns zeros, so the optimizer sees an all-zero gradient;
  * learning_rate and weight_decay are forced to 0 by train_grpo.py.
With zero gradients AdamW produces an exactly-zero update, so the policy stays
at theta_{t-1} for all N_cal steps and all micro-batch gradients are samples
of the same on-policy gradient distribution.

Output (rank 0, torch.save):
  {"mean": {name: bf16 E_mb[g]}, "m2": {name: bf16 E_mb[g^2]},
   "n_micro": int, "B": grad_accum * world_size, "calib_steps": int}
"""
import os
import shutil
import atexit
import torch
import torch.distributed as dist
from trl import GRPOTrainer

from src.iat_utils import is_ticket_eligible, param_shape


class CalibGRPOTrainer(GRPOTrainer):
    def __init__(self, calib_stats_out: str, **kwargs):
        self.calib_stats_out = calib_stats_out
        self._s1: dict = {}
        self._s2: dict = {}
        self._n_micro = 0
        self._hook_handles = []

        model = kwargs["model"]
        self._calib_names = []
        for name, p in model.named_parameters():
            if is_ticket_eligible(name, param_shape(p)):
                p.requires_grad_(True)
                self._calib_names.append(name)
            else:
                # Nothing outside the ticket space is ever trained -> no need for grads.
                p.requires_grad_(False)

        names = set(self._calib_names)
        first = next(p for n, p in model.named_parameters() if n in names)
        if hasattr(first, "ds_tensor"):
            raise NotImplementedError("Calibration is implemented for ZeRO-2 / DDP only (use scripts/zero2.json).")

        # Register BEFORE super().__init__ so the hook runs before DeepSpeed's reduce hooks.
        for name, p in model.named_parameters():
            if name in self._calib_names:
                self._hook_handles.append(p.register_hook(self._make_hook(name)))

        super().__init__(**kwargs)
        names = set(self._calib_names)
        n_coords = sum(torch.Size(param_shape(p)).numel() for n, p in model.named_parameters() if n in names)
        print(f"[CalibGRPOTrainer] collecting gradient statistics on {len(self._calib_names)} tensors ({n_coords:,} coords)")

    def _make_hook(self, name):
        def hook(grad):
            # Accumulate on CPU to avoid allocating ~11.3 GB of persistent fp32 stats on GPU (crucial for 15GB GPUs like T4)
            g = grad.detach().float().cpu()
            if name not in self._s1:
                self._s1[name] = torch.zeros_like(g)
                self._s2[name] = torch.zeros_like(g)
            self._s1[name].add_(g)
            self._s2[name].addcmul_(g, g)
            return torch.zeros_like(grad)
        return hook

    def training_step(self, model, inputs, num_items_in_batch=None):
        self._n_micro += 1
        return super().training_step(model, inputs, num_items_in_batch)

    @torch.no_grad()
    def save_calibration_stats(self):
        device = self.accelerator.device
        world = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1
        n = torch.tensor([float(self._n_micro)], dtype=torch.float64, device=device)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(n)
        n_total = n.item()
        if n_total <= 0:
            raise RuntimeError("[CalibGRPOTrainer] no micro-batches were processed")

        missing = [nm for nm in self._calib_names if nm not in self._s1]
        if missing:
            raise RuntimeError(f"[CalibGRPOTrainer] hooks never fired for {len(missing)} tensors, e.g. {missing[:3]}")

        out_mean, out_m2 = {}, {}
        is_main = (not (dist.is_available() and dist.is_initialized())) or dist.get_rank() == 0
        for name in self._calib_names:
            s1, s2 = self._s1[name], self._s2[name]
            if dist.is_available() and dist.is_initialized():
                # Stream one tensor at a time to GPU for all_reduce to keep VRAM usage negligible (<40MB)
                s1_dev = s1.to(device)
                s2_dev = s2.to(device)
                dist.all_reduce(s1_dev)
                dist.all_reduce(s2_dev)
                s1 = s1_dev.cpu()
                s2 = s2_dev.cpu()
                del s1_dev, s2_dev
            if is_main:
                out_mean[name] = (s1 / n_total).to(torch.bfloat16).cpu()
                out_m2[name] = (s2 / n_total).to(torch.bfloat16).cpu()
            del self._s1[name], self._s2[name]
        torch.cuda.empty_cache()

        if is_main:
            payload = {
                "mean": out_mean,
                "m2": out_m2,
                "n_micro": int(n_total),
                "B": int(self.args.gradient_accumulation_steps * world),
                "calib_steps": int(self.args.max_steps),
            }
            torch.save(payload, self.calib_stats_out)
            print(f"[CalibGRPOTrainer] saved stats to {self.calib_stats_out} "
                  f"(n_micro={int(n_total)}, B={payload['B']})")
        if dist.is_initialized():
            dist.barrier()
