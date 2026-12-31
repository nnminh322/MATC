"""Full-parameter control. Keep FP32 masters and moments on the host for a single GPU."""

import torch

from .parallel import sum_tensor


class DenseAdam:
    def __init__(self, model, lr, previous=None):
        self.params = dict(model.requires_grad_(True).named_parameters())
        self.fp32 = {
            name: torch.nn.Parameter(
                previous[name].clone()
                if previous is not None
                else p.detach().to("cpu", dtype=torch.float32, copy=True)
            )
            for name, p in self.params.items()
        }
        self.opt = torch.optim.AdamW(
            list(self.fp32.values()), lr=lr, weight_decay=0.0, foreach=False
        )
        self.apply()

    def master(self):
        return {k: p.detach() for k, p in self.fp32.items()}

    @torch.no_grad()
    def apply(self):
        for k, p in self.params.items():
            p.copy_(self.fp32[k])

    @torch.no_grad()
    def step(self):
        for k, p in self.params.items():
            self.fp32[k].grad = (
                None
                if p.grad is None
                else sum_tensor(p.grad).to("cpu", dtype=torch.float32)
            )
            p.grad = None
        norm = torch.nn.utils.clip_grad_norm_(
            list(self.fp32.values()), float("inf"), error_if_nonfinite=True
        )
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self.apply()
        return float(norm)
