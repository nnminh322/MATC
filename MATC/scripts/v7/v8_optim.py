"""V8-A: replicated BF16 policy, rank-local FP32 Text AdamW, sparse ViT writes."""

import copy
import math
import shutil
import time
from contextlib import nullcontext

import torch
import torch.distributed as dist

from . import parallel as dp
from .tickets import SparseAdam


def lr_at(step, total, peak):
    """Zero-based update index, following the Transformers cosine scheduler."""
    warm = math.ceil(total * 0.1)
    if step < warm:
        return peak * step / warm
    return peak * 0.5 * (1 + math.cos(math.pi * (step - warm) / (total - warm)))


def adam(entries):
    # Use original dimensions, since the Text shards are flat.
    groups = [
        {
            "params": [m for p, m in entries if (p.ndim > 1) == decay],
            "weight_decay": 0.1 if decay else 0.0,
        }
        for decay in (True, False)
    ]
    return torch.optim.AdamW(groups, lr=0.0, foreach=False, fused=entries[0][1].is_cuda)


class JointAdam:
    def __init__(self, model, vision):
        self.model = model
        self.vision = vision
        self.text = []
        for name, p in model.named_parameters():
            if name.startswith("model.visual."):
                continue
            if p.numel() % dp.world() or not p.is_contiguous():
                raise ValueError(f"Cannot shard {name}")
            shard = p.detach().view(dp.world(), -1)[dp.rank()]
            self.text.append(
                (p, torch.nn.Parameter(shard.to(torch.float32, copy=True)))
            )
        self.count = sum(p.numel() for p, _ in self.text)
        self.opt = adam(self.text)
        self.select({})

    def select(self, mask, previous=None):
        self.mask = mask
        self.vis = SparseAdam(self.model, self.vision, mask, previous)
        if self.vis.entries:
            self.vis.opt = adam([(p, m) for _, p, _, m in self.vis.entries])
        for p, _ in self.text:
            p.requires_grad_(True)

    @torch.no_grad()
    def publish(self):
        for p, m in self.text:
            if dp.world() == 1:
                p.view(-1).copy_(m)
            else:
                dist.all_gather_into_tensor(p.view(-1), m.detach().to(p.dtype))
        self.vis.apply()

    @torch.no_grad()
    def step(self, lr):
        # The loss already divides by the global sequence count.
        sq = self.text[0][1].new_zeros(())
        for p, m in self.text:
            if p.grad is None:
                raise RuntimeError("Disconnected Text parameter")
            g = p.grad.contiguous().view(-1)
            if dp.world() > 1:
                shard = g.new_empty(m.numel())
                dist.reduce_scatter_tensor(shard, g)
                g = shard
            m.grad = g.float()
            p.grad = None
            sq.add_(torch.linalg.vector_norm(m.grad).square())
        dp.sum_tensor(sq)
        vision_sq = torch.zeros_like(sq)
        for s, p, idx, m in self.vis.entries:
            m.grad = dp.sum_tensor(p.grad.index_select(s.axis, idx).float())
            p.grad = None
            # Vision is already replicated. Include it exactly once.
            vision_sq.add_(torch.linalg.vector_norm(m.grad).square())
        norm, self.text_norm, self.vision_norm = (
            torch.stack([sq + vision_sq, sq, vision_sq]).sqrt().tolist()
        )
        if not math.isfinite(norm):
            raise FloatingPointError("Nonfinite V8-A gradient")
        for opt in (self.opt, self.vis.opt):
            if opt is None:
                continue
            for group in opt.param_groups:
                group["lr"] = lr
                if norm + 1e-6 > 1 and group["params"]:
                    torch._foreach_mul_(
                        [x.grad for x in group["params"]], 1 / (norm + 1e-6)
                    )
            opt.step()
            opt.zero_grad(set_to_none=True)
        self.publish()
        return norm

    def check_space(self, folder):
        # Both ranks share one filesystem. Warm: master + m + v. Best: m + v.
        required = 5 * 4 * self.count + 2 * 2**30
        free = dp.shared(shutil.disk_usage(folder).free)
        if free < required:
            raise OSError(
                f"V8-A trials require {required / 2**30:.1f} GiB free on {folder}, found {free / 2**30:.1f} GiB"
            )
        return round(required / 2**30, 2)

    def tensors(self, include_master):
        for _, m in self.text:
            if include_master:
                yield m.detach()
            state = self.opt.state[m]
            for key in ("exp_avg", "exp_avg_sq", "step"):
                yield state[key]

    def cache_budget(self):
        """Bound incremental warm cache; reserve the incumbent and trial workspace."""
        device = self.text[0][1].device
        if device.type != "cuda":
            return 0
        free, _ = torch.cuda.mem_get_info(device)
        # Subtract all allocations outside PyTorch (including the vLLM worker),
        # observed peak live trainer state, incumbent FP32 master and 14 GiB
        # for allocator fragmentation, future activations, NCCL and sparse grads.
        spare = (
            free
            + torch.cuda.memory_reserved(device)
            - torch.cuda.max_memory_allocated(device)
        )
        return max(0, min(4 * 2**30, spare - 4 * self.count // dp.world() - 14 * 2**30))

    @torch.no_grad()
    def stage_snapshot(self, path, best=False, cache_bytes=0):
        # Clones stay on the owning device. Disk tensors are borrowed read-only
        # until save completes. Cache whole tensors only, including the small Adam counters.
        disk = []
        cached = {}
        for i, value in enumerate(self.tensors(not best)):
            if not best and value.nbytes <= cache_bytes:
                cached[i] = value.detach().clone()
                cache_bytes -= value.nbytes
            else:
                disk.append(value)
        snap = {
            "cached": cached,
            "cached_bytes": sum(v.nbytes for v in cached.values()),
            "path": path,
            "masters": [m.detach().clone() for _, m in self.text] if best else None,
            "mask": self.mask,
            "vision": self.vis.master(),
            "adam": copy.deepcopy(self.vis.opt.state_dict()) if self.vis.opt else None,
        }

        return snap, disk

    @staticmethod
    @torch.no_grad()
    def write_snapshot(snap, disk, device):
        start = time.monotonic()
        # A new Python thread has no inherited CUDA device/stream. A separate
        # stream lets D2H proceed alongside inference. No model operations here.
        with (
            torch.cuda.device(device) if device.type == "cuda" else nullcontext(),
            torch.cuda.stream(torch.cuda.Stream(device=device))
            if device.type == "cuda"
            else nullcontext(),
        ):
            torch.save(disk, snap["path"])
        snap["write_s"] = time.monotonic() - start
        snap["disk_bytes"] = snap["path"].stat().st_size
        return snap

    def snapshot(self, path, best=False, cache_bytes=0):
        snap, disk = self.stage_snapshot(path, best, cache_bytes)
        return self.write_snapshot(snap, disk, self.text[0][1].device)

    @torch.no_grad()
    def restore(self, snap):
        # Copy into the live sharded optimizer to avoid a second allocation.
        saved = torch.load(
            snap["path"], map_location="cpu", weights_only=True, mmap=True
        )
        masters = snap["masters"]
        cached = snap["cached"]
        cursor = 0
        for i, target in enumerate(self.tensors(masters is None)):
            if i in cached:
                target.copy_(cached[i])
            else:
                target.copy_(saved[cursor])
                cursor += 1
        if cursor != len(saved):
            raise RuntimeError("Unexpected extra tensors in V8-A snapshot")
        del saved
        if masters is not None:
            for (_, m), value in zip(self.text, masters, strict=True):
                m.copy_(value)
        self.select(snap["mask"], snap["vision"])
        if self.vis.opt:
            self.vis.opt.load_state_dict(snap["adam"])
        self.publish()
