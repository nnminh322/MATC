"""Replicated models, one process per GPU. Only split training at prompt boundaries."""

import os
from datetime import timedelta

import torch
import torch.distributed as dist


def world():
    return dist.get_world_size() if dist.is_initialized() else 1


def rank():
    return dist.get_rank() if dist.is_initialized() else 0


def init(a):
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl", timeout=timedelta(hours=4))
        if a.batch % world():
            raise ValueError("Global prompt batch must be divisible by WORLD_SIZE")
    a.world_size = world()


def barrier():
    if world() > 1:
        dist.barrier()


def shared(value):
    if world() == 1:
        return value
    payload = [value if not rank() else None]
    dist.broadcast_object_list(payload, src=0)
    return payload[0]


def sum_tensor(tensor):
    if world() > 1:
        dist.all_reduce(tensor)
    return tensor


def sum_counts(p, before):
    after = (p.tokens, p.completions, p.truncated)
    delta = torch.tensor(
        [x - y for x, y in zip(after, before)], device=p.device, dtype=torch.long
    )
    p.tokens, p.completions, p.truncated = [
        x + y for x, y in zip(before, sum_tensor(delta).tolist())
    ]


def learn_batch(p, prompts, *, batched):
    # Only warmup and retained fit may use a batch RNG. Calibration and
    # matched candidate trials always retain independent request seeds.
    if not batched:
        return fit_batch(p, prompts)
    previous = getattr(p, "batch_rng", False)
    p.batch_rng = True
    try:
        return fit_batch(p, prompts)
    finally:
        p.batch_rng = previous


def fit_batch(p, prompts, vis=False):
    if world() == 1:
        return p.rollout(prompts, True) if vis else p.rollout(prompts)
    before = (p.tokens, p.completions, p.truncated)
    shard = prompts[rank() :: world()]
    batch, stat = p.rollout(shard, True) if vis else p.rollout(shard)
    sum_counts(p, before)
    rows, answers, adv, total, weights = batch
    counts = torch.tensor(
        [
            total,
            stat["contrast"],
            stat["format_only"],
            stat["reward"],
            stat.get("zero_visual", 0),
        ],
        device=p.device,
        dtype=torch.float64,
    )
    total, mixed, other, reward, zero = sum_tensor(counts).tolist()
    # Each local loss already uses the global denominator. Sum gradients exactly once.
    return (rows, answers, adv, int(total), weights), {
        "contrast": int(mixed),
        "format_only": int(other),
        "reward": reward / world(),
        **({"zero_visual": int(zero)} if vis else {}),
    }


def gate_scores(p, images, draws, seed):
    """Shard whole images and their paired draws. Reassemble in the locked panel order."""
    size = world() if getattr(p.a, "rtx96", False) else 1
    index = rank() if size > 1 else 0
    before = p.tokens, p.completions, p.truncated
    torch.manual_seed(seed + index * 10000000)
    local = [r for r in images[index::size] for _ in range(draws)]
    _, scores = p.sample(local, 0.5)
    means = scores[:, 0].reshape(-1, draws).mean(1)
    if size == 1:
        return means.tolist()
    sum_counts(p, before)
    full = means.new_zeros(len(images))
    full[index::size] = means
    return sum_tensor(full).tolist()
