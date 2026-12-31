"""Disposable end-to-end CUDA timing with the real MRCL fit split."""

import copy
import json
import time
from statistics import mean

import torch

from . import parallel as dp
from .tickets import SparseAdam, capacity, groups


@torch.no_grad()
def check_decoder(p, rows):
    """Check teacher-forced top tokens before a long run. Never change the model."""
    p.model.eval()
    cap = p.a.max_new_tokens
    try:
        p.a.max_new_tokens = min(8, cap)
        seqs = p.engine.generate(p, rows, 0.0)
    finally:
        p.a.max_new_tokens = cap
    worst, matches, count = 0.0, 0, 0
    cfg = p.model.config
    for r, seq in zip(rows, seqs, strict=True):
        inp = p.encode([r])
        y = torch.tensor([seq], device=p.device)
        inp["input_ids"] = torch.cat([inp["input_ids"], y], dim=1)
        inp["attention_mask"] = torch.cat(
            [inp["attention_mask"], torch.ones_like(y)], dim=1
        )
        logits = (
            p.model(**inp, use_cache=False, logits_to_keep=len(seq) + 1)
            .logits[:, :-1]
            .float()
        )
        logits[
            ..., [cfg.image_token_id, cfg.video_token_id, cfg.vision_start_token_id]
        ] = -torch.inf
        delta = logits.amax(-1) - logits.gather(-1, y[..., None]).squeeze(-1)
        if not torch.isfinite(delta).all():
            raise RuntimeError("Nonfinite logit in HF/vLLM check")
        worst = max(worst, delta.max().item())
        matches += int((delta == 0).sum())
        count += len(seq)
    print(
        f"HF/vLLM greedy check: {matches}/{count} maxima, largest logit gap {worst:.4f}",
        flush=True,
    )
    if not count or worst > 1.0:
        raise RuntimeError(
            "Large decoder discrepancy. Inspect vLLM weights, positions and DeepStack before training"
        )


def representative(branches):
    """Open both sides across layers. A timing mask, never used for results."""
    budget = int(0.005 * sum(map(capacity, branches)))
    mask = {}
    for branch in branches:
        left = budget
        for g in branch:
            n = min(
                round(budget * g.num_channels / capacity(branch)),
                left // g.elems_per_channel,
            )
            if n:
                mask[g.group_id] = list(range(n))
                left -= n * g.elems_per_channel
    return mask


def stamp():
    torch.cuda.synchronize()
    dp.barrier()
    return time.monotonic()


def projected(seconds, steps):
    return sum(steps[t] * mean(seconds[t]) for t in steps) / 3600


def benchmark(p, tr, schedule):
    a = p.a
    branches = groups(p.model)
    mask = representative(branches)
    p.ref = copy.deepcopy(p.model.eval()).requires_grad_(False)
    steps = {t: schedule(a, len(tr[t]["fit"]), t) for t in tr}
    measured = {}
    for name in dict.fromkeys(a.speed_tasks):
        fit = tr[name]["fit"]
        opt = SparseAdam(p.model, branches[0] + branches[1], mask, lr=a.lr)
        baseline = opt.master()
        measured[name] = []
        torch.cuda.reset_peak_memory_stats()
        for i in range(1 + a.timed_steps):
            torch.manual_seed(a.seed + i + dp.rank() * 10000000)
            prompts = [fit[(i * a.batch + j) % len(fit)] for j in range(a.batch)]
            before = p.tokens
            meter = getattr(p, "monitor", None)
            if meter:
                meter.stats()
                meter.phase = "rollout"
            start = stamp()
            batch, _ = dp.fit_batch(p, prompts)
            generated = stamp()
            if meter:
                meter.phase = "update"
            p.backward(batch)
            backward = stamp()
            opt.step()
            stop = stamp()
            elapsed = stop - start
            if i:
                measured[name].append(elapsed)
            free, total = torch.cuda.mem_get_info()
            record = {
                "task": name,
                "rank": dp.rank(),
                "warmup": i == 0,
                "step": i,
                "engine": a.engine,
                "world_size": dp.world(),
                "rollout_reward_s": round(generated - start, 2),
                "backward_ref_s": round(backward - generated, 2),
                "optimizer_s": round(stop - backward, 2),
                "total_s": round(elapsed, 2),
                "mean_tokens": round((p.tokens - before) / (a.batch * a.group), 1),
                "fit_tok_s": round((p.tokens - before) / elapsed, 1),
                "trainer_peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                "device_used_end_gib": round((total - free) / 2**30, 2),
            }
            if meter:
                meter.phase = "other"
                record.update(meter.stats())
            print(json.dumps(record), flush=True)
            del batch
            if i == 0 and p.engine:
                check_decoder(p, fit[:3])
        SparseAdam(p.model, branches[0] + branches[1], mask, baseline, lr=a.lr).apply()
        del opt, baseline
    if not dp.rank():
        print("Timing masks only. No results or checkpoints saved.", flush=True)
        print(
            "Seconds/step, warmups excluded:",
            {k: round(mean(v), 2) for k, v in measured.items()},
        )
        if set(measured) == set(steps):
            print(
                f"Fit-only projection: {projected(measured, steps):.2f} hours per MATC seed. Excludes selection, extra trials, history, evaluation, I/O and initialization. Lengths can change during training."
            )
