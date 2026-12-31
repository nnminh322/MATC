"""Disposable end-to-end CUDA timing with the real MRCL fit split."""

import copy
import json
import os
import time
from statistics import mean

import torch

from . import fast_fit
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


@torch.no_grad()
def gradients(opt):
    # Match the optimizer: sum local ticket gradients, then compare each modality.
    return {
        side: dp.sum_tensor(
            torch.cat(
                [
                    opt.selected(s, p, i).flatten()
                    for s, p, i, _ in opt.entries
                    if (".language_model." in s.name) == (side == "text")
                ]
            ).float()
        )
        for side in ("text", "vision")
    }


def compare_grads(opt, original):
    info = {}
    for side, fast in gradients(opt).items():
        old = original[side]
        norm = old.norm()
        if norm == 0:
            info[side] = None
        else:
            info[side] = {
                "cosine": float(
                    torch.nn.functional.cosine_similarity(fast, old, dim=0, eps=1e-30)
                ),
                "relative_l2": float((fast - old).norm() / norm),
            }
    return info


def choose_budget(pairs, remaining):
    # Same per-task ratio for either kernel. Diagnostics are screening heuristics,
    # not a proof of equivalence of the BF16 training trajectories.
    checks = [v for pair in pairs.values() for v in pair["gradients"].values()]
    ok = all(v and v["cosine"] >= 0.995 and v["relative_l2"] <= 0.10 for v in checks)

    def cost(key):
        return sum((2 if t == "MedBookVQA" else 3) * p[key] for t, p in pairs.items())

    fast = bool(ok and cost("fast_s") < cost("standard_s"))
    key = "fast_s" if fast else "standard_s"
    # Reserve 5.5 hours beyond the probe, plus 15% for fit length drift.
    batched = all("seeded_s" in p for p in pairs.values())
    if batched:
        # Different random streams can produce different lengths. Require
        # both lower wall time and higher aggregate throughput.
        batched = cost("batched_s") < cost("seeded_s") and (
            cost("batched_tokens") * cost("seeded_s")
            > cost("seeded_tokens") * cost("batched_s")
        )
    per_unit = cost(key)
    trials = 8 * sum(p[key] for p in pairs.values())
    for name, p in pairs.items():
        delta = max(0.0, p.get("seeded_s", 0.0) - p.get("batched_s", 0.0))
        if batched:
            # Up to 3 x 4 paired steps (4 are included in retained steps).
            trials += 12 * delta
        else:
            per_unit += (2 if name == "MedBookVQA" else 3) * delta
            trials += 8 * delta
    available = (remaining - 5.5 * 3600) / 1.15 - trials
    unit = int(available // per_unit)
    return {
        "fast_fit": fast,
        "grad_check": ok,
        "remaining_s": int(remaining),
        "short_steps": 14 * max(16, unit),
        "below_224": unit < 16,
        "weighted_fit_s": round(per_unit / 14, 2),
        "batch_sampling": batched,
        "target_margin_minutes": {
            str(n): round((available - per_unit * (n // 14)) * 1.15 / 60, 1)
            for n in [504, 602]
        },
        "pairs": pairs,
    }


def benchmark(p, tr, schedule):
    a = p.a
    if a.kernel_report:
        from . import kernel_bench

        return kernel_bench.benchmark(p, tr)
    if a.budget_file and (
        not a.short_mrcl
        or not a.fast_fit
        or set(a.speed_tasks) != set(tr)
        or not os.environ.get("MATC_SHORT_STOP_AT")
        or a.method != "matc"
        or a.h != 4
    ):
        raise ValueError("Automatic sizing requires mrcl_15h.sh auto")
    pairs = {}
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
            sampling_audit = a.batch_sampling and i == 1
            if sampling_audit:
                counters = p.tokens, p.completions, p.truncated
                original_start = stamp()
                old_batch, _ = dp.fit_batch(p, prompts)
                seeded_s = stamp() - original_start
                seeded_tokens = p.tokens - before
                seeded_profile = p.rollout_profile
                del old_batch
                p.tokens, p.completions, p.truncated = counters
                torch.manual_seed(a.seed + i + dp.rank() * 10000000)
            start = stamp()
            batch, _ = dp.learn_batch(p, prompts, batched=a.batch_sampling)
            generated = stamp()
            sampling_stats = {}
            if sampling_audit:
                sampling_stats = {
                    "seeded_s": round(seeded_s, 4),
                    "batched_s": round(generated - start, 4),
                    "seeded_tokens": seeded_tokens,
                    "seeded_profile": seeded_profile,
                    "batched_profile": p.rollout_profile,
                    "batched_tokens": p.tokens - before,
                }
            if meter:
                meter.phase = "update"
            # Only run the extra standard pass once per task. Same rollout,
            # same weights. Exclude it and the comparisons from the fast timer.
            audit = a.fast_fit and i == 1
            if audit:
                p.backward(batch)
                standard = stamp() - generated
                original = gradients(opt)
                p.model.zero_grad(set_to_none=True)
            update = stamp() if audit else generated
            fast_fit.backward(p, batch, opt)
            backward = stamp()
            if audit:
                check = compare_grads(opt, original)
                del original
            adam = stamp() if audit else backward
            opt.step()
            stop = stamp()
            elapsed = (generated - start) + (backward - update) + (stop - adam)
            if audit:
                pairs[name] = {
                    "standard_s": round(elapsed - (backward - update) + standard, 3),
                    "fast_s": round(elapsed, 3),
                    "gradients": check,
                    **sampling_stats,
                }
                if not dp.rank():
                    print(
                        json.dumps(
                            {
                                "task": name,
                                "standard_backward_ref_s": round(standard, 2),
                                **pairs[name],
                            }
                        ),
                        flush=True,
                    )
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
                **sampling_stats,
                **({"rollout_profile": p.rollout_profile} if a.fast_rollout else {}),
                "backward_ref_s": round(backward - update, 2),
                "optimizer_s": round(stop - adam, 2),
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
        if a.budget_file:
            budget = choose_budget(
                pairs, float(os.environ["MATC_SHORT_STOP_AT"]) - time.time()
            )
            print("MRCL budget after probe:", json.dumps(budget), flush=True)
            tmp = a.budget_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(budget, indent=2))
            tmp.replace(a.budget_file)
        print("Timing masks only. No results or checkpoints saved.", flush=True)
        print(
            "Seconds/step, warmups excluded:",
            {k: round(mean(v), 2) for k, v in measured.items()},
        )
        if set(measured) == set(steps):
            print(
                f"Fit-only projection: {projected(measured, steps):.2f} hours per MATC seed. Excludes selection, extra trials, history, evaluation, I/O and initialization. Lengths can change during training."
            )
