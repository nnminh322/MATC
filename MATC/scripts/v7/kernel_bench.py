"""Disposable, paired fit-kernel screen. No test data, training run or checkpoint."""

import copy
import gc
import json
import math
import time
from statistics import mean

import torch

from . import fast_fit
from . import parallel as dp
from .fit_plan import KERNELS, layout, plan
from .speed import gradients, representative, stamp
from .tickets import SparseAdam, groups

MIN_COS = 0.9999
MAX_ERROR = 0.015


@torch.no_grad()
def snapshot(opt):
    # Simulate the next AdamW delta from cloned first/second moments. All
    # master weights use the same step and zero decay in SparseAdam.
    out = {}
    group = opt.opt.param_groups[0]
    assert group["weight_decay"] == 0
    for side, g in gradients(opt).items():
        states = [
            opt.opt.state[m]
            for s, _, _, m in opt.entries
            if (".language_model." in s.name) == (side == "text")
        ]
        delta = torch.nn.Parameter(torch.zeros_like(g))
        adam = torch.optim.AdamW(
            [delta],
            lr=group["lr"],
            eps=group["eps"],
            betas=group["betas"],
            weight_decay=0.0,
            foreach=False,
        )
        adam.state[delta] = {
            "step": states[0]["step"].clone(),
            **{
                key: torch.cat([st[key].flatten() for st in states])
                for key in ("exp_avg", "exp_avg_sq")
            },
        }
        delta.grad = g
        adam.step()
        out[side + "_grad"] = g
        out[side + "_adam"] = delta.detach()
    return out


def compare(ref, actual):
    checks = {}
    for key, x in ref.items():
        y = actual[key]
        norm = float(x.norm())
        if not norm or not math.isfinite(norm) or not torch.isfinite(y).all():
            checks[key] = None
        else:
            checks[key] = {
                "norm": norm,
                "cosine": float(
                    torch.nn.functional.cosine_similarity(x, y, dim=0, eps=1e-30)
                ),
                "relative_l2": float((x - y).norm()) / norm,
            }
            if not all(math.isfinite(v) for v in checks[key].values()):
                checks[key] = None
    return checks


def passes(checks):
    return bool(checks) and all(
        x and x["cosine"] >= MIN_COS and x["relative_l2"] <= MAX_ERROR
        for x in checks.values()
    )


def per_rank(value):
    if dp.world() == 1:
        return [value]
    results = [None] * dp.world()
    dp.dist.all_gather_object(results, value)
    return results


def measure(p, batch, opt, kernel):
    """There are no distributed calls inside backward. Rendezvous before reducing dW."""
    opt.sliced.clear()
    p.model.zero_grad(set_to_none=True)
    flag = torch.zeros((), device=p.device, dtype=torch.int32)
    meter = getattr(p, "monitor", None)
    if meter:
        meter.stats()
        meter.phase = "update"
    torch.cuda.reset_peak_memory_stats()
    start = stamp()
    try:
        stats = fast_fit.backward(p, batch, opt, kernel=kernel) or {}
        torch.cuda.synchronize()
    except torch.cuda.OutOfMemoryError:
        flag.fill_(1)
    elapsed = stamp() - start
    if dp.sum_tensor(flag).item():
        opt.sliced.clear()
        p.model.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        dp.barrier()
        return {"oom": True}, None
    stats.update(
        backward_ref_s=round(elapsed, 4),
        trainer_peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
    )
    if meter:
        meter.phase = "other"
        stats.update(meter.stats())
    # Diagnostics and gradient comparisons are outside the timing window.
    ranks = per_rank(stats)
    return {
        "by_rank": ranks,
        "backward_ref_s": max(x["backward_ref_s"] for x in ranks),
    }, snapshot(opt)


def padding_stats(p, batch):
    rows, answers = batch[:2]
    q = [p.encoded(r)["input_ids"].shape[1] for r in rows]
    a = list(map(len, answers))
    d = {"valid": sum(q) + sum(a)}
    for tight, key in [(False, "original"), (True, "tight")]:
        chunks = plan(q, a, p.a.micro_batch, p.a.micro_tokens, True, tight)
        d[key] = {"chunks": len(chunks), "positions": layout(chunks, q, a)}
    return d


def summary(records, candidates):
    """Project a separate 15h training window. Keep the previous overhead assumptions."""
    profiles = {}
    for kernel in candidates:
        by_task = {}
        for t, runs in records.items():
            by_task[t] = mean(
                row["rollout_s"]
                + row["optimizer_s"]
                + (
                    min(
                        row["standard"]["backward_ref_s"],
                        row["repeat"]["backward_ref_s"],
                    )
                    if kernel == "standard"
                    else row[kernel]["backward_ref_s"]
                )
                for row in runs
            )
        per_unit = sum((2 if t == "MedBookVQA" else 3) * v for t, v in by_task.items())
        extra = 8 * sum(by_task.values())
        seconds = (15 * 3600 - 300 - 5.5 * 3600) / 1.15 - extra
        profiles[kernel] = {
            "weighted_fit_s": round(per_unit / 14, 3),
            "steps_15h": 14 * max(0, int(seconds // per_unit)),
            "fits_504": seconds >= 36 * per_unit,
            "projected_hours": {
                str(n): round(5.5 + 1.15 * (extra + per_unit * (n // 14)) / 3600, 2)
                for n in (280, 504, 602)
            },
            "seconds_by_task": {t: round(v, 3) for t, v in by_task.items()},
        }
    winner = min(profiles, key=lambda k: profiles[k]["weighted_fit_s"])
    if (
        profiles[winner]["weighted_fit_s"]
        >= 0.98 * profiles["standard"]["weighted_fit_s"]
    ):
        winner = "standard"
    return {
        "recommended_kernel": winner,
        "profiles": profiles,
        "steps_15h": profiles[winner]["steps_15h"],
    }


def save(path, data):
    if not dp.rank():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
        tmp.replace(path)


def benchmark(p, tr):
    a = p.a
    start = time.monotonic()
    branches = groups(p.model)
    mask = representative(branches)
    p.ref = copy.deepcopy(p.model.eval()).requires_grad_(False)
    records = {}
    failures = {}
    report = {
        "complete": False,
        "min_cosine": MIN_COS,
        "max_relative_l2": MAX_ERROR,
        "records": records,
        "rejected": failures,
        "world_size": dp.world(),
        "projection": {
            "separate_training_hours": 15,
            "soft_stop_minutes": 5,
            "non_fit_hours": 5.5,
            "fit_margin": 0.15,
            "extra_trials_per_task": 8,
        },
        "settings": {
            k: getattr(a, k)
            for k in (
                "seed",
                "model",
                "batch",
                "group",
                "lr",
                "micro_batch",
                "micro_tokens",
                "gen_batch",
                "kv_gib",
                "max_new_tokens",
                "batch_sampling",
                "fast_rollout",
                "timed_steps",
            )
        },
    }
    save(a.kernel_report, report)
    # Fail early on the previously worst case. No cross-task optimizer state.
    tasks = sorted(dict.fromkeys(a.speed_tasks), key=lambda t: t != "Navigation")
    for name in tasks:
        fit = tr[name]["fit"]
        opt = SparseAdam(p.model, branches[0] + branches[1], mask, lr=a.lr)
        initial = opt.master()
        records[name] = []
        for i in range(1 + a.timed_steps):
            torch.manual_seed(a.seed + i + dp.rank() * 10000000)
            prompts = [fit[(i * a.batch + j) % len(fit)] for j in range(a.batch)]
            before = p.tokens
            started = stamp()
            batch, stat = dp.learn_batch(p, prompts, batched=a.batch_sampling)
            rollout = stamp() - started
            if not i:
                p.backward(batch)
                opt.step()
                del batch
                continue
            row = {
                "rollout_s": round(rollout, 4),
                "tokens": p.tokens - before,
                "contrast": stat["contrast"],
                "padding_by_rank": per_rank(padding_stats(p, batch)),
                "rollout_by_rank": per_rank(getattr(p, "rollout_profile", {})),
            }
            records[name].append(row)
            row["standard"], original = measure(p, batch, opt, "standard")
            if original is None:
                raise RuntimeError("Reference backward ran out of memory")
            variants = [k for k in KERNELS if k != "standard" and k not in failures]
            if name == "Navigation" and i == 1:
                # Diagnostic only. Never eligible for training.
                variants.append("prefix")
            for k in variants + ["repeat"]:
                detail, current = measure(
                    p, batch, opt, "standard" if k == "repeat" else k
                )
                checks = compare(original, current) if current is not None else {}
                del current
                # Keep the schedule identical on every rank, including at a
                # floating-point threshold. Both norms use global gradients.
                detail.update(checks=checks, passed=all(per_rank(passes(checks))))
                row[k] = detail
                if not detail["passed"] and k not in ("repeat", "prefix"):
                    failures[k] = name
                if not dp.rank():
                    print(
                        json.dumps({"task": name, "sample": i, "kernel": k, **detail}),
                        flush=True,
                    )
                save(a.kernel_report, report)
            del original
            if row["repeat"].get("oom"):
                raise RuntimeError("Repeated reference ran out of memory")
            # Only the ordinary reference updates the disposable model.
            started = stamp()
            opt.step()
            row["optimizer_s"] = round(stamp() - started, 4)
            del batch
            save(a.kernel_report, report)
        SparseAdam(p.model, branches[0] + branches[1], mask, initial, lr=a.lr).apply()
        del opt, initial
    stable = all(r["repeat"]["passed"] for runs in records.values() for r in runs)
    eligible = [k for k in KERNELS if k == "standard" or (stable and k not in failures)]
    result = summary(records, eligible)
    report.update(
        complete=True,
        reference_stable=stable,
        probe_minutes=round((time.monotonic() - start) / 60, 2),
        **result,
    )
    save(a.kernel_report, report)
    if not dp.rank():
        print("Disposable screen only. Reference repeat passed:", stable, flush=True)
        print(json.dumps(result, indent=2), flush=True)
