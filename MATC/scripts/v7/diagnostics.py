"""Read-only measurements for the two V7 hypotheses. Never rank or select a policy here."""

import math
import time
from contextlib import contextmanager
from statistics import mean

import torch

from src.matc_visual import extract_visual_tensors, normalize_visual_features


def visual_outputs(z):
    pool, deep = extract_visual_tensors(z)
    return normalize_visual_features(pool, deep, [len(pool)])


@contextmanager
def observe(p, report):
    """Keep real token/time costs, isolate the RNG and model mode of extra inference."""
    start = time.monotonic()
    before = (p.tokens, p.completions, p.truncated)
    training = p.model.training
    devices = [p.device.index] if p.device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices), torch.no_grad():
        p.model.eval()
        try:
            yield
        finally:
            p.model.train(training)
            for key, value, old in zip(
                ("tokens", "completions", "truncated"),
                (p.tokens, p.completions, p.truncated),
                before,
            ):
                report[key] = report.get(key, 0) + value - old
            report["seconds"] = report.get("seconds", 0.0) + time.monotonic() - start


def unique_images(rows, n, exclude=()):
    seen = set(exclude)
    out = []
    for r in rows:
        if r["id"] not in seen:
            out.append(r)
            seen.add(r["id"])
            if len(out) == n:
                break
    return out


def audit_panel(parts, a, warm, h):
    """Exclude whole image clusters touched by selection, trials and the first-task anchor."""
    fit = parts["fit"]
    seen = {r["id"] for key in ("text", "vision", "gate") for r in parts[key]}
    seen.update(r["id"] for r in fit[: (warm + h) * a.batch])
    seen.update(r["id"] for r in unique_images(fit, a.history))
    return unique_images(fit, a.diag_images, seen)


def paired_scores(p, rows, draws, seed, temp):
    # A fresh stream shared across the two checkpoints and interventions.
    torch.random.default_generator.manual_seed(seed)
    if p.device.type == "cuda":
        with torch.cuda.device(p.device):
            torch.cuda.manual_seed(seed)
    _, scores = p.sample([r for r in rows for _ in range(draws)], temp)
    return scores.reshape(len(rows), draws, 3).cpu()


def contrast(acc, fmt):
    zero = (acc == 0).all(1)
    full = (acc == 1).all(1)
    mixed = acc.amax(1) != acc.amin(1)
    return {
        "zero_rate": float(zero.float().mean()),
        "full_rate": float(full.float().mean()),
        "mixed_rate": float(mixed.float().mean()),
        "zero": int(zero.sum()),
        "full": int(full.sum()),
        "mixed": int(mixed.sum()),
        "constant_partial": int((~(zero | full | mixed)).sum()),
        "format_only": int((~mixed & (fmt.amax(1) != fmt.amin(1))).sum()),
    }


def text_probe(p, rows, seed):
    """Fixed questions with a cyclic permutation of distinct images."""
    if len(rows) < 2:
        return {"images": len(rows), "skip": "need_two_distinct_images"}
    shuffled = [
        {**row, "image": other["image"], "id": other["id"]}
        for row, other in zip(rows, rows[1:] + rows[:1])
    ]
    scores = paired_scores(p, rows, p.a.group, seed, 1.0)
    acc, fmt, extracted = scores.unbind(-1)
    wrong = paired_scores(p, shuffled, p.a.group, seed, 1.0)[:, :, 0]
    return {
        "images": len(rows),
        "draws": p.a.group,
        **contrast(acc, fmt),
        "accuracy": float(acc.mean()),
        "shuffled_accuracy": float(wrong.mean()),
        "image_gap": float((acc - wrong).mean()),
        "format": float(fmt.mean()),
        "extracted": float(extracted.mean()),
    }


def concentration(delta, valid):
    # Raw absolute log probability shifts, before clipping/normalization, per sequence.
    mass = delta.float() * valid
    total = mass.sum(1)
    k = (valid.sum(1).long() + 9) // 10
    order = torch.arange(delta.size(1), device=delta.device)
    top = (mass.sort(1, descending=True).values * (order[None, :] < k[:, None])).sum(1)
    signal = total > 0
    return {
        "sequences": len(total),
        "zero_delta": int((~signal).sum()),
        "top10_share": float((top[signal] / total[signal]).mean())
        if signal.any()
        else None,
    }


@torch.no_grad()
def vision_change(candidate, ref, vision_names):
    """Compare only selected ViT scalars with the task-entry ViT (frozen through T0)."""
    reference = dict(ref.named_parameters())
    count = 0
    accum = None
    for s, p, idx, m in candidate.entries:
        if s.name not in vision_names:
            continue
        old = reference[s.name].index_select(s.axis, idx)
        current = p.detach().index_select(s.axis, idx)
        delta = current.float() - old.float()
        master = m.detach() - old.float()
        vals = torch.stack(
            [
                (master != 0).sum(),
                (delta != 0).sum(),
                master.square().sum().double(),
                delta.square().sum().double(),
            ]
        )
        accum = vals if accum is None else accum + vals
        count += m.numel()
    if not count:
        return {"selected": 0}
    m, b, dm, db = accum.tolist()
    return {
        "selected": count,
        "master_changed": int(m),
        "model_changed": int(b),
        "master_fraction": m / count,
        "model_fraction": b / count,
        "master_l2": math.sqrt(dm),
        "model_l2": math.sqrt(db),
        "dtype": str(current.dtype),
    }


def comparison(values, base):
    if not values or len(values) != len(base):
        raise ValueError("Expected paired image clusters")
    diff = [a - b for a, b in zip(values, base)]
    wins = sum(d > 0 for d in diff)
    losses = sum(d < 0 for d in diff)
    return {
        "images": len(diff),
        "text_accuracy": mean(base),
        "accuracy": mean(values),
        "delta": mean(diff),
        "win": wins,
        "tie": len(diff) - wins - losses,
        "loss": losses,
    }


def audit_gate(answers, gate, audited):
    """Observed positive delta is descriptive, not a ground-truth false-negative label."""
    rows = {}
    for name, decision in gate.items():
        item = {
            "passed": decision["passed"],
            "gate": comparison(answers[name], answers["text"]),
        }
        if audited:
            item["audit"] = comparison(audited[name], audited["text"])
        rows[name] = item
    return rows


def summarize(reports):
    items = [
        item
        for rep in reports
        for item in rep.get("diagnostics", {}).get("trials", {}).values()
    ]
    result = {"candidates": len(items), "passed": sum(i["passed"] for i in items)}
    for split in ("gate", "audit"):
        tested = [i for i in items if split in i]
        positives = [i for i in tested if i[split]["delta"] > 0]
        rejected = sum(not i["passed"] for i in positives)
        result[split] = {
            "evaluated": len(tested),
            "positive": len(positives),
            "positive_rejected": rejected,
            "rejected_among_positive": rejected / len(positives) if positives else None,
        }
    return result


def drift(p, rows):
    """Compare normalized visual features before and after a retained task, on eval only."""
    distances = []
    for row in rows:
        inputs = p.encode([row])

        def features(tower, inputs=inputs):
            z = tower(
                inputs["pixel_values"].to(tower.dtype),
                grid_thw=inputs["image_grid_thw"],
            )
            return visual_outputs(z)

        current = features(p.visual)
        original = features(p.ref.model.visual)
        distances.append(
            float(
                sum(
                    (x - y).square().sum()
                    for x, y in zip(current, original, strict=True)
                )
            )
        )
    return {"images": len(rows), "d_z": mean(distances) if distances else None}
