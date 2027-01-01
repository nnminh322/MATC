"""Completed-run comparison. No benchmark, seed, model or test-subset mixing."""

import json
import statistics
from pathlib import Path

from .data import SEQUENCES

PAPER = {
    "Zero-shot¹": [57.39, 3.31, 35.38, 36.00, 41.60, None, None, 34.74],
    "Full SFT": [52.12, 5.70, 37.37, 71.75, 34.55, 62.77, 40.30, 50.20],
    "Zero-shot²": [48.73, 20.77, 39.06, 24.75, 38.95, None, None, 34.45],
    "GRPO\\*": [58.23, 32.72, 62.20, 60.25, 47.35, 58.67, 52.15, 55.06],
    "GRPO": [60.61, 15.26, 56.21, 66.50, 43.70, 59.34, 48.46, 51.85],
    "Dr.GRPO": [54.84, 11.03, 56.03, 58.75, 42.85, 55.29, 44.70, 50.07],
    "GSPO": [58.40, 43.20, 48.82, 83.25, 46.00, 70.07, 55.93, 61.82],
    "CPO": [68.93, 73.71, 65.66, 78.50, 49.80, 69.73, 67.32, 67.69],
}
KEYS = (
    "benchmark",
    "datasets",
    "profile",
    "sample",
    "model",
    "revision",
    "backbone",
    "batch",
    "group",
    "lr",
    "epochs",
    "steps",
    "reward",
    "max_new_tokens",
    "image_tokens",
    "eval_limit",
    "gen_batch",
    "micro_batch",
    "cal",
    "gate",
    "draws",
    "h",
    "history",
    "world_size",
    "engine",
    "bucket",
    "kv_gib",
    "eager",
    "vllm",
    "micro_tokens",
    "eval_repetition_penalty",
    "rtx96",
    "short_mrcl",
    "fit_kernel",
    "fast_fit",
    "fast_rollout",
    "batch_sampling",
    "short_steps",
)
METRICS = ["MFT", "MFN", "MTA", "Learn", "Forget", "FM"]


def row(values):
    return (
        "| "
        + " | ".join(
            "—" if x is None else f"{x:.2f}" if isinstance(x, (float, int)) else x
            for x in values
        )
        + " |"
    )


def compare(paths, out=None):
    groups = {}
    ref = None
    initial = {}
    for path in paths:
        path = Path(path)
        c = json.loads((path / "config.json").read_text())
        r = json.loads((path / "results.json").read_text())
        if (
            "percent" not in r
            or len(r["accuracy"]) != len(r["tasks"]) + 1
            or len(r["reports"]) != len(r["tasks"])
        ):
            raise ValueError(f"Incomplete run: {path}")
        if r["tasks"] != list(SEQUENCES[c["benchmark"]]):
            raise ValueError("Task order mismatch")
        for key, val in {
            "engine": "hf",
            "eval_repetition_penalty": 1.0,
            "rtx96": False,
            "short_mrcl": False,
            "fit_kernel":"standard",
            "fast_fit": False,
            "fast_rollout": False,
            "batch_sampling": False,
            "bucket": False,
            "eager": False,
            "world_size": 1,
            "lr": 1e-6,
            "reward": "v7",
        }.items():
            c.setdefault(key, val)
        settings = {k: c.get(k) for k in KEYS}
        settings["objective"] = "gspo" if c["method"] == "v8a" else "v7"
        settings["retained"] = [item["steps"] for item in r["reports"]]
        if ref is None:
            ref = settings
        if settings != ref:
            raise ValueError(
                f"Protocols differ for {path}: {[k for k in settings if ref[k] != settings[k]]}"
            )
        seed = c["seed"]
        if c["short_mrcl"] and any(
            (v is None) != (j >= i)
            for i, scores in enumerate(r["accuracy"])
            for j, v in enumerate(scores)
        ):
            raise ValueError(f"Invalid seen-task matrix: {path}")
        if any(
            (x is None) != (y is None) or (x is not None and abs(x - y) > 1e-6)
            for x, y in zip(
                initial.setdefault(seed, r["accuracy"][0]),
                r["accuracy"][0],
                strict=True,
            )
        ):
            raise ValueError(f"Initial evaluations differ for seed {seed}")
        g = groups.setdefault(c["method"], {})
        if seed in g:
            raise ValueError("Duplicate method and seed")
        g[seed] = r
    seeds = sorted(initial)
    if any(sorted(g) != seeds for g in groups.values()):
        raise ValueError("Use identical paired seeds for every method")
    tasks = r["tasks"]
    header = ["Run"] + tasks + METRICS + ["Vision", "GPU h"]
    lines = [
        f"# {c['benchmark']} · {c['model']} · {c['profile']} · seeds {seeds}",
        "",
        f"{c['engine']} · {c['world_size']} GPU · Steps {settings['retained']} · {c['batch']} × G={c['group']} · LR {c['lr']} · cap {c['max_new_tokens']} · test {c['eval_limit'] or 'all'} · {c['reward']}",
        "",
        f"Test repetition penalty {c['eval_repetition_penalty']} · {sum(settings['retained'])} retained steps"
        + (" · reduced 4B budget (paper: 2700)" if c["rtx96"] and sum(settings["retained"]) < 2700 else ""),
        "",
        row(header),
        row(["---"] + ["---:"] * (len(header) - 1)),
    ]
    avg = statistics.mean
    if not c["short_mrcl"]:
        lines.append(
            row(
                ["Zero-shot"]
                + [100 * avg(x[j] for x in initial.values()) for j in range(len(tasks))]
                + [None] * 8
            )
        )
    ours = None
    for name, g in groups.items():
        last = [
            100 * avg(v["accuracy"][-1][j] for v in g.values())
            for j in range(len(tasks))
        ]
        vals = [
            None
            if c["short_mrcl"] and k == "Learn"
            else avg(v["percent"][k] for v in g.values())
            for k in METRICS
        ]
        if name in ("matc", "v8a"):
            label = "MATC V8-A" if name == "v8a" else "MATC"
            ours = [f"{label} (ours, {sum(settings['retained'])} steps)"] + last + vals[:3]
        opened = avg(
            sum(z["winner"] != "text" for z in v["reports"]) for v in g.values()
        )
        cost = avg(v["stats"]["seconds"] / 3600 for v in g.values()) * c["world_size"]
        lines.append(row([name] + last + vals + [f"{opened:g}/{len(tasks)}", cost]))
    if "matc" in groups and len(groups) > 1:
        lines += [
            "",
            "## MATC − control, percentage points",
            "",
            row(
                [
                    "Control",
                    "Δ MFN",
                    "Δ MTA",
                    "Δ Learn",
                    "Δ Forget",
                    "W/L/T MFN seeds",
                    "MFN",
                    "Learn/Forget",
                ]
            ),
            row(["---"] + ["---:"] * 7),
        ]
        for name, g in groups.items():
            if name == "matc":
                continue

            def deltas(metric, g=g):
                return [
                    groups["matc"][s]["percent"][metric] - g[s]["percent"][metric]
                    for s in seeds
                ]

            diff = deltas("MFN")
            gain, ret, learn, forget = [
                None if c["short_mrcl"] and k == "Learn" else avg(deltas(k))
                for k in ("MFN", "MTA", "Learn", "Forget")
            ]
            counts = "/".join(
                map(
                    str,
                    [
                        sum(d > 0 for d in diff),
                        sum(d < 0 for d in diff),
                        sum(d == 0 for d in diff),
                    ],
                )
            )
            win = lambda l, f: (l >= 1 and f <= 0.5) or (l >= -0.5 and f <= -1)
            lines.append(
                row(
                    [
                        name,
                        gain,
                        ret,
                        learn,
                        forget,
                        counts,
                        "WIN" if gain > 0 else "LOSS" if gain < 0 else "TIE",
                        "—"
                        if learn is None
                        else "WIN"
                        if win(learn, forget)
                        else "LOSS"
                        if win(-learn, -forget)
                        else "MIXED",
                    ]
                )
            )
        lines += [
            "",
            "Descriptive only. Learn/Forget requires ≥1 pp improvement with ≤0.5 pp deterioration on the other axis. No significance claim.",
        ]
    if c["profile"] == "full" and c["backbone"] == "q3-4b" and c["benchmark"] == "mrcl":
        lines += [
            "",
            "## MRCL 4B · published references and local MATC",
            "",
            "[CPO Table 2](https://github.com/MaolinLuo/CPO/blob/3f1b69fe3dc1610b29c4413cca39813384a07f9c/assets/qwen3-vl-4b-mrcl.png)",
            "",
            "Reference only. Published RL rows use 2700 steps. Local MATC uses a different trainer and fit split. No paired win/loss against published results.",
            "",
            row(["Method"] + tasks + METRICS[:3]),
            row(["---"] + ["---:"] * 8),
        ]
        lines.extend(row([k] + v) for k, v in PAPER.items())
        if ours:
            lines.append(row(ours))
    text = "\n".join(lines) + "\n"
    print(text)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text)
    return text


def live(out, tasks, matrix, reports):
    """Show the fixed denominator and the expanding one separately at each checkpoint."""
    header = ["After"] + tasks + ["Seen", "All", "Winner"]
    lines = [
        "# Live evaluation (%)",
        "",
        row(header),
        row(["---"] + ["---:"] * (len(header) - 1)),
    ]
    for i, vals in enumerate(matrix):
        if not i and all(x is None for x in vals):
            continue
        lines.append(
            row(
                [tasks[i - 1] if i else "Zero-shot"]
                + [None if x is None else x * 100 for x in vals]
                + [
                    100 * statistics.mean(vals[:i]) if i else None,
                    100 * statistics.mean(vals) if None not in vals else None,
                    reports[i - 1]["winner"] if i else None,
                ]
            )
        )
    (out / "live.md").write_text("\n".join(lines) + "\n")
