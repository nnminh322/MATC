"""Read-only checkpoint replay, isolated counterfactual trials and matched comparisons."""

import argparse
import json
import os
from pathlib import Path
from statistics import mean

from .data import catalog, read_data, write_json


def add_commands(sub, integer):
    t = sub.add_parser(
        "table", help="Compare completed runs on the same protocol (CPU)"
    )
    t.add_argument("runs", type=Path, nargs="+")
    t.add_argument("--out", type=Path)
    for name in ("audit", "branch"):
        p = sub.add_parser(
            name,
            help="Replay saved task tickets"
            if name == "audit"
            else "Train isolated alternatives from a task boundary",
        )
        p.add_argument("run", type=Path)
        p.add_argument("--data-dir", type=Path)
        p.add_argument("--model-path")
        p.add_argument("--out", type=Path)
        p.add_argument(
            "--limit",
            type=integer,
            help="Evaluation prompts per task, default as recorded",
        )
        p.add_argument("--gen-batch", type=integer)
        if name == "audit":
            p.add_argument(
                "--after", nargs="+", type=int, help="0=base, 1..T=after each task"
            )
            p.add_argument("--tasks", nargs="+")
            p.add_argument("--caps", nargs="+", type=integer)
            p.add_argument(
                "--modes",
                nargs="+",
                choices=["original", "shuffle", "short", "mrcl", "mrcl-shuffle"],
                default=["original", "shuffle", "short"],
            )
        else:
            p.add_argument(
                "--task", required=True, help="Exact task name or one-based index"
            )
            p.add_argument(
                "--horizons", nargs="+", type=integer, default=[4, 8, 16, 32]
            )
            p.add_argument(
                "--arms",
                nargs="+",
                choices=["text", "gain", "vis", "gain2", "answer"],
                default=["text", "gain", "vis", "gain2", "answer"],
            )


def read(path):
    return json.loads(path.read_text())


def source(opts):
    cfg = read(opts.run / "config.json")
    if cfg["method"] == "v8a":
        raise ValueError(
            "V7 ticket diagnostics cannot restore a full-Text V8-A checkpoint"
        )
    result = read(opts.run / "results.json")
    a = argparse.Namespace(**cfg)
    a.data_dir = opts.data_dir or Path(cfg["data_dir"])
    a.lr = cfg.get("lr", 1e-6)
    a.reward = cfg.get("reward", "v7")
    a.epochs = cfg.get("epochs")
    a.diagnostics = False
    a.diag_images = cfg.get("diag_images", 32)
    if opts.model_path:
        a.model = opts.model_path
    if opts.limit:
        a.eval_limit = opts.limit
    if cfg.get("engine") == "vllm":
        print(
            "Checkpoint replay uses the HF decoder. Sampling and gate scores may differ from the vLLM source."
        )
        a.gen_batch = 4
        a.engine = "hf"
    if opts.gen_batch:
        a.gen_batch = opts.gen_batch
    if cfg["datasets"] != {k: m["rev"] for k, m in catalog(a.benchmark).items()}:
        raise ValueError("Dataset revision differs from the source run")
    completed = len(result["reports"])
    if opts.command == "audit":
        opts.after = opts.after or list(range(completed + 1))
        if min(opts.after) < 0 or max(opts.after) > completed:
            raise ValueError("Unavailable checkpoint")
        if a.sample and any(m.startswith("mrcl") for m in opts.modes):
            raise ValueError("The native audit uses the complete MRCL index")
        if opts.tasks and set(opts.tasks) - set(result["tasks"]):
            raise ValueError("Unknown evaluation task")
        opts.caps = opts.caps or sorted({a.max_new_tokens, 1024})
        a.raw_prompts = any(m.startswith("mrcl") for m in opts.modes)
        if a.raw_prompts and a.benchmark != "mrcl":
            raise ValueError("MRCL prompts require MRCL data")
        last = max(opts.after)
    else:
        if a.method != "matc":
            raise ValueError("Use a source MATC run for branch comparisons")
        last = (
            int(opts.task)
            if opts.task.isdigit()
            else result["tasks"].index(opts.task) + 1
        )
        if not 1 <= last <= completed:
            raise ValueError("Task has not completed")
        opts.index = last - 1
    needed = [opts.run / f"ticket-{i:02}.pt" for i in range(1, last + 1)]
    missing = [str(f) for f in needed if not f.is_file()]
    if missing:
        raise FileNotFoundError(
            "Need server checkpoints, logs alone are insufficient: "
            + ", ".join(missing)
        )
    dest = opts.out or opts.run.with_name(
        opts.run.name
        + "-"
        + opts.command
        + ("-" + str(last) if opts.command == "branch" else "")
    )
    if (
        dest.resolve() == opts.run.resolve()
        or opts.run.resolve() in dest.resolve().parents
    ):
        raise ValueError("Choose a separate directory outside the source run")
    if opts.command == "branch" and cfg.get("world_size", 1) != 1:
        print(
            "Single-process counterfactual. Rollout RNG differs from the multi-rank source run."
        )
    a.output_dir = dest
    return a, result, needed


def execute(opts):
    if opts.command == "table":
        from .table import compare

        return compare(opts.runs, opts.out)
    a, result, paths = source(opts)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("Checkpoint experiments require CUDA")
    from run import schedule

    from .policy import Policy
    from .tickets import restore_patch
    from .train import Run, load, load_backbone

    manifest = json.loads(
        json.dumps(
            {
                "args": vars(opts),
                "source": read(opts.run / "config.json"),
                "tickets": [
                    (f.name, f.stat().st_size, f.stat().st_mtime_ns) for f in paths
                ],
            },
            default=str,
        )
    )
    marker = a.output_dir / "experiment.json"
    if marker.exists() and read(marker) != manifest:
        raise ValueError("Different experiment settings. Choose a new --out")
    if not marker.exists() and marker.parent.exists() and any(marker.parent.iterdir()):
        raise ValueError("Use an empty --out")
    write_json(marker, manifest)
    tr, te = read_data(a)
    if result["tasks"] != list(tr):
        raise ValueError("Task order mismatch")
    model, processor = load_backbone(a, a.revision)
    run = Run(a, Policy(model, processor, a), schedule)
    if opts.command == "branch":
        return branch(run, tr, te, opts, result, paths)
    rows = []
    for j in range(len(paths) + 1):
        if j:
            restore_patch(model, run.gs, load(paths[j - 1]))
        if j not in opts.after:
            continue
        for k, (name, samples) in enumerate(te.items()):
            if opts.tasks and name not in opts.tasks:
                continue
            for cap in opts.caps:
                for mode in opts.modes:
                    summary = audit(
                        run.policy,
                        samples,
                        mode,
                        cap,
                        a.seed + 900000 + k,
                        a.output_dir / f"T{j}-{name}-{cap}-{mode}",
                    )
                    row = dict(after=j, task=name, cap=cap, mode=mode, **summary)
                    if (
                        mode == "original"
                        and cap == a.max_new_tokens
                        and result["accuracy"][j][k] is not None
                        and not opts.limit
                    ):
                        row["difference_from_log"] = (
                            summary["accuracy"] - result["accuracy"][j][k]
                        )
                    rows.append(row)
                    write_json(a.output_dir / "audit.json", rows)
                    audit_table(rows, a.output_dir / "audit.md")
                    print(row, flush=True)


def shuffled(rows, grid):
    """Rotate distinct images within identical grids. Preserve all questions and order."""
    buckets = {}
    for row in rows:
        buckets.setdefault(grid(row), {})[row["id"]] = row["image"]
    alt = {}
    for items in buckets.values():
        ids = list(items)
        if len(ids) > 1:
            alt.update(
                {idx: (nxt, items[nxt]) for idx, nxt in zip(ids, ids[1:] + ids[:1])}
            )
    return [
        dict(r, id=alt[r["id"]][0], image=alt[r["id"]][1]) if r["id"] in alt else None
        for r in rows
    ]


def audit(policy, rows, mode, cap, seed, path):
    """Score both verifiers on identical generations. Unmatched grids are never counted as swaps."""
    import torch

    from .mrcl import evaluate
    from .policy import score

    dest = path.with_suffix(".json")
    if dest.exists():
        return read(dest)["summary"]
    original = policy.mode
    oldcap = policy.a.max_new_tokens
    official = mode.startswith("mrcl") or (
        policy.a.profile == "full" and mode != "short"
    )
    policy.mode = "eval" if official else ("short" if mode == "short" else "v7")
    policy.a.max_new_tokens = cap
    swap = mode.endswith("shuffle")
    try:

        def grid(row):
            return tuple(policy.encoded(row)["image_grid_thw"].flatten().tolist())

        # Leave unmatched prompts in both generation batches to preserve pairing.
        partners = shuffled(rows, grid) if swap else rows
        panel = [p or r for p, r in zip(partners, rows)]
        torch.manual_seed(seed)
        policy.capture = []
        _, scores = policy.sample(panel, 0.0 if official else 0.5)
        records = policy.capture
        if len(records) != len(rows):
            raise ValueError("Capture mismatch")
        native = (
            evaluate([x["text"] for x in records], rows)
            if policy.a.benchmark == "mrcl"
            else [None] * len(rows)
        )
        valid = []
        for idx, (r, other, rec, s, v) in enumerate(
            zip(rows, partners, records, scores.tolist(), native)
        ):
            strict, fmt, ex = score(rec["text"], r)
            rec.update(
                index=idx,
                image_id=r["id"],
                input_id=other["id"] if other else None,
                question=r["q"],
                target=r["a"],
                accuracy=s[0],
                strict=strict,
                extracted=ex,
                format=fmt,
                mrcl=v,
            )
            if other:
                valid.append(rec)
        summary = {"n": len(valid), "total": len(rows)}
        for k in (
            "accuracy",
            "strict",
            "mrcl",
            "format",
            "extracted",
            "truncated",
            "tokens",
        ):
            summary[k] = (
                mean(r[k] for r in valid) if valid and valid[0][k] is not None else None
            )
        extracted = [r for r in valid if r["extracted"]]
        summary["conditional"] = (
            mean(r["strict"] for r in extracted) if extracted else None
        )
        if swap:
            audit(
                policy,
                rows,
                "mrcl" if mode == "mrcl-shuffle" else "original",
                cap,
                seed,
                path.with_name(
                    path.name.removesuffix(mode)
                    + ("mrcl" if mode == "mrcl-shuffle" else "original")
                ),
            )
            ref = read(
                path.with_name(
                    path.name.removesuffix(mode)
                    + ("mrcl" if mode == "mrcl-shuffle" else "original")
                    + ".json"
                )
            )["predictions"]
            summary["paired_real"] = (
                mean(ref[r["index"]]["accuracy"] for r in valid) if valid else None
            )
            summary["image_gap"] = (
                summary["paired_real"] - summary["accuracy"] if valid else None
            )
        write_json(dest, {"summary": summary, "predictions": records})
        return summary
    finally:
        policy.mode = original
        policy.capture = None
        policy.a.max_new_tokens = oldcap


def audit_table(rows, path):
    lines = [
        "# Checkpoint audit · %",
        "",
        "| After | Task | Cap | Mode | N | Score | Strict | MRCL | Box | Strict given box | Truncated | Real − shuffle | Δ log |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        data = [str(r[k]) for k in ("after", "task", "cap", "mode", "n")]
        for k in (
            "accuracy",
            "strict",
            "mrcl",
            "extracted",
            "conditional",
            "truncated",
            "image_gap",
            "difference_from_log",
        ):
            data.append("—" if r.get(k) is None else f"{r[k] * 100:.2f}")
        lines.append("| " + " | ".join(data) + " |")
    path.write_text("\n".join(lines) + "\n")


def branch(run, tr, te, opts, result, paths):
    """Rebuild history solely from earlier tickets and their authorized fitting splits."""
    import copy

    import torch

    from . import diagnostics as diag
    from .tickets import (
        SparseAdam,
        activate,
        parameters,
        propose,
        restore_patch,
        update_history,
    )
    from .train import load

    a, p = run.a, run.policy
    j = opts.index
    task = list(tr)[j]
    parts = tr[task]
    report = result["reports"][j]
    seed = a.seed + (j + 1) * 1000000
    text, vision = run.branches
    lm_names = {g.group_id for g in text}
    patch = load(paths[j])
    lm = {k: v for k, v in patch["mask"].items() if k in lm_names}
    # Only the selected indices are used from task j, never its final weights.
    del patch
    warm, n = report["warm"], report["steps"]
    if any(h > n - warm for h in opts.horizons):
        raise ValueError(f"At most {n - warm} post-warmup steps")
    torch.manual_seed(a.seed)
    update_history(p, run.branches, run.history, tr[next(iter(tr))]["fit"], anchor=True)
    for k in range(j):
        restore_patch(p.model, run.gs, load(paths[k]))
        torch.manual_seed(a.seed + (k + 1) * 1000000 + 400000)
        update_history(p, run.branches, run.history, tr[list(tr)[k]]["fit"])
        print("Restored", list(tr)[k], flush=True)
    activate(p.model, set())
    p.ref = copy.deepcopy(p.model.eval()).requires_grad_(False)
    before = {}
    panel = parts["vision"]
    with diag.observe(p, {}):
        before["pre"] = diag.text_probe(p, panel, seed + 500000)
    opt = SparseAdam(p.model, run.gs, lm, lr=a.lr)
    run.learn(opt, parts["fit"], 0, warm, seed)
    prior = opt.master()
    del opt
    with diag.observe(p, {}):
        before["post"] = diag.text_probe(p, panel, seed + 500000)
    options = {}
    stats = {}
    for kind in ("matc", "raw2", "answer"):
        if (
            kind != "matc"
            and ("gain2" if kind == "raw2" else "answer") not in opts.arms
        ):
            continue
        a.method = kind
        props, stats[kind] = propose(
            p, vision, panel, run.history, run.budget, seed + 200000
        )
        if kind == "matc":
            options.update(props)
        elif kind == "raw2" and "gain2" in props:
            options["gain2"] = props["gain2"]
        elif kind == "answer" and "vis" in props:
            options["answer"] = props["vis"]
    a.method = "matc"
    requested = list(dict.fromkeys(["text"] + opts.arms))
    arms = {"text": lm}
    for key in requested:
        if key in options:
            arms[key] = lm | options[key][0]
    union = {}
    for mask in arms.values():
        for key, ids in mask.items():
            union.setdefault(key, set()).update(ids)
    star = SparseAdam(
        p.model, run.gs, {k: sorted(v) for k, v in union.items()}, prior, lr=a.lr
    )
    # Fixed alternatives. Evaluation never influences the arm list, updates or gate.
    snapshots = sorted(set(opts.horizons + [n - warm]))
    write_json(
        run.out / "proposals.json",
        {
            "task": task,
            "warm": warm,
            "original_gate": report.get("gate"),
            "probes": before,
            "stats": stats,
            "arms": arms,
            "missing": [k for k in requested if k not in arms],
        },
    )

    def evaluate():
        scores = {}
        with diag.observe(p, {}):
            for k, name in enumerate(list(tr)[: j + 1]):
                torch.manual_seed(a.seed + 900000 + k)
                _, values = p.sample(te[name], 0.0 if a.profile == "full" else 0.5)
                scores[name] = float(values[:, 0].mean())
        return scores

    # The original entry scores on a changed panel would be invalid. Re-evaluate the entry policy.
    base = p.model
    p.model = p.ref
    try:
        entry = evaluate()
    finally:
        p.model = base
    observations = []
    for name, mask in arms.items():
        star.apply()
        opt = SparseAdam(p.model, run.gs, mask, prior, lr=a.lr)
        start = warm
        for h in snapshots:
            run.learn(opt, parts["fit"], start, warm + h, seed)
            start = warm + h
            current = evaluate()
            old = [entry[t] - current[t] for t in entry if t != task]
            with diag.observe(p, {}):
                changes = diag.vision_change(opt, p.ref, parameters(vision))
                drift = {
                    t: diag.drift(p, diag.unique_images(te[t], a.diag_images))
                    for t in entry
                }
            observations.append(
                {
                    "arm": name,
                    "h": h,
                    "step": start,
                    "scores": current,
                    "learn": current[task] - entry[task],
                    "forget": mean(old) if old else None,
                    "vision": changes,
                    "drift": drift,
                }
            )
            write_json(
                run.out / "branches.json",
                {"task": task, "entry": entry, "observations": observations},
            )
            branch_table(task, observations, run.out / "branches.md")
            print(name, h, current, flush=True)
        del opt


def branch_table(task, rows, path):
    lines = [
        f"# {task} · isolated trials, percentage points",
        "",
        "| Arm | H | Step | Learn | Forget | Δ Learn vs text | Δ Forget vs text | BF16 changed (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    text = {r["h"]: r for r in rows if r["arm"] == "text"}
    for r in rows:
        vals = [r["arm"], str(r["h"]), str(r["step"])]
        for ref in (None, text[r["h"]]):
            for key in ("learn", "forget"):
                vals.append(
                    "—"
                    if r[key] is None
                    else f"{100 * (r[key] - (ref[key] if ref else 0)):+.2f}"
                )
        vals.append(f"{100 * r['vision'].get('model_fraction', 0):.3f}")
        lines.append("| " + " | ".join(vals) + " |")
    path.write_text("\n".join(lines) + "\n")
