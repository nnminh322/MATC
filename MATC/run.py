#!/usr/bin/env python3
"""One-GPU MATC V7 launcher. Planning and data prep do not import Torch."""

import argparse
import json
import math
import os
from pathlib import Path

from scripts.v7.data import ROOT, SEQUENCES, catalog, prepare, read_data

# prompt batch, group size, train steps per task (None = one pass, min 64),
# cal per modality, gate images, draws/image, test limit, history size, generation cap, image tokens
PROFILES = {
    "smoke": (2, 2, 3, 4, 4, 1, 4, 1, 64, 128),
    "fast": (8, 4, 64, 32, 128, 2, 128, 16, 256, 256),
    "main": (16, 8, None, 128, 512, 4, 0, 256, 1024, 512),
}
MODELS = {size: f"Qwen/Qwen2.5-VL-{size.upper()}-Instruct" for size in ("3b", "7b")}


def integer(v):
    n = int(v)
    if n <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return n


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    report = sub.add_parser(
        "report", help="Summarize a run with --diagnostics (CPU only)"
    )
    report.add_argument("directory", type=Path)
    for name, help_text in [
        ("data", "Download, verify and index the pinned dataset"),
        ("check", "Inspect local splits and verify images"),
        ("plan", "Estimate work without a GPU or a download"),
        ("train", "Train and evaluate on a single CUDA GPU"),
    ]:
        s = sub.add_parser(name, help=help_text)
        s.add_argument(
            "--benchmark", choices=list(SEQUENCES), default="icml7", type=str.lower
        )
        s.add_argument("--data-dir", default=ROOT / "data", type=Path)
        s.add_argument(
            "--sample", action="store_true", help="Small first-shard subset, smoke only"
        )
        if name in ("data", "train"):
            s.add_argument("--workers", type=integer, default=3)
            s.add_argument(
                "--keep-raw",
                action="store_true",
                help="Keep downloaded archives after indexing",
            )
            if name == "data":
                continue
            s.add_argument(
                "--download",
                action="store_true",
                help="Prepare missing data before training",
            )
        s.add_argument(
            "--diagnostics",
            action="store_true",
            help="Measure paired Text-First, Vision drift and rejected proposals",
        )
        s.add_argument(
            "--diag-images",
            type=integer,
            help="Image limit per diagnostic panel (implies --diagnostics)",
        )
        s.add_argument("--profile", choices=PROFILES, default="fast")
        s.add_argument(
            "--backbone",
            type=str.lower,
            choices=MODELS,
            help="Qwen2.5-VL-Instruct, default 3b (main 7b)",
        )
        s.add_argument(
            "--model-path", help="Use local HF weights of the specified size"
        )
        s.add_argument("--seed", type=int, default=42)
        s.add_argument(
            "--method",
            choices=["matc", "text", "recal"],
            default="matc",
            help="recal tests only raw Gain after Text",
        )
        for flag in (
            "steps",
            "max-new-tokens",
            "image-tokens",
            "eval-limit",
            "gen-batch",
            "micro-batch",
            "history",
        ):
            s.add_argument("--" + flag, type=integer)
        if name == "plan":
            s.add_argument(
                "--local", action="store_true", help="Use actual post-split sizes"
            )
            s.add_argument(
                "--tokens-per-sec",
                type=integer,
                help="End-to-end generated tokens / wall seconds",
            )
            s.add_argument("--mean-tokens", type=integer)
            s.add_argument(
                "--from-run",
                type=Path,
                help="Estimate from another run directory on this GPU",
            )
        if name == "train":
            s.add_argument("--output-dir", type=Path)
            s.add_argument("--resume", action="store_true")
    a = p.parse_args(argv)
    if a.command in ("data", "report"):
        return a
    if a.sample and a.profile != "smoke":
        p.error("--sample requires --profile smoke")
    a.backbone = a.backbone or ("7b" if a.profile == "main" else "3b")
    a.model = a.model_path or MODELS[a.backbone]
    fields = [
        "batch",
        "group",
        "steps",
        "cal",
        "gate",
        "draws",
        "eval_limit",
        "history",
        "max_new_tokens",
        "image_tokens",
    ]
    for k, v in zip(fields, PROFILES[a.profile]):
        if getattr(a, k, None) is None:
            setattr(a, k, v)
    a.diagnostics = a.diagnostics or a.diag_images is not None
    a.diag_images = a.diag_images or {"smoke": 4, "fast": 32, "main": 128}[a.profile]
    a.h = 1 if a.profile == "smoke" else 4
    a.gen_batch = a.gen_batch or (8 if a.backbone == "7b" else 16)
    a.micro_batch = a.micro_batch or (1 if a.backbone == "7b" else 2)
    if a.diag_images < 2:
        p.error("--diag-images must be at least 2 for the image permutation")
    if a.image_tokens < 4:
        p.error("Use at least 4 image tokens")
    if a.steps and a.steps <= a.h:
        p.error(f"Set --steps >= {a.h + 1} for a complete trial")
    if a.command == "train":
        suffix = "-sample" if a.sample else ""
        if a.diagnostics:
            suffix += "-diag"
        a.output_dir = (
            a.output_dir
            or ROOT
            / "runs"
            / f"{a.benchmark}-{a.backbone}-{a.method}-{a.profile}-s{a.seed}{suffix}"
        )
    return a


def schedule(a, n):
    return a.steps or max(64, math.ceil(n / a.batch))


def plan(a):
    tasks = SEQUENCES[a.benchmark]
    source = catalog(a.benchmark)
    tr, te = read_data(a) if a.local else ({}, {})
    size = steps = gate = evaluations = 0
    candidates = {"matc": 2, "text": 0, "recal": 1}[a.method]
    for t in tasks:
        files = source[t]["files"]
        size += sum(
            f["bytes"]
            for f in files
            if not a.sample or a.benchmark == "mrcl" or "00000-of-" in f["path"]
        )
        n = source[t]["counts"]["train"]
        ntest = source[t]["counts"]["test"]
        if a.sample:
            n, ntest = min(n, 256), min(ntest, 64)
        fit = len(tr[t]["fit"]) if tr else max(1, n - 2 * a.cal - a.gate)
        hold = len(tr[t]["gate"]) if tr else a.gate
        ns = schedule(a, fit)
        steps += ns
        gate += hold * (candidates + 1) * a.draws if candidates else 0
        evaluations += len(te[t]) if te else min(ntest, a.eval_limit or ntest)
        print(f"{t:14} train {n:6,} test {ntest:6,} steps {ns:5,}")
    k = len(tasks)
    work = {
        "train": steps * a.batch * a.group,
        "calibration": k * (1 + int(candidates > 0)) * a.cal * a.group,
        "extra_trials": k * candidates * a.h * a.batch * a.group,
        "gate": gate,
        "history": k * a.history,
        "evaluation": (k + 1) * evaluations,
    }
    if a.diagnostics:
        work["text_probe"] = 4 * k * min(a.diag_images, a.cal) * a.group
        work["audit"] = (
            k * a.diag_images * a.draws * (candidates + 1) if candidates else 0
        )
        print(
            "Extra generations are upper budgets. Drift also requires image-only forwards."
        )
    count = sum(work.values())
    avg = min(
        a.max_new_tokens,
        a.mean_tokens or {"smoke": 48, "fast": 128, "main": 192}[a.profile],
    )
    rates = (
        [a.tokens_per_sec]
        if a.tokens_per_sec
        else ([200, 50] if a.backbone == "7b" else [600, 150])
    )
    if a.from_run:
        cfg = json.loads((a.from_run / "config.json").read_text())
        mismatches = [
            k
            for k in (
                "model",
                "method",
                "batch",
                "group",
                "gen_batch",
                "micro_batch",
                "max_new_tokens",
                "image_tokens",
            )
            if cfg[k] != getattr(a, k)
        ]
        if mismatches:
            raise SystemExit(
                f"Use a matching reference configuration. Different fields: {mismatches}"
            )
        stats = json.loads((a.from_run / "results.json").read_text())
        if not stats["reports"]:
            raise SystemExit("Wait for the first task to finish.")
        stats = stats["stats"]
        avg = stats["tokens"] / stats["completions"]
        rates = [stats["tokens"] / stats["seconds"]]
        print("Using observed throughput and length from", a.from_run)

    print(f"\n{a.model} | {a.method} {a.profile} | {size / 1e9:.2f} GB source | 1 seed")
    print(
        f"Batch {a.batch} x G={a.group} | gen {a.gen_batch} | backward {a.micro_batch} | cap {a.max_new_tokens} | image tokens {a.image_tokens}"
    )
    print("Projected completions incl. all candidates:", work)
    print(
        f"{count:,} completions x {avg:.1f} mean tokens. Times exclude setup and downloads."
    )
    for speed in rates:
        print(
            f"  {speed:.1f} effective tok/s -> {count * avg / speed / 3600:.2f} hours"
        )
    if not tr:
        print("Estimated before deduplication. Pass --local after data preparation.")
    print(
        "End-to-end rate must include forward/backward, calibration, history, evaluation and idle time."
    )


def check(a):
    import hashlib

    from PIL import Image

    tr, te = read_data(a)
    seen = set()
    for t, parts in tr.items():
        subsets = {k: parts[k] for k in ("text", "vision", "gate", "fit")}
        subsets["test"] = te[t]
        for rows in subsets.values():
            for r in rows:
                if r["id"] in seen:
                    continue
                path = Path(r["image"])
                if hashlib.sha256(path.read_bytes()).hexdigest() != r["id"]:
                    raise ValueError(str(path))
                with Image.open(path) as im:
                    im.load()
                seen.add(r["id"])
        print(
            t,
            {k: len(v) for k, v in subsets.items()},
            "removed train rows",
            parts["dropped"],
        )
    print(f"{len(seen):,} distinct images verified in active splits")


def main():
    a = arguments()
    if a.command == "report":
        from scripts.v7.report import show

        return show(a.directory)
    if a.command == "data":
        return prepare(a)
    if a.command == "check":
        return check(a)
    if a.command == "plan":
        return plan(a)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if a.download:
        prepare(a)
    from scripts.v7.train import train

    train(a, schedule)


if __name__ == "__main__":
    main()
