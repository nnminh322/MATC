#!/usr/bin/env python3
"""MATC V7 launcher for a CUDA GPU or torchrun. Planning and data prep do not import Torch."""

import argparse
import json
import math
import os
from pathlib import Path

from scripts.v7.data import ROOT, SEQUENCES, catalog, prepare, read_data
from scripts.v7.fit_plan import KERNELS

# prompt batch, group size, train steps per task (None = one pass, min 64),
# cal per modality, gate images, draws/image, test limit, history size, generation cap, image tokens
PROFILES = {
    "full": (32, 8, None, 128, 512, 4, 0, 256, 2048, 512),
    "smoke": (2, 2, 3, 4, 4, 1, 4, 1, 64, 128),
    "fast": (8, 4, 64, 32, 128, 2, 128, 16, 256, 256),
    "main": (16, 8, None, 128, 512, 4, 0, 256, 1024, 512),
}
MODELS = {size: f"Qwen/Qwen2.5-VL-{size.upper()}-Instruct" for size in ("3b", "7b")}

MODELS.update({f"q3-{s}b": f"Qwen/Qwen3-VL-{s}B-Instruct" for s in (4, 8)})


def integer(v):
    n = int(v)
    if n <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return n


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    from scripts.v7.experiments import add_commands

    add_commands(sub, integer)
    report = sub.add_parser(
        "report", help="Summarize a run with --diagnostics (CPU only)"
    )
    report.add_argument("directory", type=Path)
    for name, help_text in [
        ("data", "Download, verify and index the pinned dataset"),
        ("check", "Inspect local splits and verify images"),
        ("plan", "Estimate work without a GPU or a download"),
        ("train", "Train and evaluate on CUDA"),
        ("speed", "Time real MRCL updates in memory, without creating a run"),
    ]:
        s = sub.add_parser(name, help=help_text)
        s.add_argument(
            "--benchmark", choices=list(SEQUENCES), default="icml7", type=str.lower
        )
        s.add_argument("--data-dir", default=ROOT / "data", type=Path)
        s.add_argument(
            "--sample", action="store_true", help="Small first-shard subset, smoke only"
        )
        if name in ("data", "train", "speed"):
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
            help="3b/7b = Qwen2.5-VL, q3-4b/q3-8b = Qwen3-VL",
        )
        s.add_argument(
            "--model-path", help="Use local HF weights of the specified size"
        )
        s.add_argument("--seed", type=int, default=42)
        s.add_argument(
            "--method",
            choices=["matc", "v8a", "text", "recal", "raw2", "answer", "dense"],
            default="matc",
            help="recal tests only raw Gain after Text",
        )
        s.add_argument("--lr", type=float)
        s.add_argument("--epochs", type=float)
        s.add_argument("--reward", choices=["v7", "mrcl"])
        for flag in (
            "batch",
            "group",
            "h",
            "cal",
            "gate",
            "draws",
            "steps",
            "max-new-tokens",
            "image-tokens",
            "eval-limit",
            "gen-batch",
            "micro-batch",
            "history",
        ):
            s.add_argument("--" + flag, type=integer)
        s.add_argument("--engine", choices=["hf", "vllm"], default="hf")
        s.add_argument(
            "--fast-rollout",
            action="store_true",
            help="Queue up to 256 prompts for vLLM and default to 128 concurrent sequences",
        )
        s.add_argument(
            "--batch-sampling",
            action="store_true",
            help="Batch RNG draws in unpaired fit rollouts only. Requires --fast-rollout",
        )
        s.add_argument(
            "--fit-kernel",
            choices=list(KERNELS),
            default="standard",
            help="Full-sequence fit optimizations, without shared prefix",
        )
        s.add_argument(
            "--fast-fit",
            action="store_true",
            help="Share prompt prefill and slice text weight gradients for sparse Qwen3-VL fit steps",
        )
        s.add_argument(
            "--short-steps",
            type=integer,
            help="Total scheduled steps for --short-mrcl (multiple of 14, default 224)",
        )
        s.add_argument(
            "--short-mrcl",
            action="store_true",
            help="By default 32/48 steps, seen-task evaluation. Only the mrcl_15h.sh launcher sets a wall limit.",
        )
        s.add_argument(
            "--rtx96",
            action="store_true",
            help="MRCL 4B reduced budget: 300/400 steps, 96 concurrent sequences, 18 GiB KV per GPU",
        )
        s.add_argument(
            "--micro-tokens",
            type=integer,
            help="Bound padded prompt + answer positions per backward microbatch (never truncate)",
        )
        s.add_argument(
            "--eval-repetition-penalty",
            type=float,
            help="Greedy full-test decoding only. MRCL uses 1.05. Older local runs used 1.0",
        )
        s.add_argument("--kv-gib", type=integer, help="vLLM KV cache per GPU")
        s.add_argument(
            "--eager", action="store_true", help="Disable vLLM graph capture"
        )
        s.add_argument(
            "--bucket",
            action="store_true",
            help="Group similar answer lengths for backward and bound FP32 logit memory",
        )
        if name == "speed":
            s.add_argument(
                "--kernel-report",
                type=Path,
                help="Benchmark each fit kernel against full backward on identical rollouts, then exit",
            )
            s.add_argument(
                "--output-dir", type=Path, help="New V8-A speed report directory"
            )
            s.add_argument("--budget-file", type=Path, help=argparse.SUPPRESS)
            s.add_argument("--timed-steps", type=integer, default=2)
            s.add_argument(
                "--speed-tasks",
                nargs="+",
                choices=SEQUENCES["mrcl"],
                default=None,
            )
            s.set_defaults(profile="full", benchmark="mrcl")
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
    if a.command in ("data", "report", "audit", "branch", "table"):
        return a
    if a.sample and a.profile != "smoke":
        p.error("--sample requires --profile smoke")
    full = a.profile == "full"
    if full and a.benchmark != "mrcl":
        p.error("full is the MRCL protocol. Use --benchmark mrcl")
    if a.command == "speed" and a.speed_tasks is None:
        a.speed_tasks = (
            ["Navigation"] if a.method == "v8a" else ["MedBookVQA", "We-Math2"]
        )
    if a.method == "v8a":
        if a.command == "speed" and len(a.speed_tasks) != 1:
            p.error("Choose one --speed-tasks task per V8-A benchmark")
        if (
            a.fast_rollout
            or a.fast_fit
            or a.fit_kernel != "standard"
            or a.short_steps
            or a.short_mrcl
            or getattr(a, "kernel_report", None)
            or getattr(a, "budget_file", None)
        ):
            p.error(
                "V8-A has its own GSPO schedule and benchmark. Disable V7 speed options."
            )
        a.rtx96 = a.short_mrcl = True  # distributed probes, seen-task eval
        a.kv_gib = a.kv_gib or 14
        a.gen_batch = a.gen_batch or 96
        a.micro_batch = a.micro_batch or 4
        a.micro_tokens = a.micro_tokens or 4096
        if a.command == "speed" and not a.output_dir:
            p.error("V8-A speed requires --output-dir for scratch and telemetry")
    if a.short_steps is not None and (
        not a.short_mrcl or a.short_steps % 14 or a.short_steps < 224
    ):
        p.error("--short-steps requires --short-mrcl and a multiple of 14 >= 224")
    if a.short_mrcl:
        a.rtx96 = True
        if a.diagnostics or a.diag_images or a.method == "dense":
            p.error("Short MRCL requires a sparse method without extra probes")
    if a.batch_sampling and not a.fast_rollout:
        p.error("--batch-sampling requires --fast-rollout")
    if a.fast_rollout and not a.rtx96:
        p.error("--fast-rollout requires --rtx96 or --short-mrcl")
    if a.fit_kernel != "standard" and (
        a.fast_fit or a.method == "dense" or not a.rtx96
    ):
        p.error("--fit-kernel requires a sparse RTX preset without --fast-fit")
    if getattr(a, "kernel_report", None) and (
        a.fast_fit
        or a.fit_kernel != "standard"
        or a.budget_file
        or not a.short_mrcl
        or set(a.speed_tasks) != set(SEQUENCES["mrcl"])
        or a.h not in (None, 4)
    ):
        p.error(
            "--kernel-report requires --short-mrcl on all five tasks with H=4 and no other kernel or budget selector"
        )
    if a.fast_fit and (not a.rtx96 or a.method == "dense"):
        p.error("--fast-fit requires sparse --rtx96 or --short-mrcl")
    if a.rtx96 and (not full or a.engine != "vllm" or a.steps or a.epochs is not None):
        p.error("--rtx96 requires MRCL full, vLLM and its own task schedule")
    if a.eval_repetition_penalty is not None and (
        not full
        or not math.isfinite(a.eval_repetition_penalty)
        or a.eval_repetition_penalty <= 0
    ):
        p.error("Use a positive finite --eval-repetition-penalty with full")
    if a.eval_repetition_penalty is None:
        a.eval_repetition_penalty = 1.05 if full else 1.0
    if a.rtx96:
        a.kv_gib = a.kv_gib or 18
        a.gen_batch = a.gen_batch or (128 if a.fast_rollout else 96)
        a.micro_batch = a.micro_batch or 8
        a.micro_tokens = a.micro_tokens or 8192
    if a.micro_tokens:
        a.bucket = True
    if full and a.eval_limit:
        p.error("full always evaluates the whole test set")
    if a.reward == "mrcl" and not full:
        p.error("MRCL reward requires --profile full")
    if a.method == "dense" and (not full or a.diagnostics or a.diag_images):
        p.error("dense is a full-profile baseline without ticket probes")
    if a.steps and a.epochs is not None:
        p.error("Select --steps or --epochs")
    if a.epochs is not None and (not math.isfinite(a.epochs) or a.epochs <= 0):
        p.error("epochs must be positive")
    a.lr = a.lr if a.lr is not None else (5e-6 if full else 1e-6)
    if not math.isfinite(a.lr) or a.lr <= 0:
        p.error("lr must be positive")
    a.reward = a.reward or ("mrcl" if full else "v7")
    a.backbone = a.backbone or ("q3-4b" if full else None)
    a.backbone = a.backbone or ("7b" if a.profile == "main" else "3b")
    a.model = a.model_path or MODELS[a.backbone]
    if a.command == "speed" and (
        not full or a.method not in ("matc", "v8a") or a.diagnostics
    ):
        p.error("speed times full MRCL with representative MATC tickets")
    if a.engine == "vllm":
        if not full or a.backbone != "q3-4b":
            p.error("The vLLM bridge targets MRCL full with q3-4b")
        a.kv_gib = a.kv_gib or 12
        a.gen_batch = a.gen_batch or 64
        a.micro_batch = a.micro_batch or 4
        a.bucket = True
    elif a.eager or a.kv_gib:
        p.error("--eager and --kv-gib require --engine vllm")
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
    if a.method == "v8a" and (
        a.reward != "mrcl"
        or (a.batch, a.group, a.max_new_tokens, a.image_tokens) != (32, 8, 2048, 512)
        or a.lr != 5e-6
        or a.h not in (None, 4)
    ):
        p.error("V8-A uses MRCL, B=32, G=8, H=4, 2048/512 tokens, LR=5e-6")
    if a.group < 2 or a.cal % (2 * a.batch):
        p.error("G >= 2 and --cal must be divisible by 2 x --batch")
    if a.epochs:
        a.steps = None
    a.diagnostics = a.diagnostics or a.diag_images is not None
    a.diag_images = (
        a.diag_images or {"smoke": 4, "fast": 32, "main": 128, "full": 128}[a.profile]
    )
    a.h = a.h or (1 if a.profile == "smoke" else 4)
    a.gen_batch = (
        a.gen_batch
        or (4 if full or a.backbone.startswith("q3") else None)
        or (8 if a.backbone == "7b" else 16)
    )
    a.micro_batch = (
        a.micro_batch
        or (1 if full or a.backbone.startswith("q3") else None)
        or (1 if a.backbone == "7b" else 2)
    )
    if a.diag_images < 2:
        p.error("--diag-images must be at least 2 for the image permutation")
    if full and a.image_tokens < 128:
        p.error("full requires >=128 image tokens")
    if a.image_tokens < 4:
        p.error("Use at least 4 image tokens")
    if a.steps and a.steps < a.h + math.ceil(0.15 * a.steps):
        p.error("Allow enough steps for the text stage and the whole trial")
    if a.command == "train":
        suffix = "-sample" if a.sample else "-rtx96" if a.rtx96 else ""
        if a.short_mrcl:
            suffix = "-short-mrcl"
            if a.short_steps:
                suffix += f"-{a.short_steps}"
        if a.method == "v8a":
            suffix = "-gspo"
        if a.fit_kernel != "standard":
            suffix += "-" + a.fit_kernel
        if a.fast_fit:
            suffix += "-fast-fit"
        if a.fast_rollout:
            suffix += "-fast-rollout"
        if a.batch_sampling:
            suffix += "-batched"
        if a.diagnostics:
            suffix += "-diag"
        a.output_dir = (
            a.output_dir
            or ROOT
            / "runs"
            / f"{a.benchmark}-{a.backbone}-{a.method}-{a.profile}-s{a.seed}{suffix}"
        )
    return a


def schedule(a, n, task=None):
    if getattr(a, "epochs", None):
        return math.ceil(a.epochs * n / a.batch)
    if a.profile == "full" and not a.steps:
        if getattr(a, "method", None) == "v8a":
            return 300 if task == "MedBookVQA" else 600
        if getattr(a, "short_mrcl", False):
            unit = (getattr(a, "short_steps", None) or 224) // 14
            return unit * (2 if task == "MedBookVQA" else 3)
        if task == "MedBookVQA":
            return 300
        return 400 if getattr(a, "rtx96", False) else 600
    return a.steps or max(64, math.ceil(n / a.batch))


def plan(a):
    tasks = SEQUENCES[a.benchmark]
    source = catalog(a.benchmark)
    tr, te = read_data(a) if a.local else ({}, {})
    size = steps = gate = evaluations = 0
    candidates = {
        "matc": 2,
        "v8a": 2,
        "text": 0,
        "recal": 1,
        "raw2": 2,
        "answer": 2,
        "dense": 0,
    }[a.method]
    for task_index, t in enumerate(tasks):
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
        ns = schedule(a, fit, t)
        steps += ns
        gate += hold * (candidates + 1) * a.draws if candidates else 0
        size_test = len(te[t]) if te else min(ntest, a.eval_limit or ntest)
        evaluations += size_test * (
            len(tasks) - task_index if a.short_mrcl else len(tasks) + 1
        )
        print(f"{t:14} train {n:6,} test {ntest:6,} steps {ns:5,}")
    k = len(tasks)
    work = {
        "train": steps * a.batch * a.group,
        "calibration": k
        * (1 + int(candidates > 0 and a.method != "v8a"))
        * a.cal
        * a.group,
        "extra_trials": 0
        if a.method == "v8a"
        else k * candidates * a.h * a.batch * a.group,
        "gate": gate,
        "history": (k - int(a.short_mrcl)) * a.history,
        "evaluation": evaluations,
    }
    if a.method == "dense":
        work["calibration"] = work["history"] = 0
    if a.method == "raw2":
        work["calibration"] += k * a.cal * a.group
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
        a.mean_tokens
        or (742 if a.short_mrcl else None)
        or {"smoke": 48, "fast": 128, "main": 192, "full": 512}[a.profile],
    )
    rates = (
        [a.tokens_per_sec]
        if a.tokens_per_sec
        else ([200, 50] if a.backbone != "3b" else [600, 150])
    )
    if a.from_run:
        cfg = json.loads((a.from_run / "config.json").read_text())
        cfg.setdefault("engine", "hf")
        cfg.setdefault("bucket", False)
        cfg.setdefault("eager", False)
        cfg.setdefault("kv_gib", None)
        cfg.setdefault("eval_repetition_penalty", 1.0)
        cfg.setdefault("micro_tokens", None)
        cfg.setdefault("rtx96", False)
        cfg.setdefault("short_mrcl", False)
        cfg.setdefault("fit_kernel", "standard")
        cfg.setdefault("fast_fit", False)
        cfg.setdefault("fast_rollout", False)
        cfg.setdefault("batch_sampling", False)
        cfg.setdefault("short_steps", None)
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
                "engine",
                "bucket",
                "eager",
                "kv_gib",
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
    print(
        f"engine={a.engine} bucket={a.bucket} lr={a.lr:g} reward={a.reward} H={a.h} full test={not a.eval_limit}"
    )
    if a.method == "v8a":
        print(
            f"V8-A: {steps} retained steps. Full Text GSPO, Vision-only gate. KV {a.kv_gib} GiB/GPU, backward cap {a.micro_tokens} padded positions."
        )
    elif a.rtx96:
        print(
            f"Reduced budget: {steps} steps. Fast fit={a.fast_fit}. Kernel={a.fit_kernel}. KV {a.kv_gib} GiB/GPU, backward cap {a.micro_tokens} padded positions, test penalty {a.eval_repetition_penalty}"
        )
    print("Projected completions incl. all candidates:", work)
    print(
        f"{count:,} completions x {avg:.1f} mean tokens. Times exclude setup and downloads."
    )
    if a.profile == "full" and not a.tokens_per_sec and not a.from_run:
        print(
            "Required end-to-end throughput across all GPUs, NOT a hardware prediction:"
        )
        for hours in [12, 15] if a.short_mrcl else [24, 48, 72]:
            print(
                f"  {hours} hour budget -> {math.ceil(count * avg / (hours * 3600)):,} effective tok/s"
            )
        print("Use run.py speed to measure fit steps on the actual server.")
        rates = []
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
    if a.command in ("audit", "branch", "table"):
        from scripts.v7.experiments import execute

        return execute(a)
    if a.command == "report":
        from scripts.v7.report import show

        return show(a.directory)
    if a.command == "data":
        return prepare(a)
    if a.command == "check":
        return check(a)
    if a.command == "plan":
        return plan(a)
    if a.engine == "vllm":
        # CUDA IPC needs standard allocations. Do this before any CUDA contexts exist.
        for key in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
            if "expandable_segments:True" in os.environ.get(key, "").replace(" ", ""):
                raise SystemExit(f"Unset {key} for vLLM CUDA IPC")
    else:
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from scripts.v7 import parallel
    from scripts.v7.train import train

    parallel.init(a)
    if a.method == "v8a":
        if parallel.world() != 2:
            raise SystemExit("Use scripts/mrcl_v8a.sh with two visible GPUs")
        if a.command == "speed":
            if any(
                (a.output_dir / name).exists()
                for name in ("config.json", "last.pt", "events.jsonl", "report.json")
            ):
                raise SystemExit("Use a fresh V8-A benchmark directory")
            a.output_dir.mkdir(parents=True, exist_ok=True)
    if a.download and not parallel.rank():
        prepare(a)
    parallel.barrier()
    train(a, schedule)
    if parallel.world() > 1:
        parallel.dist.destroy_process_group()


if __name__ == "__main__":
    main()
