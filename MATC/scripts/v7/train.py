"""Single-device MATC training, paired evaluation and atomic checkpoint recovery."""

import copy
import json
import math
import os
import time
from statistics import mean

import torch

from . import diagnostics as diag
from . import fast_fit
from . import parallel as dp
from .data import catalog, read_data, write_json
from .dense import DenseAdam
from .policy import Policy
from .tickets import (
    SparseAdam,
    activate,
    calibrate,
    capacity,
    decide,
    groups,
    new_history,
    parameters,
    propose,
    restore_patch,
    update_history,
)


def save(path, obj):
    if dp.rank():
        return
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def metrics(matrix):
    n = len(matrix) - 1
    if n < 1 or any(len(row) != n for row in matrix):
        raise ValueError("Expected initial + one row per task")
    diag = [matrix[j + 1][j] for j in range(n)]
    last = matrix[-1]
    trajectories = [[matrix[i][j] for i in range(j + 1, n + 1)] for j in range(n)]
    return {
        "AvgAcc": 100 * mean(last),
        "FM": 100 * mean(last[j] - max(trajectories[j]) for j in range(n)),
        "Learn": (
            100 * mean(diag[j] - matrix[j][j] for j in range(n))
            if all(matrix[j][j] is not None for j in range(n))
            else None
        ),
        "Forget": 100 * mean(diag[j] - last[j] for j in range(n - 1))
        if n > 1
        else None,
        "MFT": 100 * mean(diag),
        "MFN": 100 * mean(last),
        "MTA": 100 * mean(map(mean, trajectories)),
    }


class Run:
    def __init__(self, a, policy, schedule):
        self.a = a
        self.policy = policy
        self.schedule = schedule
        self.branches = groups(policy.model)
        self.gs = self.branches[0] + self.branches[1]
        self.budget = int(0.005 * capacity(self.gs))
        self.out = a.output_dir
        self.start = time.monotonic()
        self.elapsed = 0.0
        self.history = new_history()
        self.matrix = []
        self.reports = []
        self.stop_at = (
            int(os.getenv("MATC_SHORT_STOP_AT", "0"))
            if getattr(a, "short_mrcl", False)
            else 0
        )

    def check_time(self):
        if self.stop_at and dp.shared(time.time() >= self.stop_at):
            self.log("wall_limit", completed=len(self.reports))
            raise SystemExit(
                "Time budget reached. No final score until all tasks are complete."
            )

    def time_info(self):
        p = self.policy
        elapsed = self.elapsed + time.monotonic() - self.start
        info = {
            "seconds": round(elapsed, 3),
            "tokens": p.tokens,
            "completions": p.completions,
            "effective_tok_s": round(p.tokens / max(0.001, elapsed), 2),
            "truncated": p.truncated,
        }
        if p.device.type == "cuda":
            info.update(
                peak_allocated_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3),
                peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 3),
            )
        return info

    def log(self, event, **kw):
        if dp.rank():
            return
        line = json.dumps(dict(event=event, **kw, **self.time_info()), allow_nan=False)
        print(line, flush=True)
        with (self.out / "events.jsonl").open("a") as f:
            f.write(line + "\n")

    def restore_counts(self, stats):
        self.elapsed = stats["seconds"]
        self.start = time.monotonic()
        for key in ["tokens", "completions", "truncated"]:
            setattr(self.policy, key, stats[key])

    def seen_tests(self, te):
        # CPO Table 2 uses just the diagonal and all cells below it.
        after = len(self.matrix)
        vals = [None] * len(te)
        path = self.out / "eval-progress.json"
        state = None
        if not dp.rank() and path.exists():
            state = json.loads(path.read_text())
        state = dp.shared(state)
        if state and state["after"] == after:
            vals = state["values"]
            self.restore_counts(state["stats"])
        else:
            state = None
        for j, (name, rows) in enumerate(te.items()):
            if j >= after or vals[j] is not None:
                continue
            torch.manual_seed(self.a.seed + 900000 + j)
            previous = state if state and state["task"] == name else {}
            offset = previous.get("done", 0)
            score = previous.get("points", 0.0)
            p = self.policy
            width = 256 * dp.world()
            for start in range(offset, len(rows), width):
                self.check_time()
                chunk = rows[start : start + width]
                local = chunk[dp.rank() :: dp.world()]
                before = (p.tokens, p.completions, p.truncated)
                points = torch.zeros((), device=p.device, dtype=torch.float64)
                if local:
                    _, part = p.sample(local, 0.0)
                    points = part[:, 0].double().sum()
                if dp.world() > 1:
                    dp.sum_counts(p, before)
                score += dp.sum_tensor(points).item()
                done = start + len(chunk)
                if done == len(rows):
                    vals[j] = score / done
                if not dp.rank():
                    write_json(
                        path,
                        {
                            "after": after,
                            "values": vals,
                            "task": name,
                            "done": done,
                            "points": score,
                            "stats": self.time_info(),
                        },
                    )
                if done == len(rows):
                    self.log("test", after=after, task=name, n=done, accuracy=vals[j])
                else:
                    self.log(
                        "eval_progress",
                        after=after,
                        task=name,
                        done=done,
                        total=len(rows),
                    )
        self.matrix.append(vals)

    def evaluate(self, te):
        if getattr(self.a, "short_mrcl", False):
            return self.seen_tests(te)
        # Test observations only flow into the report, never into calibration or training seed.
        vals = []
        for j, (name, rows) in enumerate(te.items()):
            torch.manual_seed(self.a.seed + 900000 + j)
            nrows = len(rows)
            before = self.policy.tokens, self.policy.completions, self.policy.truncated
            rows = rows[dp.rank() :: dp.world()]
            scores = []
            chunk = (
                256
                if getattr(self.a, "engine", "hf") == "vllm"
                else 64 * self.a.gen_batch
            )
            for pos in range(0, len(rows), chunk):
                _, part = self.policy.sample(
                    rows[pos : pos + chunk], 0.0 if self.a.profile == "full" else 0.5
                )
                scores.append(part)
                if len(rows) > chunk:
                    self.log(
                        "eval_progress",
                        task=name,
                        done=min(pos + chunk, len(rows)),
                        total=len(rows),
                    )
            if dp.world() > 1:
                dp.sum_counts(self.policy, before)
            sums = (
                torch.cat(scores).sum(0)
                if scores
                else torch.zeros(3, device=self.policy.device)
            )
            acc, fmt, rate = (dp.sum_tensor(sums) / nrows).tolist()
            vals.append(acc)
            self.log(
                "test",
                after=len(self.matrix),
                task=name,
                n=nrows,
                accuracy=acc,
                format=fmt,
                extracted=rate,
            )
        self.matrix.append(vals)

    def learn(self, opt, fit, start, end, seed, info=None, *, paired=False):
        if opt.opt is None:
            return
        a = self.a
        interval = 4 if getattr(a, "short_mrcl", False) else 32
        for i in range(start, end):
            self.check_time()
            torch.manual_seed(seed + i + dp.rank() * 10000000)
            prompts = [fit[(i * a.batch + j) % len(fit)] for j in range(a.batch)]
            meter = getattr(self.policy, "monitor", None)
            if meter:
                meter.stats()
                meter.phase = "rollout"
            started = time.monotonic()
            batch, stat = dp.learn_batch(
                self.policy,
                prompts,
                batched=getattr(a, "batch_sampling", False) and not paired,
            )
            if getattr(a, "fast_rollout", False):
                stat["rollout_profile"] = self.policy.rollout_profile
            if meter:
                meter.phase = "update"
            generated = time.monotonic()
            fast_fit.backward(self.policy, batch, opt)
            norm = opt.step()
            if meter:
                meter.phase = "other"
                stat.update(
                    meter.stats(),
                    fit_step_s=round(time.monotonic() - started, 2),
                    rollout_reward_s=round(generated - started, 2),
                )
            if i == start or (i + 1) % 10 == 0 or i + 1 == end:
                self.log(
                    "fit",
                    task=fit[0]["task"],
                    step=i + 1,
                    stop=end,
                    grad_norm=norm,
                    **stat,
                )
            if info is not None and ((i + 1) % interval == 0 or i + 1 == end):
                self.save_progress(opt, info, i + 1)

    def save_progress(self, opt, info, step):
        save(
            self.out / "progress.pt",
            {
                "task": info["task"],
                "info": info,
                "step": step,
                "master": opt.master(),
                "adam": opt.opt.state_dict() if opt.opt else None,
                "stats": self.time_info(),
            },
        )

    def select(self, parts, n, seed):
        p = self.policy
        a = self.a
        text, vision = self.branches
        fit = parts["fit"]
        name = fit[0]["task"]
        stats = {k: len(parts[k]) for k in ("fit", "gate", "text", "vision")}
        info = {
            "task": name,
            "sizes": stats,
            "removed": parts["dropped"],
            "clusters": parts["unique"],
            "steps": n,
        }
        self.log("begin", **info)
        torch.manual_seed(seed + 100000)
        candidates, info["text_cal"] = calibrate(
            p, text, parts["text"], self.history, self.budget, False
        )
        lm = dp.shared(candidates.get("gain", ({}, 0.0))[0])
        warm = math.ceil(0.15 * n) if lm else 0
        info["warm"] = warm
        self.log("text_ticket", **info["text_cal"])
        opt = SparseAdam(p.model, self.gs, lm, lr=a.lr)
        if a.diagnostics:
            diagnostics = info["diagnostics"] = {"trials": {}}
            panel = parts["vision"][: a.diag_images]
            with diag.observe(p, diagnostics):
                diagnostics["before_text"] = diag.text_probe(p, panel, seed + 500000)
        self.learn(opt, fit, 0, warm, seed)
        prior = opt.master()
        del opt
        if a.diagnostics:
            with diag.observe(p, diagnostics):
                diagnostics["after_text"] = diag.text_probe(p, panel, seed + 500000)
            self.log(
                "text_probe",
                task=name,
                warm=warm,
                before=diagnostics["before_text"],
                after=diagnostics["after_text"],
            )
        proposals = {}
        if a.method != "text" and parts["gate"]:
            proposals, info["vision_cal"] = propose(
                p, vision, parts["vision"], self.history, self.budget, seed + 200000
            )
            proposals = dp.shared(proposals)
            self.log("vision_tickets", **info["vision_cal"])
        else:
            info["skip"] = "text_only" if a.method == "text" else "insufficient_gate"
        winner = "text"
        if not proposals:
            opt = SparseAdam(p.model, self.gs, lm, prior, lr=a.lr)
            step = warm
        else:
            masks = {"text": lm, **{k: lm | v for k, (v, _) in proposals.items()}}
            union = {}
            for mask in masks.values():
                for key, idx in mask.items():
                    union[key] = sorted(set(union.get(key, [])) | set(idx))
            star = SparseAdam(p.model, self.gs, union, prior)
            trials = {}
            step = min(n, warm + a.h)
            # Lock all proposals and train each branch before looking at the held-out scores.
            for key, mask in masks.items():
                star.apply()
                candidate = SparseAdam(p.model, self.gs, mask, prior, lr=a.lr)
                self.learn(candidate, fit, warm, step, seed, paired=True)
                trials[key] = candidate
            answers = {}
            for key, candidate in trials.items():
                star.apply()
                candidate.apply()
                self.check_time()
                answers[key] = dp.gate_scores(p, parts["gate"], a.draws, seed + 300000)
            winner, info["gate"] = decide(
                answers["text"],
                {k: answers[k] for k in proposals},
                {k: r for k, (_, r) in proposals.items()},
            )
            winner, info["gate"] = dp.shared((winner, info["gate"]))
            if a.diagnostics:
                # The actual decision is locked. No diagnostic value enters decide() or Adam.
                audit = diag.audit_panel(parts, a, warm, step - warm)
                diagnostics["audit_images"] = len(audit)
                if not audit:
                    diagnostics["audit_skip"] = "no_unused_fit_images"
                audited = {}
                updates = {}
                with diag.observe(p, diagnostics):
                    for key, candidate in trials.items():
                        star.apply()
                        candidate.apply()
                        if key != "text":
                            updates[key] = diag.vision_change(
                                candidate, p.ref, parameters(vision)
                            )
                        if audit:
                            scores = diag.paired_scores(
                                p, audit, a.draws, seed + 600000, 0.5
                            )
                            audited[key] = scores[:, :, 0].mean(1).tolist()
                diagnostics["trials"] = diag.audit_gate(answers, info["gate"], audited)
                for key, item in diagnostics["trials"].items():
                    item["vision_update"] = updates[key]
                    item["cost"] = info["vision_cal"]["cost_diagnostics"][key]
                self.log(
                    "trial_audit", task=name, winner=winner, measurements=diagnostics
                )
            star.apply()
            opt = trials[winner]
            opt.apply()
            activate(p.model, {s.name for s, *_ in opt.entries})
        info["winner"] = winner
        info["mask"] = lm if winner == "text" else lm | proposals[winner][0]
        info["opened_parameters"] = sum(m.numel() for _, _, _, m in opt.entries)
        self.log(
            "selected",
            task=name,
            winner=winner,
            opened_parameters=info["opened_parameters"],
            gate=info.get("gate"),
        )
        return opt, info, step

    def task(self, i, task, parts, evaluation):
        p = self.policy
        n = self.schedule(self.a, len(parts["fit"]), task)
        if n < math.ceil(0.15 * n) + self.a.h:
            raise ValueError("Trial extends beyond task budget")
        dense = self.a.method == "dense"
        seed = self.a.seed + (i + 1) * 1000000
        activate(p.model, set())
        p.ref = copy.deepcopy(p.model.eval()).requires_grad_(False)
        progress = self.out / "progress.pt"
        saved = load(progress) if progress.exists() else None
        if saved and saved["task"] == task:
            self.restore_counts(saved["stats"])
            step, info = saved["step"], saved["info"]
            opt = (
                DenseAdam(p.model, self.a.lr, saved["master"])
                if dense
                else SparseAdam(
                    p.model, self.gs, info["mask"], saved["master"], lr=self.a.lr
                )
            )
            opt.apply()
            if opt.opt:
                opt.opt.load_state_dict(saved["adam"])
            del saved
            self.log("resume", task=task, step=step)
        elif dense:
            opt = DenseAdam(p.model, self.a.lr)
            step = 0
            info = {
                "task": task,
                "steps": n,
                "winner": "dense",
                "mask": {},
                "opened_parameters": sum(x.numel() for x in p.model.parameters()),
            }
            self.log("begin", task=task, steps=n)
        else:
            opt, info, step = self.select(parts, n, seed)
            self.save_progress(opt, info, step)
        self.learn(opt, parts["fit"], step, n, seed, info)
        save(
            self.out / f"ticket-{i + 1:02}.pt",
            {"mask": info.pop("mask"), "master": opt.master(), "dense": dense},
        )
        if self.a.diagnostics:
            measurements = info["diagnostics"]
            # Only the retained checkpoint is evaluated on old tasks. No replay in fit.
            with diag.observe(p, measurements):
                measurements["drift"] = {
                    name: diag.drift(
                        p, diag.unique_images(evaluation[name], self.a.diag_images)
                    )
                    for name in list(evaluation)[: i + 1]
                }
        p.ref = None
        del opt
        activate(p.model, set())
        torch.manual_seed(seed + 400000)
        info["history_images"] = (
            0
            if dense
            or (getattr(self.a, "short_mrcl", False) and i + 1 == len(evaluation))
            else update_history(p, self.branches, self.history, parts["fit"])
        )
        info["history_bytes"] = sum(
            x.nbytes for vals in self.history.values() for x in vals.values()
        )
        self.reports.append(info)
        p.encode_one.cache_clear()
        self.log("task_complete", task=task, history_bytes=info["history_bytes"])

    def persist(self, tasks):
        result = {
            "tasks": tasks,
            "accuracy": self.matrix,
            "reports": self.reports,
            "stats": self.time_info(),
        }
        if self.a.diagnostics:
            result["diagnostic_summary"] = diag.summarize(self.reports)
        if len(self.matrix) == len(tasks) + 1:
            result["percent"] = metrics(self.matrix)
        checkpoint = dict(**result, history=self.history)
        if getattr(self.a, "method", None) == "v8a":
            checkpoint["model"] = self.policy.model.state_dict()
        save(self.out / "last.pt", checkpoint)
        if not dp.rank():
            from .table import live

            write_json(self.out / "results.json", result)
            live(self.out, tasks, self.matrix, self.reports)
            (self.out / "progress.pt").unlink(missing_ok=True)
            if getattr(self.a, "short_mrcl", False):
                (self.out / "eval-progress.json").unlink(missing_ok=True)
        dp.barrier()
        self.log(
            "checkpoint",
            tasks_completed=len(self.reports),
            percent=result.get("percent"),
        )

    def execute(self, tr, te):
        tasks = list(tr)
        latest = self.out / "last.pt"
        if latest.exists():
            state = load(latest)
            self.reports = state["reports"]
            self.matrix = state["accuracy"]
            self.history = state.pop("history")
            self.restore_counts(state["stats"])
            if not dp.rank():
                write_json(self.out / "results.json", state)
            for i in range(len(self.reports)):
                patch = load(self.out / f"ticket-{i + 1:02}.pt")
                restore_patch(self.policy.model, self.gs, patch)
                del patch
            self.log("restored", tasks_completed=len(self.reports))
        else:
            torch.manual_seed(self.a.seed)
            if self.a.method != "dense":
                update_history(
                    self.policy,
                    self.branches,
                    self.history,
                    tr[tasks[0]]["fit"],
                    anchor=True,
                )
            self.evaluate(te)
            self.persist(tasks)
        for i, task in enumerate(tasks):
            if i < len(self.reports):
                continue
            self.check_time()
            self.task(i, task, tr[task], te)
            self.evaluate(te)
            if self.a.diagnostics:
                measurements = self.reports[-1]["diagnostics"]
                for j, (name, entry) in enumerate(measurements["drift"].items()):
                    entry["accuracy_delta"] = self.matrix[-1][j] - self.matrix[-2][j]
                self.log("diagnostics", task=task, measurements=measurements)
            self.persist(tasks)


def configure(a, device, revision):
    out = a.output_dir
    cfg = out / "config.json"
    data = {
        k: str(v) if hasattr(v, "__fspath__") else v
        for k, v in vars(a).items()
        if k not in ("download", "resume", "keep_raw", "workers")
    }
    data.update(
        revision=revision,
        device=device,
        torch=str(torch.__version__),
        datasets={k: m["rev"] for k, m in catalog(a.benchmark).items()},
    )
    if cfg.exists():
        if not a.resume:
            raise SystemExit(
                f"Run exists in {out}. Specify --resume or a new --output-dir."
            )
        old = json.loads(cfg.read_text())
        # Older checkpoints predate the optional probes.
        old.setdefault("world_size", 1)
        old.setdefault("engine", "hf")
        old.setdefault("rtx96", False)
        old.setdefault("short_mrcl", False)
        old.setdefault("fit_kernel", "standard")
        old.setdefault("fast_fit", False)
        old.setdefault("fast_rollout", False)
        old.setdefault("batch_sampling", False)
        old.setdefault("eval_repetition_penalty", 1.0)
        old.setdefault("bucket", False)
        old.setdefault("eager", False)
        old.setdefault("lr", 1e-6)
        old.setdefault("epochs", None)
        old.setdefault("reward", "v7")
        old.setdefault("diagnostics", False)
        if not a.diagnostics:
            old.setdefault("diag_images", a.diag_images)
        mutable = {"device", "data_dir", "output_dir"}
        if old["engine"] == "hf" and not old["bucket"]:
            mutable.update(("gen_batch", "micro_batch"))
        diff = [k for k in data if old.get(k) != data[k] and k not in mutable]
        if diff:
            raise SystemExit(f"Incompatible resume settings: {diff}")
    elif a.resume:
        raise SystemExit(f"No run to resume in {out}")
    write_json(cfg, data)


def train(a, schedule):
    from .utilization import monitor

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit(
            "V7 training requires a BF16 CUDA GPU. Use data, check or plan on CPU."
        )
    free, total = torch.cuda.mem_get_info()
    print(
        f"{torch.cuda.get_device_name()} | free {free / 2**30:.1f}/{total / 2**30:.1f} GiB",
        flush=True,
    )
    floor = 76 if a.backbone in ("7b", "q3-8b") else 42
    if a.method == "v8a" and total - free > 3 * 2**30:
        raise SystemExit(
            f"GPU {dp.rank()} already has {(total - free) / 2**30:.2f} GiB in use. Retry with two idle GPUs."
        )
    if free < floor * 2**30:
        raise SystemExit(
            f"Insufficient free VRAM for preset. Free at least {floor} GiB or use 3b."
        )

    # Older indexes need a few pinned MRCL JSON files. Only rank zero fetches them.
    if dp.rank():
        dp.barrier()
    tr, te = read_data(a)
    if not dp.rank():
        dp.barrier()
    if (
        a.command == "train"
        and (a.output_dir / "config.json").exists()
        and not a.resume
    ):
        raise SystemExit("Existing run. Use --resume or set a new --output-dir.")
    try:
        model, processor = load_backbone(a)
        dp.barrier()
        p = Policy(model, processor, a)
        if a.engine == "vllm":
            from .engine import VERSION, Rollouts

            a.vllm = VERSION
        if a.command == "train" and not dp.rank():
            configure(a, torch.cuda.get_device_name(), model.config._commit_hash)
        dp.barrier()
        try:
            if a.engine == "vllm":
                p.engine = Rollouts(p)
                from .speed import check_decoder

                check_decoder(p, tr[next(iter(tr))]["fit"][:3])
            with monitor(p):
                if a.method == "v8a":
                    from .v8a import V8Run

                    return V8Run(a, p, schedule).execute(tr, te)
                if a.command == "speed":
                    from .speed import benchmark

                    return benchmark(p, tr, schedule)
                Run(a, p, schedule).execute(tr, te)
        finally:
            if p.engine is not None:
                p.engine.close()
    except torch.cuda.OutOfMemoryError as e:
        raise SystemExit(
            "CUDA OOM. Try a smaller --micro-batch, --gen-batch and (vLLM) --kv-gib with a fresh output directory. Keep the protocol and token cap unchanged."
        ) from e


def load_backbone(a, revision=None):
    from transformers import (
        AutoProcessor,
        Qwen2_5_VLForConditionalGeneration,
        Qwen3VLForConditionalGeneration,
    )

    torch.manual_seed(a.seed)
    q3 = a.backbone.startswith("q3")
    patch = 32 if q3 else 28
    cls = Qwen3VLForConditionalGeneration if q3 else Qwen2_5_VLForConditionalGeneration
    processor = AutoProcessor.from_pretrained(
        a.model,
        revision=revision,
        use_fast=False,
        min_pixels=4 * patch**2,
        max_pixels=a.image_tokens * patch**2,
    )
    model = cls.from_pretrained(
        a.model,
        revision=revision,
        dtype=torch.bfloat16,
        device_map={"": torch.cuda.current_device()},
        attn_implementation="sdpa",
    )
    if (sum(p.numel() for p in model.parameters()) > 6e9) != (
        a.backbone in ("q3-8b", "7b")
    ):
        raise SystemExit("Local checkpoint size does not match --backbone")
    if model.config.model_type != ("qwen3_vl" if q3 else "qwen2_5_vl"):
        raise SystemExit("Model family does not match --backbone")
    return model, processor
