"""Full-Text GSPO with a paired, Vision-only MATC gate on MRCL."""

import json
import math
import random
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from itertools import islice
from pathlib import Path

import torch

from . import parallel as dp
from .data import write_json
from .speed import representative
from .tickets import SparseAdam, activate, decide, propose, update_history
from .train import Run, load
from .v8_optim import JointAdam, lr_at


def stream(rows, seed):
    if not rows:
        raise ValueError("Empty V8-A fit pool")
    rng = random.Random(seed)
    order = list(rows)
    while True:
        rng.shuffle(order)
        yield from order


@torch.no_grad()
def freeze_logps(p, batch):
    rows, answers, *_ = batch
    p.model.eval()
    old = torch.zeros(len(rows), max(map(len, answers)), device=p.device)
    for idx, inp, y, mask in p.chunks(rows, answers):
        old[idx, : y.size(1)] = p.logp(p.model, inp, y, mask)
    return old


def slices(batch, n, seed):
    """Shuffle only after computing advantages on intact prompt groups."""
    rows, answers, adv, _, _ = batch
    if len(rows) % n:
        raise ValueError("Uneven GSPO slices")
    ids = list(range(len(rows)))
    random.Random(seed).shuffle(ids)
    width = len(rows) // n
    for pos in range(0, len(rows), width):
        idx = ids[pos : pos + width]
        ys = [answers[i] for i in idx]
        yield [rows[i] for i in idx], ys, adv[idx], sum(map(len, ys)), None


class V8Run(Run):
    @contextmanager
    def phase(self, name, **fields):
        p = self.policy
        monitor = getattr(p, "monitor", None)
        if monitor:
            monitor.phase = name
        if p.device.type == "cuda":
            torch.cuda.synchronize()
        dp.barrier()
        start = time.monotonic()
        yield
        if p.device.type == "cuda":
            torch.cuda.synchronize()
        dp.barrier()
        t = time.monotonic() - start
        self.timings[name] = self.timings.get(name, 0.0) + t
        self.log("phase", phase=name, task=self.name, elapsed_s=round(t, 3), **fields)

    def block(self, pool, step, n, seed, stage):
        p = self.policy
        torch.manual_seed(seed + step + dp.rank() * 10000000)
        prompts = list(islice(pool, n * self.a.batch))
        with self.phase(stage + "_rollout", step=step, updates=n):
            batch, stats = dp.fit_batch(p, prompts)
        batches = list(slices(batch, n, seed + step + dp.rank() * 10000000))
        # The first slice is exactly on policy. Score the remaining slices
        # with the generating parameters BEFORE the first optimizer update.
        with self.phase(stage + "_old", step=step, updates=n):
            block = [
                (b, freeze_logps(p, b) if j else None) for j, b in enumerate(batches)
            ]
        if self.bench:
            self.rollouts[stage] = getattr(p, "rollout_profile", {}).copy()
        self.log("rollout", stage=stage, step=step, updates=n, **stats)
        return block

    def apply_block(self, opt, block, start, stage):
        norms = []
        text_norms = []
        vision_norms = []
        with self.phase(stage + "_update", step=start, updates=len(block)):
            for step, (batch, old) in enumerate(block, start):
                self.policy.gspo_backward(batch, old)
                lr = lr_at(step, self.total, self.a.lr)
                norms.append(opt.step(lr))
                text_norms.append(opt.text_norm)
                vision_norms.append(opt.vision_norm)
        self.log(
            "updates",
            stage=stage,
            step=start + len(block),
            lr=lr,
            norms=norms,
            text_norms=text_norms,
            vision_norms=vision_norms,
        )

    def fit(self, opt, pool, start, end, seed, stage):
        for step in range(start, end, 4):
            block = self.block(pool, step, min(4, end - step), seed, stage)
            self.apply_block(opt, block, step, stage)

    def save_during(self, opt, path, inference=None):
        """Overlap the write only with read-only generation/scoring, never an update."""
        best = path.stem == "best"
        name = "save_" + path.stem
        with self.phase(name + "_stage"):
            snap, disk = opt.stage_snapshot(
                path, best, 0 if best else opt.cache_budget()
            )
        with ThreadPoolExecutor(max_workers=1) as pool:
            job = pool.submit(opt.write_snapshot, snap, disk, self.policy.device)
            result = inference() if inference else None
            with self.phase(name):
                job.result()
        self.io.append(
            {
                "name": name,
                "write_s": snap["write_s"],
                "disk_bytes": snap["disk_bytes"],
                "cached_bytes": snap["cached_bytes"],
            }
        )
        return snap, result

    def trials(self, opt, choices, pool, gate, warm, seed, folder):
        p = self.policy
        vision = self.branches[1]
        union = {}
        for mask, _ in choices.values():
            for key, ids in mask.items():
                union[key] = sorted(set(union.get(key, [])).union(ids))
        undo = SparseAdam(p.model, vision, union)
        opt.select({})
        risks = {k: r for k, (_, r) in choices.items()}
        original, block = self.save_during(
            opt,
            folder / "warm.pt",
            lambda: self.block(pool, warm, self.a.h, seed, "trial"),
        )
        results = {}
        best = None
        winner = "text"

        def score(branch):
            with self.phase("gate", branch=branch):
                return dp.gate_scores(p, gate, self.a.draws, seed + 300000)

        for i, name in enumerate(["text", *choices]):
            if i:
                with self.phase("restore_warm", branch=name):
                    undo.apply()
                    opt.restore(original)
                    if i == len(choices):
                        # No further rewind. Reclaim VRAM and let the OS
                        # drop these pages before the last candidate runs.
                        original["path"].unlink()
                        del original
                    opt.select(choices[name][0])
            self.apply_block(opt, block, warm, name)
            if not i:
                # Text is always the first incumbent. Read its weights for
                # the gate while writing optimizer state from the same step.
                best, base = self.save_during(
                    opt, folder / "best.pt", lambda: score("text")
                )
            else:
                results[name] = score(name)
            # Count ALL candidates at every interim comparison. Unseen
            # candidates have zero paired advantage, so cannot win yet.
            winner, report = decide(
                base, {k: results.get(k, base) for k in choices}, risks
            )
            if 0 < i < len(choices) and winner == name:
                del best
                best, _ = self.save_during(opt, folder / "best.pt")
        if winner != name:
            with self.phase("restore_best", branch=winner):
                undo.apply()
                opt.restore(best)
        return winner, report

    def run_task(self, parts, seed, final=False):
        p = self.policy
        a = self.a
        vision = self.branches[1]
        self.timings = {}
        self.rollouts = {}
        self.io = []
        warm = 4 if self.bench else math.ceil(0.15 * self.total)
        gate = parts["gate"][:32] if self.bench else parts["gate"]
        cal = parts["vision"][: 2 * a.batch] if self.bench else parts["vision"]
        pool = stream(parts["fit"], seed)
        opt = JointAdam(p.model, vision)
        info = {
            "task": self.name,
            "steps": self.total,
            "warm": warm,
            "text_parameters": opt.count,
            "sizes": {
                "fit": len(parts["fit"]),
                "vision": len(cal),
                "gate": len(gate),
                "post_gate": len(parts["all_fit"]),
            },
            "scratch_required_gib": opt.check_space(self.out),
        }
        self.log("begin", **info)
        self.fit(opt, pool, 0, warm, seed, "warm")
        options = {}
        if gate:
            with self.phase("calibration"):
                options, info["vision_cal"] = propose(
                    p, vision, cal, self.history, self.budget, seed + 200000
                )
                options = dp.shared(options)
            self.log("vision_tickets", **info["vision_cal"])
        if self.bench:
            if not gate:
                raise ValueError("Benchmark needs a paired gate")
            # Exercise both restores even on a task with no eligible proposals.
            mask = representative(self.branches)
            sample = {
                g.group_id: mask[g.group_id] for g in vision if g.group_id in mask
            }
            info["synthetic_trials"] = []
            for key in ("gain", "vis"):
                if key not in options:
                    options[key] = (sample, 0.0)
                    info["synthetic_trials"].append(key)
        step = warm
        winner, report = "text", {}
        if options:
            with tempfile.TemporaryDirectory(
                prefix=f"trials-r{dp.rank()}-", dir=self.out
            ) as tmp:
                winner, report = self.trials(
                    opt, options, pool, gate, warm, seed, Path(tmp)
                )
            step += a.h
        else:
            opt.select({})
        info.update(
            winner=winner,
            gate=report,
            vision_parameters=sum(m.numel() for _, _, _, m in opt.vis.entries),
            mask=opt.mask,
        )
        self.log(
            "gate_locked",
            winner=winner,
            scores=report,
            post_gate_rows=len(parts["all_fit"]),
        )
        # Only here are calibration and gate images released to training.
        end = step + 4 if self.bench else self.total
        self.fit(opt, stream(parts["all_fit"], seed + 500000), step, end, seed, "fit")
        del opt
        activate(p.model, set())
        if not final:
            torch.manual_seed(seed + 400000)
            with self.phase("history"):
                info["history_images"] = update_history(
                    p, self.branches, self.history, parts["all_fit"]
                )
        info["history_bytes"] = sum(
            x.nbytes for vals in self.history.values() for x in vals.values()
        )
        p.encode_one.cache_clear()
        info["timings_s"] = self.timings
        # save_* (excluding the stage suffix) is the exposed wait. Full
        # concurrent write durations live in per-rank diagnostics only.
        info["io_exposed_s"] = sum(
            v for k, v in self.timings.items() if k.startswith(("save_", "restore_"))
        )
        return info

    def benchmark(self, tr):
        self.name = self.a.speed_tasks[0]
        parts = tr[self.name]
        self.total = self.schedule(self.a, len(parts["fit"]), self.name)
        self.a.history = 8
        torch.manual_seed(self.a.seed)
        update_history(
            self.policy, self.branches, self.history, parts["fit"], anchor=True
        )
        info = self.run_task(parts, self.a.seed + 1000000)
        if self.policy.device.type == "cuda":
            from .speed import check_decoder

            check_decoder(self.policy, parts["fit"][:3])
            info.update(
                device=torch.cuda.get_device_name(),
                gpu_count=dp.world(),
                kv_gib=self.a.kv_gib,
                gen_batch=self.a.gen_batch,
                micro_batch=self.a.micro_batch,
                micro_tokens=self.a.micro_tokens,
            )
        info.pop("mask")
        info["benchmark_only"] = True
        info["retained_updates"] = 12
        info["scheduled_steps"] = info.pop("steps")
        for stage in ("warm", "fit"):
            info[stage + "_step_s"] = (
                sum(self.timings[stage + "_" + k] for k in ("rollout", "old", "update"))
                / 4
            )
        info["stats"] = self.time_info()
        info["fit_rollout_step_s"] = self.timings["fit_rollout"] / 4
        info["fit_only_hours_at_task_rate"] = {
            str(n): round(info["fit_step_s"] * n / 3600, 2) for n in (500, 600, 2700)
        }
        info["fit_only_steps_24h_at_task_rate"] = int(86400 / info["fit_step_s"])
        monitor = getattr(self.policy, "monitor", None)
        write_json(
            self.out / f"memory-rank{dp.rank()}.json",
            {
                "trainer": self.time_info(),
                "device": monitor.stats() if monitor else {},
                "rollouts": self.rollouts,
                "writes": self.io,
            },
        )
        dp.barrier()
        if not dp.rank():
            info["memory"] = [
                json.loads((self.out / f"memory-rank{i}.json").read_text())
                for i in range(dp.world())
            ]
            write_json(self.out / "report.json", dict(complete=True, **info))
        self.log(
            "benchmark_complete",
            fit_step_s=info["fit_step_s"],
            path=str(self.out / "report.json"),
        )

    def execute(self, tr, te):
        self.bench = self.a.command == "speed"
        self.out.mkdir(parents=True, exist_ok=True)
        if self.bench:
            return self.benchmark(tr)
        tasks = list(tr)
        latest = self.out / "last.pt"
        if not dp.rank():
            (self.out / "eval-progress.json").unlink(missing_ok=True)
        dp.barrier()
        if latest.exists():
            state = load(latest)
            self.policy.model.load_state_dict(state.pop("model"))
            self.reports = state["reports"]
            self.matrix = state["accuracy"]
            self.history = state.pop("history")
            self.restore_counts(state["stats"])
            if not dp.rank():
                write_json(self.out / "results.json", state)
            del state
            self.log("restored", tasks_completed=len(self.reports))
        else:
            self.matrix = [[None] * len(tasks)]
            torch.manual_seed(self.a.seed)
            update_history(
                self.policy,
                self.branches,
                self.history,
                tr[tasks[0]]["fit"],
                anchor=True,
            )
        for i in range(len(self.reports), len(tasks)):
            self.name = tasks[i]
            parts = tr[self.name]
            self.total = self.schedule(self.a, len(parts["fit"]), self.name)
            info = self.run_task(
                parts, self.a.seed + (i + 1) * 1000000, i + 1 == len(tasks)
            )
            self.reports.append(info)
            self.evaluate(te)
            self.persist(tasks)
