"""Sample device-wide NVML counters, including the separate vLLM process."""

import json
import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from statistics import mean

import torch

from . import parallel as dp


def host_memory():
    try:
        values = {
            s.split(":")[0]: int(s.split()[1]) / 2**20
            for s in Path("/proc/meminfo").read_text().splitlines()
            if s.startswith(("MemAvailable:", "SwapTotal:", "SwapFree:"))
        }
        return {
            "available_gib": round(values["MemAvailable"], 2),
            "swap_used_gib": round(values["SwapTotal"] - values["SwapFree"], 2),
        }
    except (OSError, KeyError, ValueError):
        return {}


class Monitor:
    def __init__(self, a):
        self.rank = dp.rank()
        self.device = torch.cuda.current_device()
        self.track_host = getattr(a, "method", None) == "v8a"
        self.file = (
            a.output_dir / f"gpu-rank{self.rank}.jsonl"
            if a.command == "train" or self.track_host
            else None
        )
        self.phase = "other"
        self.samples = []
        self.done = threading.Event()
        self.error = None

    def poll(self):
        try:
            while not self.done.is_set():
                phase = self.phase
                sample = (
                    phase,
                    torch.cuda.utilization(self.device),
                    torch.cuda.device_memory_used(self.device) / 2**30,
                    torch.cuda.memory_usage(self.device),
                    host_memory() if self.track_host else {},
                )
                self.samples.append(sample)
                if self.file is not None:
                    stat = {
                        **sample[4],
                        "time": time.time(),
                        "phase": phase,
                        "gpu_busy_pct": sample[1],
                        "used_gib": round(sample[2], 2),
                        "memory_io_busy_pct": sample[3],
                    }
                    with self.file.open("a") as f:
                        f.write(json.dumps(stat) + "\n")
                self.done.wait(1.0)
        except Exception as e:  # noqa: BLE001 - optional NVML failure must not interrupt training
            self.error = str(e)
            print(
                f"GPU {self.rank}: NVML telemetry unavailable ({e}). Training continues.",
                flush=True,
            )

    def stats(self):
        data = self.samples[:]
        del self.samples[: len(data)]
        if not data:
            return {}
        by_phase = defaultdict(list)
        for phase, util, *_ in data:
            by_phase[phase].append(util)
        host = [r[4] for r in data if len(r) > 4 and r[4]]
        return {
            **(
                {
                    "min_host_available_gib": min(x["available_gib"] for x in host),
                    "max_host_swap_used_gib": max(x["swap_used_gib"] for x in host),
                }
                if host
                else {}
            ),
            "gpu_samples": len(data),
            "gpu_busy_pct": round(mean(r[1] for r in data), 1),
            "gpu_busy_by_phase": {k: round(mean(v), 1) for k, v in by_phase.items()},
            "device_peak_sampled_gib": round(max(r[2] for r in data), 2),
            "memory_io_busy_pct": round(mean(r[3] for r in data), 1),
        }


@contextmanager
def monitor(policy):
    if not getattr(policy.a, "rtx96", False) or policy.device.type != "cuda":
        yield
        return
    m = Monitor(policy.a)
    policy.monitor = m
    thread = threading.Thread(target=m.poll, daemon=True)
    thread.start()
    try:
        yield
    finally:
        m.done.set()
        thread.join(timeout=2)
        policy.monitor = None
