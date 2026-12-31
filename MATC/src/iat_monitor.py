"""Live status of an IAT-CL run (safe to call any time from a notebook cell).

  python src/iat_monitor.py --root $IAT_CKPT_ROOT --datasets ... [--pid_file F] [--plot out.png]
Shows: process alive?, per-task stage checklist, current step / ETA of the running GSPO stage,
latest training metrics, GPU usage, recent errors in the newest log; optionally plots curves.
"""
import argparse
import glob
import json
import os
import re
import subprocess
import time

STAGES = ["calib", "select", "train", "verify", "eval", "fisher"]
ERR_RE = re.compile(r"Traceback|Error|out of memory|OOM|NCCL error|Killed|FAILED", re.I)


def read_jsonl(path):
    out = []
    if os.path.exists(path):
        for line in open(path):
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    return out


def hms(sec):
    if sec is None or sec != sec or sec < 0:
        return "-"
    sec = int(sec)
    return f"{sec // 3600}h{(sec % 3600) // 60:02d}m"


def pick(rec, *names):
    for n in names:
        for k in rec:
            if re.fullmatch(n, k):
                return rec[k]
    return None


def stage_progress(path):
    recs = [r for r in read_jsonl(path) if "loss" in r or "reward" in r]
    if not recs:
        return None
    last = recs[-1]
    step, mx = last.get("step", 0), last.get("max_steps", 0)
    rate = None
    tail = recs[-min(len(recs), 20):]
    if len(tail) >= 2 and tail[-1]["step"] > tail[0]["step"]:
        rate = (tail[-1]["time"] - tail[0]["time"]) / (tail[-1]["step"] - tail[0]["step"])
    return {"step": step, "max": mx, "sec_per_step": rate, "last": last, "recs": recs,
            "eta": (mx - step) * rate if rate else None, "age": time.time() - last["time"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--pid_file", default=None)
    ap.add_argument("--plot", default=None)
    args = ap.parse_args()
    D, R = args.datasets, args.root
    print(f"== IAT-CL monitor  {time.strftime('%Y-%m-%d %H:%M:%S')}  root={R}")

    if args.pid_file and os.path.exists(args.pid_file):
        pid = open(args.pid_file).read().strip()
        alive = subprocess.run(["bash", "-c", f"kill -0 {pid} 2>/dev/null"]).returncode == 0
        print(f"pipeline pid {pid}: {'RUNNING' if alive else 'NOT RUNNING'}")

    state = os.path.join(R, "state")
    print("\ntask            " + " ".join(f"{s:>7}" for s in STAGES))
    current = None
    for t, d in enumerate(D, 1):
        marks = []
        for s in STAGES:
            done = os.path.exists(os.path.join(state, f"task{t}.{s}.done"))
            if s == "fisher" and t == len(D):
                marks.append("      /")
                continue
            marks.append("     ok" if done else "      .")
            if not done and current is None:
                current = (t, d, s)
        print(f"{t} {d[:13]:<13} " + " ".join(marks))
    if current is None:
        print("\nall stages finished")
    else:
        t, d, s = current
        print(f"\nnext/running: task {t} ({d}) stage '{s}'")
        path = {"calib": os.path.join(R, "calib_run", d, "metrics.jsonl"),
                "train": os.path.join(R, "training", d, "metrics.jsonl")}.get(s)
        p = stage_progress(path) if path else None
        if p:
            print(f"  step {p['step']}/{p['max']} | {p['sec_per_step'] or float('nan'):.1f} s/step | "
                  f"stage ETA {hms(p['eta'])} | last log {hms(p['age'])} ago")
            recs = p["recs"]

            def latest(pat):  # generation metrics are not logged on every step -> newest record that has it
                for r in reversed(recs):
                    v = pick(r, pat)
                    if isinstance(v, (int, float)):
                        return v
                return None
            vals = {
                "reward": latest(r"reward"), "acc_reward": latest(r"rewards/.*accuracy.*/mean"),
                "reward_std": latest(r"reward_std"), "len": latest(r"completions/mean_length"),
                "clip": latest(r"clip_ratio/region_mean"), "grad_norm": latest(r"grad_norm"),
                "lr": latest(r"learning_rate"), "entropy": latest(r"entropy"),
            }
            print("  " + " | ".join(f"{k} {v:.4g}" for k, v in vals.items() if isinstance(v, (int, float))))
            # rough ETA for the rest of the run: remaining GSPO steps x current speed
            if p["sec_per_step"] and s == "train":
                steps_left = p["max"] - p["step"]
                for d2 in D[t:]:
                    steps_left += (200 if d2 == "MedBookVQA" else 600) + 16
                print(f"  rough ETA whole run (GSPO steps only): {hms(steps_left * p['sec_per_step'])}")

    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        print("\nGPU  util%  mem(GB)")
        for line in q.strip().splitlines():
            i, u, mu, mt = [x.strip() for x in line.split(",")]
            print(f"{i:>3}  {u:>5}  {int(mu) / 1024:.1f}/{int(mt) / 1024:.0f}")
    except Exception:
        pass

    logs = sorted(glob.glob(os.path.join(R, "logs", "*.log")), key=os.path.getmtime)
    if logs:
        newest = logs[-1]
        lines = open(newest, errors="ignore").read().splitlines()[-400:]
        errs = [l for l in lines if ERR_RE.search(l) and "WARNING" not in l]
        print(f"\nnewest log: {newest}")
        if errs:
            print("  recent error-like lines:")
            for l in errs[-8:]:
                print("   ", l[:220])
        else:
            print("  no error-like lines in the last 400 lines")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        panels = [("reward", r"reward"), ("accuracy reward", r"rewards/.*accuracy.*/mean"),
                  ("completion length", r"completions/mean_length"), ("clip ratio", r"clip_ratio/region_mean")]
        fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 3.6))
        for d in D:
            recs = [r for r in read_jsonl(os.path.join(R, "training", d, "metrics.jsonl")) if "loss" in r or "reward" in r]
            if not recs:
                continue
            for ax, (title, pat) in zip(axes, panels):
                xs = [r["step"] for r in recs if isinstance(pick(r, pat), (int, float))]
                ys = [pick(r, pat) for r in recs if isinstance(pick(r, pat), (int, float))]
                if ys:
                    k = max(1, len(ys) // 50)  # light smoothing
                    ys_s = [sum(ys[max(0, i - k):i + 1]) / len(ys[max(0, i - k):i + 1]) for i in range(len(ys))]
                    ax.plot(xs, ys_s, label=d, linewidth=1.5, marker="o" if len(ys) < 30 else None, markersize=3)
        for ax, (title, _) in zip(axes, panels):
            ax.set_title(title)
            ax.set_xlabel("step")
            ax.grid(alpha=0.3)
        axes[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=110)
        print(f"\nplot saved to {args.plot}")


if __name__ == "__main__":
    main()
