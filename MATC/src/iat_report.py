"""IAT-CL reports printed by run_iat.sh right after each stage (and saved to <root>/reports/).

  --stage train : GSPO training summary of task t (reward/accuracy/length/clip curves summarised),
                  ticket statistics (ticket_t.json) and exact-freeze check (verify/task_t.json)
  --stage eval  : accuracies after task t, forgetting of every earlier task, running MFT/MFN/MTA
  --stage final : full accuracy matrix, metrics vs. the paper, per-task table
"""
import argparse
import json
import os
import re

TASKS_PAPER = ["MedBookVQA", "Navigation", "We-Math2", "Puzzle", "FinMME"]
PAPER_FINAL = {  # Table 2 (Qwen3-VL-2B), final accuracy on each task + (MFT, MFN, MTA)
    "Zero-shot": ([52.63, 0.00, 17.23, 35.75, 32.75], (None, None, 27.67)),
    "GSPO": ([69.27, 11.95, 45.20, 75.75, 41.05], (68.23, 48.64, 57.96)),
    "CPO": ([76.06, 43.38, 49.03, 78.00, 42.65], (68.28, 57.82, 62.28)),
}


def read_jsonl(path):
    out = []
    if os.path.exists(path):
        for line in open(path):
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


def read_json(path):
    return json.load(open(path)) if os.path.exists(path) else None


def train_records(out_dir):
    recs = read_jsonl(os.path.join(out_dir, "metrics.jsonl"))
    if not recs:
        st = read_json(os.path.join(out_dir, "trainer_state.json"))
        if st:
            recs = [{"step": r.get("step"), **r} for r in st.get("log_history", [])]
    # keep the last record per step (resume can duplicate)
    by_step = {}
    for r in recs:
        if "loss" in r or "reward" in r:
            by_step[r.get("step")] = r
    return [by_step[k] for k in sorted(k for k in by_step if k is not None)], recs


def first_key(rec, patterns):
    for p in patterns:
        for k in rec:
            if re.fullmatch(p, k):
                return k
    return None


def mean(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return sum(xs) / len(xs) if xs else float("nan")


def summarize_train(out_dir, window=20):
    rows, raw = train_records(out_dir)
    if not rows:
        return None
    allkeys = {}
    for r in rows:
        for k in r:
            allkeys.setdefault(k, None)
    keys = {
        "reward": first_key(allkeys, [r"reward"]),
        "acc_reward": first_key(allkeys, [r"rewards/accuracy_reward/mean", r"rewards/.*accuracy.*/mean"]),
        "reward_std": first_key(allkeys, [r"reward_std"]),
        "zero_std_frac": first_key(allkeys, [r"frac_reward_zero_std"]),
        "length": first_key(allkeys, [r"completions/mean_length"]),
        "clipped_len": first_key(allkeys, [r"completions/clipped_ratio"]),
        "clip_ratio": first_key(allkeys, [r"clip_ratio/region_mean", r"clip_ratio.*"]),
        "entropy": first_key(allkeys, [r"entropy"]),
        "grad_norm": first_key(allkeys, [r"grad_norm"]),
        "step_time": first_key(allkeys, [r"step_time"]),
    }
    s = {"steps_logged": len(rows), "last_step": rows[-1].get("step"), "max_steps": rows[-1].get("max_steps")}
    for name, k in keys.items():
        if not k:
            continue
        series = [r[k] for r in rows if isinstance(r.get(k), (int, float))]
        if not series:
            continue
        w = min(window, max(1, len(series) // 3))
        s[name] = {"first": mean(series[:w]), "last": mean(series[-w:]), "all": mean(series)}
    rt = [r for r in raw if "train_runtime" in r]
    if rt:
        s["train_runtime_h"] = rt[-1]["train_runtime"] / 3600.0
    return s


def acc_matrix(res_root, datasets):
    T = len(datasets)
    a = [[None] * T for _ in range(T)]
    for i in range(T):
        for j in range(i + 1):
            p = os.path.join(res_root, datasets[i], datasets[j], "evaluation_stats.txt")
            if os.path.exists(p):
                m = re.search(r"Accuracy:\s*([0-9.]+)\s*%", open(p).read())
                if m:
                    a[i][j] = float(m.group(1))
    return a


def metrics(a, n):
    last = n - 1
    mft = mean([a[i][i] for i in range(n)])
    mfn = mean([a[last][j] for j in range(n)])
    mta = mean([mean([a[i][j] for i in range(j, n)]) for j in range(n)])
    return mft, mfn, mta


def fmt(x, nd=2):
    return "   -  " if x is None or x != x else f"{x:.{nd}f}"


def stage_train(args, D, t):
    cur = D[t - 1]
    rep = {"task_id": t, "task": cur}
    tr = summarize_train(os.path.join(args.root, "training", cur))
    tk = read_json(os.path.join(args.root, "tickets", f"ticket_{t}.json"))
    vf = read_json(os.path.join(args.root, "verify", f"task_{t}.json"))
    rep.update(train=tr, ticket=tk, verify=vf)
    print(f"\n==================== [REPORT] task {t} ({cur}) — training finished ====================")
    if tr:
        print(f"steps {tr.get('last_step')}/{tr.get('max_steps')}"
              + (f"   runtime {tr['train_runtime_h']:.2f} h" if "train_runtime_h" in tr else ""))
        print(f"{'metric':<16}{'first':>10}{'last':>10}{'mean':>10}")
        for k in ["reward", "acc_reward", "reward_std", "zero_std_frac", "length", "clipped_len", "clip_ratio",
                  "entropy", "grad_norm", "step_time"]:
            if k in tr:
                v = tr[k]
                print(f"{k:<16}{fmt(v['first'], 3):>10}{fmt(v['last'], 3):>10}{fmt(v['all'], 3):>10}")
    else:
        print("no training metrics found")
    if tk:
        rr = tk.get("risk_ratio_vs_random")
        print(f"ticket: {100 * tk['ticket_frac']:.2f}% of LLM linear weights | cumulative frozen+ticket "
              f"{100 * tk['cumulative_frac']:.2f}% | mean rho ticket {tk['mean_rho_ticket']:.3f} vs free "
              f"{tk['mean_rho_free']:.3f} | benefit x{tk['benefit_ratio_vs_random']:.2f} vs random | "
              f"risk x{rr:.3f} vs random" if rr is not None else
              f"ticket: {100 * tk['ticket_frac']:.2f}% | benefit x{tk['benefit_ratio_vs_random']:.2f} vs random | "
              f"risk: n/a (first task)")
        pm = tk.get("per_module_frac") or {}
        print("ticket share per module: " + ", ".join(f"{k} {100 * v:.1f}%" for k, v in pm.items()))
    dy = read_json(os.path.join(args.root, "dynamics", f"task_{t}", "analysis.json"))
    if tk and tk.get("capacity_benefit_retention") is not None:
        print(f"capacity: benefit kept vs unconstrained choice {100 * tk['capacity_benefit_retention']:.1f}% | "
              f"unconstrained choice already frozen {100 * tk['wanted_frozen_frac']:.1f}%")
    if tk and tk.get("per_module_frac_global"):
        print("global ranking would allocate: " + ", ".join(f"{k} {100 * v:.1f}%" for k, v in tk["per_module_frac_global"].items()))
    if dy and dy.get("rows"):
        print("displacement model (E2): step  spearman(Adam)  spearman(|g|)  sign-ok  real/pred")
        for r in dy["rows"]:
            print(f"   {r['step']:>5}  {r['spearman_pred_vs_real']:>13.3f}  {r['spearman_gradmag_vs_real']:>13.3f}"
                  f"  {r['sign_agreement_rho>0.1']:>7.3f}  {r['median_real_over_pred']:>9.2e}")
        rep["dynamics"] = dy["rows"]
    if vf:
        ok = vf["violating_coords_outside_ticket"] == 0 and not vf.get("ticket_tensors_missing_in_ckpt")
        print(f"exact freeze: {'OK' if ok else 'VIOLATED'} | ticket coords that moved (bf16): "
              f"{100 * vf['ticket_changed_frac']:.1f}%")
    return rep


def stage_eval(args, D, t):
    a = acc_matrix(args.res_root, D)
    rep = {"task_id": t, "task": D[t - 1], "acc_row": a[t - 1][:t]}
    print(f"\n==================== [REPORT] task {t} ({D[t - 1]}) — evaluation ====================")
    print(f"{'eval on':<14}{'acc now':>9}{'acc when learned':>18}{'forgetting':>12}{'CPO final*':>12}")
    paper_idx = {d: i for i, d in enumerate(TASKS_PAPER)}
    for j in range(t):
        now, learned = a[t - 1][j], a[j][j]
        forg = (learned - now) if (now is not None and learned is not None) else None
        cpo = PAPER_FINAL["CPO"][0][paper_idx[D[j]]] if D[j] in paper_idx else None
        print(f"{D[j]:<14}{fmt(now):>9}{fmt(learned):>18}{fmt(forg):>12}{fmt(cpo):>12}")
    rows_done = [i for i in range(t) if all(a[i][j] is not None for j in range(i + 1))]
    if len(rows_done) == t:
        mft, mfn, mta = metrics(a, t)
        rep.update(MFT=mft, MFN=mfn, MTA=mta)
        print(f"running over {t} task(s): MFT {mft:.2f} | MFN {mfn:.2f} | MTA {mta:.2f}")
    print("* CPO final = paper Table 2 accuracy after all 5 tasks (reference only until t = 5)")
    try:
        import sys as _sys
        _sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from format_diagnostics import print_row
        print("format check (spurious forgetting): fmt_fail = no \\boxed / truncated / wrong answer type or alphabet")
        print_row(args.res_root, D, t)
    except Exception as e:  # merge.jsonl missing etc.
        print(f"(format check skipped: {e})")
    return rep


def stage_final(args, D):
    a = acc_matrix(args.res_root, D)
    T = len(D)
    print("\n==================== [FINAL] IAT-CL on MRCL ====================")
    print("accuracy a[i][j] (row: after training task i, col: evaluated on task j)")
    print(" " * 14 + "".join(f"{d[:10]:>11}" for d in D))
    for i in range(T):
        print(f"{D[i][:13]:<14}" + "".join(f"{fmt(a[i][j]):>11}" if j <= i else f"{'':>11}" for j in range(T)))
    rep = {"acc": a}
    n = max([i + 1 for i in range(T) if all(a[i][j] is not None for j in range(i + 1))] or [0])
    if n:
        mft, mfn, mta = metrics(a, n)
        rep.update(MFT=mft, MFN=mfn, MTA=mta, n_tasks=n)
        print(f"\n{'method':<12}{'MFT':>8}{'MFN':>8}{'MTA':>8}   (over {n}/{T} tasks)")
        print(f"{'IAT-CL':<12}{mft:>8.2f}{mfn:>8.2f}{mta:>8.2f}")
        if n == T and D == TASKS_PAPER:
            for k in ["GSPO", "CPO"]:
                f, fn, ta = PAPER_FINAL[k][1]
                print(f"{k + ' paper':<12}{f:>8.2f}{fn:>8.2f}{ta:>8.2f}")
            print(f"\n{'final acc':<12}" + "".join(f"{d[:10]:>11}" for d in D))
            print(f"{'IAT-CL':<12}" + "".join(f"{fmt(a[T - 1][j]):>11}" for j in range(T)))
            for k in ["GSPO", "CPO"]:
                print(f"{k + ' paper':<12}" + "".join(f"{x:>11.2f}" for x in PAPER_FINAL[k][0]))
    print(f"\n{'task':<14}{'steps':>7}{'reward first→last':>20}{'len last':>10}{'risk vs rnd':>13}{'freeze':>8}")
    for t in range(1, T + 1):
        tr = summarize_train(os.path.join(args.root, "training", D[t - 1])) or {}
        tk = read_json(os.path.join(args.root, "tickets", f"ticket_{t}.json")) or {}
        vf = read_json(os.path.join(args.root, "verify", f"task_{t}.json")) or {}
        rw = tr.get("reward", {})
        rr = tk.get("risk_ratio_vs_random")
        fz = "-" if not vf else ("OK" if vf.get("violating_coords_outside_ticket", 1) == 0 else "FAIL")
        print(f"{D[t - 1][:13]:<14}{str(tr.get('last_step', '-')):>7}"
              f"{(fmt(rw.get('first'), 3) + ' → ' + fmt(rw.get('last'), 3)) if rw else '-':>20}"
              f"{fmt(tr.get('length', {}).get('last'), 0):>10}{fmt(rr, 3):>13}{fz:>8}")
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="IAT_CKPT_ROOT")
    ap.add_argument("--res_root", required=True, help="IAT_RES_ROOT")
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--task_id", type=int, default=None)
    ap.add_argument("--stage", choices=["train", "eval", "final"], required=True)
    args = ap.parse_args()
    D = args.datasets
    if args.stage == "train":
        rep = stage_train(args, D, args.task_id)
        name = f"task_{args.task_id}_train.json"
    elif args.stage == "eval":
        rep = stage_eval(args, D, args.task_id)
        name = f"task_{args.task_id}_eval.json"
    else:
        rep = stage_final(args, D)
        name = "final.json"
    os.makedirs(os.path.join(args.root, "reports"), exist_ok=True)
    with open(os.path.join(args.root, "reports", name), "w") as f:
        json.dump(rep, f, indent=2)


if __name__ == "__main__":
    main()
