"""MATC stage & final reports printed by scripts/MATC/run_matc.sh (and saved to <root>/reports/).

  --stage train : Text-First + Joint training summary, Vision Safe Selective Gate stats
                  (opened ViT fraction, per-block allocation, collapse-to-frozen indicator),
                  exact bitwise freeze check (both Text and Vision coords).
  --stage eval  : accuracies after task t, forgetting per earlier task, running MFT/MFN/MTA,
                  and format diagnostics (spurious forgetting check).
  --stage final : full accuracy matrix, MFT/MFN/MTA vs. paper baselines, and per-task
                  Vision gate / freeze summary table.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.iat_report import (
    PAPER_FINAL,
    TASKS_PAPER,
    acc_matrix,
    fmt,
    metrics,
    read_json,
    summarize_train,
)


def stage_train(args, D, t):
    cur = D[t - 1]
    rep = {"task_id": t, "task": cur}
    tr_tf = summarize_train(os.path.join(args.root, "training_text_first", cur))
    tr_jt = summarize_train(os.path.join(args.root, "training", cur))
    tk_txt = read_json(os.path.join(args.root, "tickets", f"ticket_{t}_text.json"))
    tk_vis = read_json(os.path.join(args.root, "tickets", f"ticket_{t}_vision.json"))
    vf_tf = read_json(os.path.join(args.root, "verify", f"task_{t}_text_first.json"))
    vf_jt = read_json(os.path.join(args.root, "verify", f"task_{t}_joint.json"))

    rep.update(
        train_text_first=tr_tf,
        train_joint=tr_jt,
        ticket_text=tk_txt,
        ticket_vision=tk_vis,
        verify_text_first=vf_tf,
        verify_joint=vf_jt,
    )

    print(f"\n==================== [MATC REPORT] task {t} ({cur}) — training finished ====================")
    if tk_txt:
        print(
            f"Text ticket  : {100.0 * tk_txt['selected_param_frac']:.2f}% of LLM pool "
            f"({tk_txt['selected_units']:,}/{tk_txt['total_units']:,} units) | "
            f"mean rho {tk_txt['mean_rho_selected']:.3f} | gain x{tk_txt['gain_ratio_vs_random']:.2f} vs rnd"
        )
    if tk_vis:
        gate_state = "COLLAPSED -> Frozen-ViT" if tk_vis.get("gate_collapsed_to_frozen") else "OPENED"
        cr = tk_vis.get("cost_ratio_vs_random")
        cr_str = f" | cost x{cr:.3f} vs rnd" if cr is not None else ""
        print(
            f"Vision ticket: [{gate_state}] {100.0 * tk_vis['selected_param_frac']:.2f}% of ViT MLP pool "
            f"({tk_vis['selected_units']:,}/{tk_vis['total_units']:,} units, "
            f"gate-eligible={tk_vis['gate_eligible_units']:,}) | "
            f"mean rho {tk_vis['mean_rho_selected']:.3f} | gain x{tk_vis['gain_ratio_vs_random']:.2f} vs rnd{cr_str}"
        )

    for label, tr in (("Text-First", tr_tf), ("Joint", tr_jt)):
        if not tr:
            continue
        print(f"  [{label}] steps {tr.get('last_step')}/{tr.get('max_steps')}"
              + (f"  runtime {tr['train_runtime_h']:.2f} h" if "train_runtime_h" in tr else ""))
        for k in ("reward", "acc_reward", "length", "grad_norm"):
            if k in tr:
                v = tr[k]
                print(f"    {k:<14} first={fmt(v['first'], 3)}  last={fmt(v['last'], 3)}  mean={fmt(v['all'], 3)}")

    for label, vf in (("Text-First", vf_tf), ("Joint", vf_jt)):
        if not vf:
            continue
        ok = vf["violating_coords_outside_ticket"] == 0 and not vf.get("ticket_tensors_missing_in_ckpt")
        print(
            f"  [Freeze {label}] {'OK' if ok else 'VIOLATED'} | "
            f"text moved {vf.get('text_ticket_coords_changed', 0):,}/{vf.get('text_ticket_coords', 0):,} | "
            f"vision moved {vf.get('vision_ticket_coords_changed', 0):,}/{vf.get('vision_ticket_coords', 0):,}"
        )
    return rep


def stage_eval(args, D, t):
    a = acc_matrix(args.res_root, D)
    rep = {"task_id": t, "task": D[t - 1], "acc_row": a[t - 1][:t]}
    print(f"\n==================== [MATC REPORT] task {t} ({D[t - 1]}) — evaluation ====================")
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
    try:
        from src.format_diagnostics import print_row
        print("format check (spurious forgetting):")
        print_row(args.res_root, D, t)
    except Exception as e:
        print(f"(format check skipped: {e})")
    return rep


def stage_final(args, D):
    a = acc_matrix(args.res_root, D)
    T = len(D)
    print("\n==================== [FINAL] MATC on MRCL ====================")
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
        print(f"{'MATC':<12}{mft:>8.2f}{mfn:>8.2f}{mta:>8.2f}")
        if n == T and D == TASKS_PAPER:
            for k in ("GSPO", "CPO"):
                f, fn, ta = PAPER_FINAL[k][1]
                print(f"{k + ' paper':<12}{f:>8.2f}{fn:>8.2f}{ta:>8.2f}")
    print(f"\n{'task':<14}{'txt%':>7}{'vis%':>7}{'gate':>10}{'freeze':>8}")
    for t in range(1, T + 1):
        tk_t = read_json(os.path.join(args.root, "tickets", f"ticket_{t}_text.json")) or {}
        tk_v = read_json(os.path.join(args.root, "tickets", f"ticket_{t}_vision.json")) or {}
        vf = read_json(os.path.join(args.root, "verify", f"task_{t}_joint.json")) or {}
        tp = 100.0 * tk_t["selected_param_frac"] if "selected_param_frac" in tk_t else None
        vp = 100.0 * tk_v["selected_param_frac"] if "selected_param_frac" in tk_v else None
        gate = "-" if not tk_v else ("FROZEN" if tk_v.get("gate_collapsed_to_frozen") else "OPEN")
        fz = "-" if not vf else ("OK" if vf.get("violating_coords_outside_ticket", 1) == 0 else "FAIL")
        print(f"{D[t - 1][:13]:<14}{fmt(tp, 2):>7}{fmt(vp, 2):>7}{gate:>10}{fz:>8}")
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="MATC_CKPT_ROOT")
    ap.add_argument("--res_root", required=True, help="MATC_RES_ROOT")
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
