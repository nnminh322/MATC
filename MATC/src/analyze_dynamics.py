"""E2: does the calibration-time displacement model predict the realised movement of the ticket coordinates?

For every saved step s (TicketDynamicsCallback) compare, on the ticket coordinates of task t:
  realised   D_k(s) = (theta_k(s) - theta_k(0))^2                      (fp32 master values)
  predicted  E[D_k(s)] ∝ (sum_{u<=s} eta_u)^2 rho_k + (sum_{u<=s} eta_u^2)(1 - rho_k)
             (Adam step ≈ -eta_u * g/sqrt(v); stationary gradient statistics from calibration)
  sign test  sign(delta_k) = -sign(gbar_k) for coordinates with rho_k > 0.1
Reports Spearman / Pearson(log) correlations and the median realised/predicted ratio per horizon,
so the whole-task extrapolation used in select_ticket.py can be checked horizon by horizon.

  python src/analyze_dynamics.py --calib calib/task_t.pt --ticket tickets/ticket_t.pt \
      --dyn_dir dynamics/task_t --metrics training/<task>/metrics.jsonl --out dynamics/task_t/analysis.json
"""
import argparse
import glob
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from select_ticket import coord_stats  # noqa: E402


def rankdata(x):
    """average ranks (ties share their mean rank), like scipy.stats.rankdata"""
    x = x.reshape(-1)
    order = x.argsort()
    xs = x[order]
    _, inv, counts = torch.unique_consecutive(xs, return_inverse=True, return_counts=True)
    ends = counts.cumsum(0).to(torch.float64)
    avg = ends - (counts.to(torch.float64) - 1) / 2.0 - 1.0
    r = torch.empty(x.numel(), dtype=torch.float64)
    r[order] = avg[inv]
    return r


def spearman(a, b):
    ra, rb = rankdata(a.double()), rankdata(b.double())
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float((ra * rb).sum() / (ra.norm() * rb.norm() + 1e-30))


def pearson(a, b):
    a, b = a.double() - a.double().mean(), b.double() - b.double().mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-30))


def lr_schedule(metrics_path):
    lr = {}
    if metrics_path and os.path.exists(metrics_path):
        for line in open(metrics_path):
            try:
                r = json.loads(line)
            except Exception:
                continue
            if "learning_rate" in r and "step" in r:
                lr[int(r["step"])] = float(r["learning_rate"])
    return lr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", required=True)
    ap.add_argument("--ticket", required=True)
    ap.add_argument("--dyn_dir", required=True)
    ap.add_argument("--metrics", default=None)
    ap.add_argument("--n_steps", type=int, default=None, help="N_T used at selection (only for the report)")
    ap.add_argument("--max_coords", type=int, default=3_000_000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    calib = torch.load(args.calib, map_location="cpu", weights_only=True)
    ticket = torch.load(args.ticket, map_location="cpu", weights_only=True)["ticket"]
    files = sorted(glob.glob(os.path.join(args.dyn_dir, "step_*.pt")))
    if len(files) < 2:
        raise SystemExit(f"need step_00000.pt and at least one later dump in {args.dyn_dir}")
    dumps = {int(os.path.basename(f)[5:10]): f for f in files}
    base = torch.load(dumps[0], map_location="cpu", weights_only=True)["values"]
    B, n_mb = float(calib["B"]), int(calib.get("n_micro", 0))

    # rho, gbar sign on ticket coordinates (same estimator as selection), subsampled for speed
    names = [n for n in sorted(ticket) if n in base]
    rho_l, sgn_l, gabs_l, keep = [], [], [], {}
    total = sum(base[n].numel() for n in names)
    g = torch.Generator().manual_seed(0)
    for n in names:
        idx = ticket[n].view(-1).nonzero(as_tuple=True)[0]
        k = min(idx.numel(), max(1, int(args.max_coords * idx.numel() / max(total, 1))))
        sel = torch.randperm(idx.numel(), generator=g)[:k]
        keep[n] = sel
        _, _, rho = coord_stats(calib["mean"][n], calib["m2"][n], B, n_mb, 1.0)
        rho_l.append(rho.view(-1)[idx[sel]])
        gm = calib["mean"][n].float().view(-1)[idx[sel]]
        sgn_l.append(torch.sign(gm))
        gabs_l.append(gm.abs())
    rho = torch.cat(rho_l)
    gsign = torch.cat(sgn_l)
    gabs = torch.cat(gabs_l)

    lr = lr_schedule(args.metrics)
    rows = []
    for step in sorted(s for s in dumps if s > 0):
        cur = torch.load(dumps[step], map_location="cpu", weights_only=True)
        vals = cur["values"]
        delta = torch.cat([(vals[n][keep[n]] - base[n][keep[n]]) for n in names])
        if lr:
            etas = [lr.get(u, 0.0) for u in range(1, step + 1)]
        else:
            etas = [1.0] * step
        s1, s2 = sum(etas), sum(e * e for e in etas)
        pred = (s1 ** 2) * rho + s2 * (1.0 - rho)
        real = delta.double() ** 2
        moved = real > 0
        hi = rho > 0.1
        sign_ok = (torch.sign(delta) == -gsign)[hi & moved].double().mean().item() if (hi & moved).any() else float("nan")
        ratio = (real[moved] / pred.double()[moved].clamp_min(1e-30)).median().item() if moved.any() else float("nan")
        rows.append({
            "step": step, "fp32_master": bool(cur.get("fp32_master", False)), "n_coords": int(delta.numel()),
            "frac_moved": float(moved.double().mean()),
            "spearman_pred_vs_real": spearman(pred, real),
            "pearson_log_pred_vs_real": pearson(pred.double()[moved].clamp_min(1e-30).log(), real[moved].log())
            if moved.sum() > 2 else float("nan"),
            # SGD view (movement ∝ |gbar|, the premise of movement≈Fisher in CPO Prop. 3.2) vs the Adam/SNR view above
            "spearman_gradmag_vs_real": spearman(gabs, real),
            "sign_agreement_rho>0.1": sign_ok,
            "median_real_over_pred": ratio,
        })
    rep = {"calib": args.calib, "ticket": args.ticket, "n_steps": args.n_steps, "rows": rows}
    print("spearman(Adam) = rank corr. of predicted vs realised squared movement (at a fixed horizon this ranks by rho);")
    print("spearman(|g|)  = same with the SGD view |gbar|; real/pred should stay ~constant across horizons if the N_T scaling holds")
    print(f"{'step':>6}{'moved':>8}{'sp(Adam)':>10}{'pearson(log)':>14}{'sp(|g|)':>10}{'sign ok':>9}{'real/pred':>11}")
    for r in rows:
        print(f"{r['step']:>6}{r['frac_moved']:>8.3f}{r['spearman_pred_vs_real']:>10.3f}{r['pearson_log_pred_vs_real']:>14.3f}"
              f"{r['spearman_gradmag_vs_real']:>10.3f}{r['sign_agreement_rho>0.1']:>9.3f}{r['median_real_over_pred']:>11.3e}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(rep, f, indent=2)


if __name__ == "__main__":
    main()
