"""IAT-CL ticket selection (Sec. 5.2-5.3 of the proposal).  CPU only.

Inputs
  --calib        calib/task_t.pt from CalibGRPOTrainer: E_mb[g], E_mb[g^2], B, n_micro
  --prev_cummask tickets/cummask_{t-1}.pt  (union of old tickets = hard-frozen coords)
  --prev_fisher  fisher/omega_{t-1}.pt     (Omega_{<t} = sum_{j<t} F_j, raw Fisher by default)
Per coordinate (free coordinates only), with n = #micro-batch gradient samples and B = micro-batches per step:
  unbiased mean^2    gbar2 = max(0, gbar_hat^2 - Var_mb / n)          (gbar_hat^2 is biased up by Var_mb/n)
  step second moment s2    = gbar2 + Var_mb / B                        (what Adam's v tracks)
  step-level SNR     rho   = gbar2 / s2
  AdamW displacement dhat  = eta^2 (N_T^2 rho + N_T (1-rho))
  benefit            b     = eta N_T gbar2 / sqrt(s2)
  risk               r     = 0.5 * Omega * dhat
  score              = b / median(b) - lambda * r / median(r)
(eta cancels after median normalisation, so it is not an argument.)
Ranking: per tensor (K = round(density * numel) per tensor, default) or global (same total K).

Outputs
  tickets/ticket_t.pt  {"ticket": {name: bool}, "meta": {...}}
  tickets/cummask_t.pt {"cumulative": {name: bool}}
  tickets/ticket_t.json  diagnostics, incl. capacity pressure and where a global ranking would put the ticket
"""
import argparse
import json
import os
import time

import torch

EPS = 1e-30


def load(path, key=None):
    if path is None or path == "" or path == "none" or not os.path.exists(path):
        return None
    obj = torch.load(path, map_location="cpu", weights_only=True)
    return obj[key] if key is not None else obj


def coord_stats(g, m2, B, n_mb, n_steps, bias_correct=True):
    g = g.float()
    m2 = m2.float()
    g2_hat = g * g
    var_mb = (m2 - g2_hat).clamp_min(0.0)
    if bias_correct and n_mb > 1:
        var_mb = var_mb * (n_mb / (n_mb - 1.0))          # unbiased sample variance
        g2 = (g2_hat - var_mb / n_mb).clamp_min(0.0)     # unbiased estimate of gbar^2
    else:
        g2 = g2_hat
    s2 = g2 + var_mb / B + EPS          # E[g_step^2]  (Adam's v)
    rho = (g2 / s2).clamp(0.0, 1.0)
    benefit = n_steps * g2 / s2.sqrt()
    disp = n_steps * n_steps * rho + n_steps * (1.0 - rho)
    return benefit, disp, rho


def lex_topk(score, first, pool, K):
    """indices of K coordinates of `pool`: those in `first` by descending score, then the rest of `pool`"""
    ninf = float("-inf")
    a = first & pool
    n_a = int(a.sum())
    if n_a >= K:
        return torch.topk(score.masked_fill(~a, ninf), K, sorted=False).indices
    idx_a = a.nonzero(as_tuple=True)[0]
    rest = torch.topk(score.masked_fill(~(pool & ~a), ninf), K - n_a, sorted=False).indices
    return torch.cat([idx_a, rest])


def module_of(name):
    return name.split(".")[-2]  # q_proj, k_proj, ..., down_proj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", default=None, help="not needed for --mode random")
    ap.add_argument("--shapes_from", default=None, help="model dir or ticket file giving tensor shapes (random mode without calib)")
    ap.add_argument("--prev_cummask", default=None)
    ap.add_argument("--prev_fisher", default=None)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--task_id", type=int, required=True)
    ap.add_argument("--density", type=float, default=0.10, help="ticket size per task, fraction of each tensor (or of all coords for global)")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--n_steps", type=int, required=True, help="N_T: optimizer steps that task t will train for")
    ap.add_argument("--mode", choices=["ias", "benefit", "risk", "random"], default="ias",
                    help="ias = benefit - lambda*risk; benefit = FISH-like; risk = TaLoS-like (lowest risk); random")
    ap.add_argument("--ranking", choices=["per_tensor", "global"], default="per_tensor")
    ap.add_argument("--no_bias_correction", action="store_true")
    ap.add_argument("--ticket_size", choices=["fixed", "adaptive"], default="fixed",
                    help="fixed: K coords per tensor, coords with estimated benefit > 0 first; "
                         "adaptive: only coords with benefit > 0 (ticket may be smaller than K)")
    ap.add_argument("--median_samples", type=int, default=4_000_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    gen = torch.Generator().manual_seed(args.seed + 1000 * args.task_id)
    os.makedirs(args.out_dir, exist_ok=True)

    calib = load(args.calib)
    if calib is None:
        if args.mode != "random":
            raise SystemExit(f"--calib {args.calib} not found (required for mode {args.mode})")
        shapes = shapes_from(args.shapes_from)
        mean = {n: torch.zeros(s) for n, s in shapes.items()}
        m2, B, n_mb = mean, 1.0, 1
    else:
        mean, m2, B = calib["mean"], calib["m2"], float(calib["B"])
        n_mb = int(calib.get("n_micro", 0))
    names = list(mean.keys())
    prev_cum = load(args.prev_cummask, "cumulative") or {}
    omega = load(args.prev_fisher, "omega")
    use_risk = args.mode in ("ias", "risk") and omega is not None
    lam = args.lam if args.mode == "ias" else (1.0 if args.mode == "risk" else 0.0)
    N = float(args.n_steps)
    bc = not args.no_bias_correction
    print(f"[select] task {args.task_id}: {len(names)} tensors, B={B:.0f}, n_micro={n_mb}, N_T={N:.0f}, mode={args.mode}, "
          f"ranking={args.ranking}, risk={'on' if use_risk else 'off'}, density={args.density}, lambda={lam}, bias_corr={bc}")
    if args.mode == "risk" and omega is None:
        print("[select] mode=risk but no Omega yet (first task) -> falls back to random")

    def free_mask(name, shape):
        if name in prev_cum:
            return ~prev_cum[name].bool().view(shape)
        return torch.ones(shape, dtype=torch.bool)

    def raw_score(n, b, d):
        """risk r = 0.5 * Omega * dhat (also computed for diagnostics when the mode does not use it)"""
        return 0.5 * omega[n].float().view(b.shape) * d

    # ---------- pass 1: medians of b and r over free coordinates (sub-sampled) + sample for global threshold ----------
    med_b, med_r = 1.0, 1.0
    total = sum(mean[n].numel() for n in names)
    sb, sr, s_rand = [], [], []
    if args.mode != "random":
        for n in names:
            b, d, _ = coord_stats(mean[n], m2[n], B, n_mb, N, bc)
            fr = free_mask(n, b.shape).view(-1)
            k = max(1, int(round(args.median_samples * b.numel() / total)))
            idx = torch.randint(0, b.numel(), (k,), generator=gen)
            idx = idx[fr[idx]]
            sb.append(b.view(-1)[idx])
            if use_risk:
                sr.append(0.5 * omega[n].float().view(-1)[idx] * d.view(-1)[idx])
        sb = torch.cat(sb)
        pos = sb[sb > 0]
        med_b = pos.median().item() if pos.numel() else 1.0
        if use_risk:
            sr = torch.cat(sr)
            pos = sr[sr > 0]
            med_r = pos.median().item() if pos.numel() else 1.0
        print(f"[select] median(b)={med_b:.3e}  median(r)={med_r:.3e}")

    def norm_score(b, r):
        if args.mode == "random":
            return None
        if args.mode == "risk":
            return -(r / med_r) if r is not None else None
        sc = b / med_b
        if r is not None and lam > 0:
            sc = sc - lam * r / med_r
        return sc

    # global threshold from the sample (same total budget as per-tensor ranking)
    n_free_total = sum(int(free_mask(n, mean[n].shape).sum()) for n in names)
    K_total = sum(min(int(round(args.density * mean[n].numel())), int(free_mask(n, mean[n].shape).sum())) for n in names)
    use_elig = args.mode in ("ias", "benefit")   # lexicographic priority: benefit > 0 first, then score
    tau = None          # (tau_eligible, tau_rest) for global ranking
    if args.mode not in ("random",) and not (args.mode == "risk" and not use_risk) and len(sb):
        s_score = norm_score(sb, sr if use_risk else None).float()[:16_000_000]
        frac_needed = K_total / max(n_free_total, 1)
        if use_elig:
            e = sb[: s_score.numel()] > 0
            frac_e = float(e.double().mean())
            if frac_e >= frac_needed and e.any():
                tau = (torch.quantile(s_score[e], 1.0 - frac_needed / frac_e).item(), float("inf"))
            else:
                rest = s_score[~e]
                q = 1.0 - (frac_needed - frac_e) / max(1.0 - frac_e, 1e-12)
                tau = (float("-inf"), torch.quantile(rest, min(max(q, 0.0), 1.0)).item() if rest.numel() else float("inf"))
        else:
            tau = (torch.quantile(s_score, min(max(1.0 - frac_needed, 0.0), 1.0)).item(), float("inf"))

    # ---------- pass 2: selection ----------
    ticket, cumulative = {}, {}
    diag = {"n_total": 0, "n_ticket": 0, "n_prev_frozen": 0, "rho_ticket_sum": 0.0, "rho_free_sum": 0.0,
            "n_free": 0, "risk_ticket_sum": 0.0, "risk_free_mean_x_K": 0.0, "benefit_ticket_sum": 0.0,
            "benefit_free_mean_x_K": 0.0, "benefit_unconstrained_sum": 0.0, "wanted_frozen": 0, "K_unconstrained": 0,
            "per_module": {}, "per_module_global": {}}
    for n in names:
        shape = mean[n].shape
        b, d, rho = coord_stats(mean[n], m2[n], B, n_mb, N, bc)
        fr = free_mask(n, shape)
        n_free = int(fr.sum())
        K = min(int(round(args.density * b.numel())), n_free)
        r_all = raw_score(n, b, d) if omega is not None else None
        sc = norm_score(b, r_all if use_risk else None)
        if sc is None:
            sc = torch.rand(shape, generator=gen)
        flat = sc.reshape(-1)
        free = fr.view(-1)
        elig = free & (b.view(-1) > 0) if use_elig else free

        def pick_global():
            if tau is None:
                return None
            sel = elig & (flat > tau[0])
            if use_elig:
                sel |= free & ~elig & (flat > tau[1])
            return sel

        m = torch.zeros(b.numel(), dtype=torch.bool)
        if args.ticket_size == "adaptive" and use_elig:
            K = min(K, int(elig.sum()))
        if args.ranking == "global" and tau is not None:
            m = pick_global()
            if args.ticket_size == "adaptive" and use_elig:
                m &= elig
        elif K > 0:
            # coordinates with positive estimated benefit first; if too few, fill with the best-scoring (least risky) rest
            m[lex_topk(flat, elig, free, K)] = True
        m = m.view(shape)
        K_sel = int(m.sum())
        ticket[n] = m
        prev = prev_cum[n].bool().view(shape) if n in prev_cum else torch.zeros(shape, dtype=torch.bool)
        assert not (m & prev).any(), f"ticket overlaps frozen coords in {n}"
        cumulative[n] = prev | m

        # capacity pressure: what the task would pick if nothing were frozen
        Ku = int(round(args.density * b.numel()))
        if args.mode in ("ias", "benefit") and Ku > 0:
            everything = torch.ones_like(free)
            top_u = lex_topk(flat, (b.view(-1) > 0) if use_elig else everything, everything, Ku)
            diag["benefit_unconstrained_sum"] += float(b.view(-1)[top_u].sum())
            diag["wanted_frozen"] += int(prev.view(-1)[top_u].sum())
            diag["K_unconstrained"] += Ku
        # where a global ranking would put capacity (diagnostic)
        mod = module_of(n)
        if tau is not None:
            g_cnt = int(pick_global().sum())
            pg = diag["per_module_global"].setdefault(mod, [0, 0])
            pg[0] += g_cnt
            pg[1] += b.numel()

        diag["n_total"] += b.numel()
        diag["n_ticket"] += K_sel
        diag["n_prev_frozen"] += int(prev.sum())
        diag["n_free"] += n_free
        diag["rho_ticket_sum"] += float(rho[m].sum())
        diag["rho_free_sum"] += float(rho[fr].sum())
        diag["benefit_ticket_sum"] += float(b[m].sum())
        diag["n_ticket_pos_benefit"] = diag.get("n_ticket_pos_benefit", 0) + int((b[m] > 0).sum())
        diag["n_free_pos_benefit"] = diag.get("n_free_pos_benefit", 0) + int((b[fr] > 0).sum())
        diag["benefit_free_mean_x_K"] += float(b[fr].mean()) * K_sel if n_free else 0.0
        if r_all is not None:
            diag["risk_ticket_sum"] += float(r_all[m].sum())
            diag["risk_free_mean_x_K"] += float(r_all[fr].mean()) * K_sel if n_free else 0.0
        pm = diag["per_module"].setdefault(mod, [0, 0])
        pm[0] += K_sel
        pm[1] += b.numel()

    meta = {
        "task_id": args.task_id, "mode": args.mode, "ranking": args.ranking, "density": args.density, "lam": lam,
        "n_steps": args.n_steps, "B": B, "n_micro": n_mb, "bias_correction": bc, "med_b": med_b, "med_r": med_r,
        "risk_used": use_risk, "global_tau": list(tau) if tau is not None else None, "ticket_size": args.ticket_size,
        "calib": args.calib, "prev_cummask": args.prev_cummask, "prev_fisher": args.prev_fisher,
    }
    torch.save({"ticket": ticket, "meta": meta}, os.path.join(args.out_dir, f"ticket_{args.task_id}.pt"))
    torch.save({"cumulative": cumulative, "meta": meta}, os.path.join(args.out_dir, f"cummask_{args.task_id}.pt"))

    nt = max(diag["n_ticket"], 1)
    summary = {
        **meta,
        "ticket_frac": diag["n_ticket"] / diag["n_total"],
        "cumulative_frac": (diag["n_prev_frozen"] + diag["n_ticket"]) / diag["n_total"],
        "mean_rho_ticket": diag["rho_ticket_sum"] / nt,
        "ticket_frac_positive_benefit": diag.get("n_ticket_pos_benefit", 0) / nt,
        "free_frac_positive_benefit": diag.get("n_free_pos_benefit", 0) / max(diag["n_free"], 1),
        "mean_rho_free": diag["rho_free_sum"] / max(diag["n_free"], 1),
        "benefit_ratio_vs_random": diag["benefit_ticket_sum"] / max(diag["benefit_free_mean_x_K"], EPS),
        "risk_ratio_vs_random": (diag["risk_ticket_sum"] / max(diag["risk_free_mean_x_K"], EPS)) if omega is not None else None,
        # capacity pressure: benefit kept vs. the unconstrained choice, and how much of that choice was already frozen
        "capacity_benefit_retention": (diag["benefit_ticket_sum"] / max(diag["benefit_unconstrained_sum"], EPS))
        if diag["K_unconstrained"] else None,
        "wanted_frozen_frac": (diag["wanted_frozen"] / diag["K_unconstrained"]) if diag["K_unconstrained"] else None,
        "per_module_frac": {k: v[0] / v[1] for k, v in diag["per_module"].items()},
        "per_module_frac_global": {k: v[0] / v[1] for k, v in diag["per_module_global"].items()} or None,
        "seconds": time.time() - t0,
    }
    with open(os.path.join(args.out_dir, f"ticket_{args.task_id}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


def shapes_from(path):
    """tensor shapes of ticket-eligible weights from a model dir (safetensors) or an existing ticket/cummask file"""
    import glob
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.iat_utils import is_ticket_eligible
    if path and os.path.isfile(path):
        obj = torch.load(path, map_location="cpu", weights_only=True)
        d = obj.get("ticket") or obj.get("cumulative")
        return {n: tuple(v.shape) for n, v in d.items()}
    import re
    from safetensors import safe_open
    out = {}
    for f in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
        with safe_open(f, framework="pt") as h:
            for k in h.keys():
                shp = tuple(h.get_slice(k).get_shape())
                name = re.sub(r"^model\.layers\.", "model.language_model.layers.", k)  # older checkpoint naming
                if is_ticket_eligible(name, shp):
                    out[name] = shp
    if not out:
        raise SystemExit(f"no ticket-eligible tensors found in {path}")
    return out


if __name__ == "__main__":
    main()
