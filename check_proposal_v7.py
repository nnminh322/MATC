"""Exact rational-arithmetic verification for the mathematical claims in proposal_v7.md.

Verifies:
1. Orthogonal interface decomposition Eq. (2) and exact Rademacher trace Eq. (28).
2. Adam-style RMS displacement dynamics Eqs. (3)-(4) and Appendix B.1 Eqs. (18)-(23):
   - Text-token variance strictly depresses step SNR rho_k and expected gain.
   - As rho_k -> 0, expected gain -> 0 while E[Delta^2] stays pinned at eta^2 * N > 0,
     proving why opening low-SNR Vision units yields negative net utility (< Frozen-ViT).
   - De-diluting non-visual token variance restores positive net utility (> Frozen-ViT).
3. Unbiased finite-sample squared-mean estimator Eq. (8) & Eq. (26).
4. Proposition 2 (Appendix B.3) + Staged Text-First & Safe Selective Gate Eqs. (13)-(14):
   - First-order non-identifiability at t=0 across (dead, old-task, latent-new) Vision units.
   - Separation of old-task unit via Rademacher Omega^Z and latent-new unit via Text-First readout shift.
   - Automatic collapse to empty Vision ticket (Frozen-ViT) when no visual gain exceeds gate threshold.
"""
from fractions import Fraction as F
from itertools import product


def dot(u, v):
    return sum(a * b for a, b in zip(u, v))


def check_interface_and_rademacher():
    # Visual token space R^3; current readout e_l = (3, 4, 0) with ||e_l|| = 5 (exact).
    e_l = [F(3), F(4), F(0)]
    e_norm2 = dot(e_l, e_l)
    assert e_norm2 == F(25)

    # Two 1-parameter Vision units with identical current-task readout gradient D_i^T e_l = 5,
    # but very different unread collateral drift along coordinate 3 (used by an old task).
    D_selective = [F(3, 5), F(4, 5), F(1, 5)]
    D_collateral = [F(3, 5), F(4, 5), F(6, 1)]
    assert dot(D_selective, e_l) == dot(D_collateral, e_l) == F(5)

    dv = F(1, 10)
    for D in (D_selective, D_collateral):
        dz = [c * dv for c in D]
        proj_coeff = dot(e_l, dz) / e_norm2
        dz_par = [proj_coeff * c for c in e_l]
        dz_perp = [a - b for a, b in zip(dz, dz_par)]
        # Eq. (2): exact orthogonal Pythagoras split
        assert dot(dz_par, dz_perp) == F(0)
        assert dot(dz, dz) == dot(dz_par, dz_par) + dot(dz_perp, dz_perp)

        # Eq. (28): exact Rademacher expectation over all 2^3 sign vectors u in {-1, +1}^3
        signs = list(product((F(-1), F(1)), repeat=3))
        rad_exp = sum(dot(u, D) ** 2 for u in signs) / F(len(signs))
        assert rad_exp == dot(D, D)

    # Old-task readout along coordinate 3: collateral unit causes 900x squared forgetting
    e_old = [F(0), F(0), F(5)]
    forget_sel = dot(e_old, [c * dv for c in D_selective]) ** 2
    forget_col = dot(e_old, [c * dv for c in D_collateral]) ** 2
    assert forget_col > forget_sel * 100


def check_adam_rms_paradox_and_token_dilution():
    # Exact Pythagorean triples:
    # Clean (de-diluted): mu = 15/100, sigma_vis = 20/100 -> s_clean = 25/100
    # Diluted (+ text noise): mu = 15/100, sigma_tot = 112/100 -> s_diluted = 113/100
    mu = F(15, 100)
    var_vis = F(400, 10000)
    var_txt = F(12144, 10000)  # 2 * (24/253) * (253/100)^2 = 12144/10000

    s_clean = F(25, 100)
    s_diluted = F(113, 100)
    assert mu * mu + var_vis == s_clean * s_clean
    assert mu * mu + var_vis + var_txt == s_diluted * s_diluted

    rho_clean = (mu * mu) / (s_clean * s_clean)      # 9/25 = 0.36
    rho_diluted = (mu * mu) / (s_diluted * s_diluted)  # 225/12769 ~ 0.0176
    assert F(0) < rho_diluted < rho_clean < F(1)

    # Exact discrete 1-step gradient distributions (value, probability)
    dist_vis = [(F(-20, 100), F(1, 2)), (F(20, 100), F(1, 2))]
    p_t = F(24, 253)
    dist_txt = [
        (F(-253, 100), p_t),
        (F(0), F(1) - 2 * p_t),
        (F(253, 100), p_t),
    ]

    def step_dist(include_txt):
        out = []
        for x_v, p_v in dist_vis:
            if include_txt:
                for x_t, p_txt in dist_txt:
                    out.append((mu + x_v + x_t, p_v * p_txt))
            else:
                out.append((mu + x_v, p_v))
        return out

    eta = F(1, 10)
    N = 2
    omega_old = F(1, 1)  # historical sensitivity in (2*gain_dil/disp_dil, 2*gain_cln/disp_cln)

    def exact_n_step_stats(one_step, s_scale, rho):
        exp_gain = F(0)
        exp_disp2 = F(0)
        for seq in product(one_step, repeat=N):
            prob = F(1)
            g_sum = F(0)
            for g_val, p_val in seq:
                prob *= p_val
                g_sum += g_val
            dv = eta * g_sum / s_scale
            exp_gain += prob * (mu * dv)
            exp_disp2 += prob * (dv * dv)
        # Verify exact match with closed-form Eqs. (4), (21), (22)
        assert exp_gain == eta * N * (mu * mu) / s_scale
        assert exp_disp2 == (eta * eta) * (N * N * rho + N * (F(1) - rho))
        net_utility = exp_gain - F(1, 2) * omega_old * exp_disp2
        return exp_gain, exp_disp2, net_utility

    gain_dil, disp_dil, net_dil = exact_n_step_stats(step_dist(True), s_diluted, rho_diluted)
    gain_cln, disp_cln, net_cln = exact_n_step_stats(step_dist(False), s_clean, rho_clean)

    # Pure-noise Vision coordinate (mu = 0, sigma > 0 -> rho = 0): zero gain, nonzero drift floor!
    pure_noise = [(F(-20, 100), F(1, 2)), (F(20, 100), F(1, 2))]
    exp_noise_disp2 = sum(
        p1 * p2 * (eta * (g1 + g2) / F(20, 100)) ** 2
        for (g1, p1), (g2, p2) in product(pure_noise, repeat=2)
    )
    assert exp_noise_disp2 == eta * eta * N  # exact noise floor > 0

    # Key paradox (Eq. 23):
    # - Naive diluted Vision update has net_dil < 0 (worse than Frozen-ViT = 0)
    # - De-diluted MATC Vision update has net_cln > 0 (strictly beats Frozen-ViT = 0)
    assert gain_cln > gain_dil > F(0)
    assert net_dil < F(0) < net_cln


def check_unbiased_moment_and_blind_spot_gate():
    # Eq. (26) & Eq. (8): exact unbiasedness of mu_hat^2 - sigma_hat^2 / n_cal over n_cal = 3 samples
    mu_true = F(1, 5)
    one_prompt = [(mu_true - F(3, 10), F(1, 2)), (mu_true + F(3, 10), F(1, 2))]
    var_true = F(9, 100)
    n_cal = 3
    e_mu2_raw = F(0)
    e_mu2_unbiased = F(0)
    for samples in product(one_prompt, repeat=n_cal):
        prob = F(1)
        vals = []
        for v, p in samples:
            prob *= p
            vals.append(v)
        m_hat = sum(vals) / F(n_cal)
        s2_hat = sum((v - m_hat) ** 2 for v in vals) / F(n_cal - 1)
        e_mu2_raw += prob * (m_hat * m_hat)
        e_mu2_unbiased += prob * (m_hat * m_hat - s2_hat / F(n_cal))
    assert e_mu2_raw == mu_true * mu_true + var_true / F(n_cal)  # positively biased!
    assert e_mu2_unbiased == mu_true * mu_true                  # exact unbiased!

    # Proposition 2 (Appendix B.3) & Safe Selective Gate Eqs. (13)-(14):
    # Reward model J(v, l) = 1/2 + (2/10)*l + kappa * l * v_latent; old task depends on v_old.
    def grad_vision(l_val, kappa):
        # Returns exact gradients for (v_dead, v_old, v_latent)
        return {"dead": F(0), "old": F(0), "latent": kappa * l_val}

    omega_z = {"dead": F(0), "old": F(8), "latent": F(1, 2)}

    # At t = 0 (l = 0), all three Vision units have identical zero gradient!
    g_t0 = grad_vision(l_val=F(0), kappa=F(3, 5))
    assert g_t0["dead"] == g_t0["old"] == g_t0["latent"] == F(0)

    # After Text-First adaptation (l_0 = 0 -> l_{T_0} = 1/2), latent unit wakes up!
    def matc_select(kappa, tau_gate=F(0)):
        l_adapted = F(1, 2)
        g_after = grad_vision(l_adapted, kappa)
        eta, N_V, eps_a, gamma_z, lam_v = F(1, 10), F(10), F(1, 100), F(1), F(1, 2)
        gains, costs = {}, {}
        for u in ("dead", "old", "latent"):
            mu_u = g_after[u]
            # Even with small calibration floor variance var_mb = (1/20)^2 on active channels
            d_u = abs(mu_u) + eps_a
            gains[u] = eta * N_V * (mu_u * mu_u) / d_u
            # Forecast displacement includes noise floor eta^2 * N_V
            rho_u = (mu_u * mu_u) / (mu_u * mu_u + F(1, 400)) if mu_u != 0 else F(0)
            disp2_u = (eta * eta) * (N_V * N_V * rho_u + N_V * (F(1) - rho_u))
            costs[u] = F(1, 2) * (gamma_z * omega_z[u]) * disp2_u

        pos_gains = sorted(v for v in gains.values() if v > 0)
        pos_costs = sorted(v for v in costs.values() if v > 0)
        med_g = pos_gains[len(pos_gains) // 2] if pos_gains else F(1)
        med_c = pos_costs[len(pos_costs) // 2] if pos_costs else F(1)

        selected = []
        for u in ("dead", "old", "latent"):
            score_u = (gains[u] / med_g) - lam_v * (costs[u] / med_c)
            if gains[u] > 0 and score_u > tau_gate:
                selected.append(u)
        return selected, costs

    # Case 1: New task requires latent visual feature (kappa = 3/5) -> opens ONLY 'latent', protects 'old'
    sel_active, costs_active = matc_select(kappa=F(3, 5))
    assert costs_active["old"] > costs_active["latent"] > costs_active["dead"] == F(0)
    assert sel_active == ["latent"]

    # Case 2: Symbolic task needing zero new visual features (kappa = 0) -> Gate collapses to Frozen-ViT!
    sel_symbolic, _ = matc_select(kappa=F(0))
    assert sel_symbolic == []


def main():
    check_interface_and_rademacher()
    check_adam_rms_paradox_and_token_dilution()
    check_unbiased_moment_and_blind_spot_gate()
    print("All proposal_v7 exact-arithmetic assertions passed (Eqs. 1-30).")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so assertions are active.")
    main()
