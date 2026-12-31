"""MATC Ticket Selector (Sections 4.2-4.4, Appendices C.1, C.3, D.1). CPU only.

Implements:
  * Prompt/microbatch calibration moments & bias-corrected squared mean (Eqs. 7, 8, 26):
        mu2_pos = max(0, mu_hat^2 - sigma_hat^2 / n_cal)
        v_hat   = mu2_pos + sigma_hat^2 / B
        d       = sqrt(v_hat) + eps_A
        Gain_g  = (eta * N / c_g) * sum_{k in g} (mu2_pos_k / d_k)             (Eq. 9)
  * Adam-momentum displacement forecast (Eq. 30):
        E(N)    = sum_{h=1}^N w_h(N)^2,   w_h(N) = sum_{n=h}^N (1-beta1)beta1^(n-h)/(1-beta1^n)
        Delta2  = eta^2 * [ N^2 * mu2_pos / d^2
                          + E(N) * (sigma_hat^2 / B) / d^2
                          + w_unc * N^2 * (sigma_hat^2 / n_cal) / d^2 ]
  * Dual historical interference cost (Eq. 12):
        Text:   Cost_j^L = (1 / 2 c_j) * sum_{k in j} Omega^pi_k * Delta2_k
        Vision: Cost_i^V = (1 / 2 c_i) * sum_{k in i} (Omega^pi_k + gamma_Z * Omega^Z_i) * Delta2_k
  * Intra-branch positive-median normalization (Eq. 13):
        Score_g = Gain_g / med_+(Gain) - lam * Cost_g / med_+(Cost)
  * Safe Selective Gate for Vision (Eq. 14):
        E_t^V = { i in F_t^V : Gain_i^V > 0  and  Score_i^V > tau_gate }
        Automatically collapses to S_t^V = empty (Frozen-ViT) if E_t^V is empty.
  * Constrained greedy selection under global budget K_{t,M} and per-module fair-share
    caps K_{t,M,ell} (Eq. 31), with optional merging of Text + Vision tickets into the
    joint ticket S_t^V U S_t^L and updated cumulative mask.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (REPO_ROOT, os.path.join(REPO_ROOT, "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch

from src.matc_utils import (
    ModuleUnitGroup,
    collect_shapes_from_path,
    discover_text_unit_groups,
    discover_vision_unit_groups,
    group_free_unit_mask,
    materialize_group_mask,
    merge_ticket_masks,
    reduce_channels_to_units,
    reduce_group_to_units,
    reduce_tensor_to_channels,
)

EPS = 1e-30


def adam_momentum_energy(n_steps: int, beta1: float = 0.9) -> float:
    """Exact momentum-weighted noise energy E(N) = sum_{h=1}^N w_h(N)^2 (Appendix C.3, Eq. 30).

    Uses the numerically stable backward recurrence:
        w_N(N) = (1 - beta1) / (1 - beta1^N)
        w_h(N) = (1 - beta1) / (1 - beta1^h) + beta1 * w_{h+1}(N)
    Reduces exactly to E(N) = N when beta1 == 0.0 and E(1) = 1 for all beta1 in [0, 1).
    """
    n = int(n_steps)
    if n <= 0:
        return 0.0
    if not (0.0 <= beta1 < 1.0):
        raise ValueError(f"beta1 must be in [0, 1), got {beta1}")
    if beta1 == 0.0:
        return float(n)
    if n == 1:
        return 1.0

    energy = 0.0
    w_next = 0.0
    one_minus_b = 1.0 - beta1
    for h in range(n, 0, -1):
        denom = 1.0 - (beta1 ** h)
        w_h = (one_minus_b / denom) + beta1 * w_next
        energy += w_h * w_h
        w_next = w_h
    return float(energy)


def compute_coord_gain_and_disp2(
    mean: torch.Tensor,
    m2: torch.Tensor,
    B: float,
    n_micro: int,
    n_steps: int,
    lr: float = 1e-5,
    beta1: float = 0.9,
    eps_a: float = 1e-12,
    mean_uncertainty_weight: float = 1.0,
    bias_correct: bool = True,
    plug_in_v: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-coordinate (gain_coord, disp2_coord, rho_coord) from Eqs. (7)-(9), (26), (30)."""
    g = mean.float()
    s2_raw = m2.float()
    g2_hat = g * g
    var_raw = (s2_raw - g2_hat).clamp_min(0.0)

    if bias_correct and n_micro > 1:
        var_mb = var_raw * (float(n_micro) / float(n_micro - 1))
        mu2_pos = (g2_hat - var_mb / float(n_micro)).clamp_min(0.0)
    else:
        var_mb = var_raw
        mu2_pos = g2_hat

    var_step = var_mb / max(float(B), 1.0)
    v_hat = (g2_hat + var_step) if plug_in_v else (mu2_pos + var_step)
    d = torch.sqrt(v_hat.clamp_min(0.0)) + float(eps_a)
    d2 = d * d

    N = float(n_steps)
    eta = float(lr)
    E_N = adam_momentum_energy(n_steps, beta1=beta1)

    gain_coord = (eta * N) * (mu2_pos / d)
    term_signal = (N * N) * (mu2_pos / d2)
    term_step_noise = E_N * (var_step / d2)
    if mean_uncertainty_weight > 0.0 and n_micro > 0:
        var_mean = var_mb / float(n_micro)
        term_mean_unc = float(mean_uncertainty_weight) * (N * N) * (var_mean / d2)
    else:
        term_mean_unc = 0.0

    disp2_coord = (eta * eta) * (term_signal + term_step_noise + term_mean_unc)
    rho_coord = (mu2_pos / (mu2_pos + var_step + EPS)).clamp(0.0, 1.0)
    return gain_coord, disp2_coord, rho_coord


def _safe_load_pt(path: Optional[str], key: Optional[str] = None) -> Any:
    if not path or path == "none" or not os.path.exists(path):
        return None
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if key is not None:
        return obj.get(key) if isinstance(obj, dict) else None
    return obj


def _compute_branch_omega_pi_mean(
    omega_pi: Optional[Dict[str, torch.Tensor]],
    groups: List[ModuleUnitGroup],
) -> float:
    if not omega_pi:
        return 0.0
    tot, cnt = 0.0, 0
    for grp in groups:
        for spec in grp.tensors:
            if spec.name in omega_pi:
                t = omega_pi[spec.name].float()
                tot += float(t.double().sum().item())
                cnt += t.numel()
    return tot / max(cnt, 1)


def _compute_omega_z_mean(
    omega_z: Optional[Dict[str, torch.Tensor]],
    groups: List[ModuleUnitGroup],
) -> float:
    if not omega_z:
        return 0.0
    tot, cnt = 0.0, 0
    for grp in groups:
        if grp.group_id in omega_z:
            t = omega_z[grp.group_id].float()
            epc = float(grp.elems_per_channel)
            tot += float(t.double().sum().item()) * epc
            cnt += t.numel() * int(grp.elems_per_channel)
    return tot / max(cnt, 1)


def _unit_omega_z_channel_vec(
    omega_z: Optional[Dict[str, torch.Tensor]],
    grp: ModuleUnitGroup,
    scale: float,
) -> Optional[torch.Tensor]:
    if not omega_z or grp.group_id not in omega_z:
        return None
    vec = omega_z[grp.group_id].float().view(grp.num_channels)
    return vec * scale


def select_matc_branch_ticket(
    branch: str,
    calib: Optional[Dict[str, Any]],
    param_shapes: Dict[str, Tuple[int, ...]],
    n_steps: int,
    density: float,
    lam: float = 1.0,
    gamma_z: float = 1.0,
    tau_gate: float = 0.0,
    lr: float = 1e-5,
    beta1: float = 0.9,
    eps_a: float = 1e-12,
    mean_uncertainty_weight: float = 1.0,
    bias_correct: bool = True,
    normalize_risk_terms: bool = True,
    bundle_size: int = 1,
    task_id: int = 1,
    total_tasks: int = 5,
    freeze_mode: str = "disjoint",
    cap_mode: str = "fair_share",
    mode: str = "matc",
    text_strict_positive_gain: bool = False,
    require_reward_contrast: bool = True,
    prev_cumulative: Optional[Dict[str, torch.Tensor]] = None,
    omega_pi: Optional[Dict[str, torch.Tensor]] = None,
    omega_z: Optional[Dict[str, torch.Tensor]] = None,
    seed: int = 42,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Run MATC selection for one branch ('text' or 'vision') and return (ticket_masks, summary).

    This pure-Python/PyTorch function is directly callable from both CLI (`main()`) and tests.
    """
    if branch not in ("text", "vision"):
        raise ValueError(f"branch must be 'text' or 'vision', got {branch!r}")
    if freeze_mode not in ("disjoint", "reusable"):
        raise ValueError(f"freeze_mode must be 'disjoint' or 'reusable', got {freeze_mode!r}")
    if cap_mode not in ("fair_share", "per_group", "none"):
        raise ValueError(f"cap_mode must be 'fair_share', 'per_group', or 'none', got {cap_mode!r}")
    if mode not in ("matc", "gain_only", "risk_only", "random"):
        raise ValueError(f"mode must be 'matc', 'gain_only', 'risk_only', or 'random', got {mode!r}")

    t0 = time.time()
    gen = torch.Generator().manual_seed(int(seed) + 1000 * int(task_id) + (77 if branch == "vision" else 13))

    groups = (
        discover_vision_unit_groups(param_shapes, bundle_size=bundle_size)
        if branch == "vision"
        else discover_text_unit_groups(param_shapes, bundle_size=bundle_size)
    )
    if not groups:
        raise RuntimeError(f"[matc_select] No eligible {branch} unit groups discovered.")

    effective_prev = prev_cumulative if freeze_mode == "disjoint" else None
    rem_tasks = max(int(total_tasks) - int(task_id) + 1, 1)

    # Check reward contrast guard (Appendix D.1)
    n_contrast = None if calib is None else calib.get("n_contrast_micro", None)
    contrast_failed = (
        require_reward_contrast
        and mode in ("matc", "gain_only")
        and n_contrast is not None
        and int(n_contrast) == 0
    )

    # Scale alignment between Omega^pi and Omega^Z on Vision (Appendix C.2)
    pi_scale = 1.0
    z_scale = 1.0
    if normalize_risk_terms:
        if omega_pi is not None:
            m_pi = _compute_branch_omega_pi_mean(omega_pi, groups)
            pi_scale = (1.0 / m_pi) if m_pi > 1e-38 else 0.0
        if branch == "vision" and omega_z is not None:
            m_z = _compute_omega_z_mean(omega_z, groups)
            z_scale = (1.0 / m_z) if m_z > 1e-38 else 0.0

    use_pi = omega_pi is not None and pi_scale > 0.0 and mode in ("matc", "risk_only")
    use_z = (
        branch == "vision"
        and omega_z is not None
        and z_scale > 0.0
        and float(gamma_z) > 0.0
        and mode in ("matc", "risk_only")
    )

    mean_dict = calib["mean"] if calib is not None else None
    m2_dict = calib["m2"] if calib is not None else None
    B = float(calib["B"]) if calib is not None else 1.0
    n_micro = int(calib.get("n_micro", 0)) if calib is not None else 0

    # ---------- Pass 1: compute per-unit Gain, Cost, rho, free mask, and param counts ----------
    group_gains: List[torch.Tensor] = []
    group_costs: List[torch.Tensor] = []
    group_rhos: List[torch.Tensor] = []
    group_frees: List[torch.Tensor] = []
    group_counts: List[torch.Tensor] = []

    total_branch_params = 0
    total_free_params = 0

    for grp in groups:
        c_u = grp.unit_param_counts()  # int64 (num_units,)
        c_u_f = c_u.float().clamp_min(1.0)
        free_u = group_free_unit_mask(effective_prev, grp)
        total_branch_params += int(c_u.sum().item())
        total_free_params += int(c_u[free_u].sum().item())

        if mode == "random" or mean_dict is None or m2_dict is None:
            gain_u = torch.zeros(grp.num_units, dtype=torch.float32)
            cost_u = torch.zeros(grp.num_units, dtype=torch.float32)
            rho_u = torch.zeros(grp.num_units, dtype=torch.float32)
        else:
            gain_map: Dict[str, torch.Tensor] = {}
            cost_map: Dict[str, torch.Tensor] = {}
            rho_map: Dict[str, torch.Tensor] = {}

            oz_ch = _unit_omega_z_channel_vec(omega_z, grp, z_scale) if use_z else None

            for spec in grp.tensors:
                if spec.name not in mean_dict or spec.name not in m2_dict:
                    continue
                g_c, d2_c, r_c = compute_coord_gain_and_disp2(
                    mean=mean_dict[spec.name],
                    m2=m2_dict[spec.name],
                    B=B,
                    n_micro=n_micro,
                    n_steps=n_steps,
                    lr=lr,
                    beta1=beta1,
                    eps_a=eps_a,
                    mean_uncertainty_weight=mean_uncertainty_weight,
                    bias_correct=bias_correct,
                )
                gain_map[spec.name] = g_c
                rho_map[spec.name] = r_c

                # Combine Omega^pi + gamma_Z * Omega^Z at coordinate level (Eq. 12)
                sens = torch.zeros_like(d2_c)
                if use_pi and omega_pi is not None and spec.name in omega_pi:
                    sens = sens + omega_pi[spec.name].float().view(spec.shape) * pi_scale
                if oz_ch is not None:
                    if len(spec.shape) == 1:
                        sens = sens + float(gamma_z) * oz_ch
                    elif spec.axis == 0:
                        sens = sens + float(gamma_z) * oz_ch.unsqueeze(1)
                    else:
                        sens = sens + float(gamma_z) * oz_ch.unsqueeze(0)
                cost_map[spec.name] = 0.5 * sens * d2_c

            gain_u = reduce_group_to_units(gain_map, grp) / c_u_f
            cost_u = reduce_group_to_units(cost_map, grp) / c_u_f
            rho_u = reduce_group_to_units(rho_map, grp) / c_u_f

        group_gains.append(gain_u)
        group_costs.append(cost_u)
        group_rhos.append(rho_u)
        group_frees.append(free_u)
        group_counts.append(c_u)

    # ---------- Pass 2: intra-branch positive-median normalization (Eq. 13) ----------
    all_free_gains = torch.cat([g[f] for g, f in zip(group_gains, group_frees)]) if groups else torch.empty(0)
    all_free_costs = torch.cat([c[f] for c, f in zip(group_costs, group_frees)]) if groups else torch.empty(0)

    pos_gains = all_free_gains[all_free_gains > 0.0]
    pos_costs = all_free_costs[all_free_costs > 0.0]
    med_gain = float(pos_gains.median().item()) if pos_gains.numel() > 0 else 1.0
    med_cost = float(pos_costs.median().item()) if pos_costs.numel() > 0 else 1.0
    has_cost = pos_costs.numel() > 0

    eff_lam = float(lam) if mode == "matc" else (1.0 if mode == "risk_only" else 0.0)

    group_scores: List[torch.Tensor] = []
    for gi, (gain_u, cost_u, grp) in enumerate(zip(group_gains, group_costs, groups)):
        if mode == "random":
            sc = torch.rand(grp.num_units, generator=gen)
        elif mode == "risk_only":
            sc = -(cost_u / med_cost) if has_cost else torch.rand(grp.num_units, generator=gen)
        else:
            g_tilde = gain_u / med_gain
            c_tilde = (cost_u / med_cost) if has_cost else torch.zeros_like(cost_u)
            sc = g_tilde - eff_lam * c_tilde
        group_scores.append(sc)

    # ---------- Pass 3: Safe Selective Gate (Eq. 14) & Constrained Greedy Allocation (Eq. 31) ----------
    K_global_params = int(round(float(density) * total_branch_params))
    # Per-group unit caps K_{t, M, ell}
    group_unit_caps: List[int] = []
    for grp, free_u in zip(groups, group_frees):
        n_free_u = int(free_u.sum().item())
        if cap_mode == "fair_share":
            cap_u = math.ceil(n_free_u / rem_tasks) if n_free_u > 0 else 0
        elif cap_mode == "per_group":
            cap_u = min(int(round(float(density) * grp.num_units)), n_free_u)
        else:
            cap_u = n_free_u
        group_unit_caps.append(cap_u)

    selected_unit_masks = [torch.zeros(grp.num_units, dtype=torch.bool) for grp in groups]
    n_gate_eligible_units = 0
    used_params = 0
    used_group_units = [0] * len(groups)

    if not contrast_failed and K_global_params > 0:
        # Vectorized candidate filtering across all groups (fast even for 800k+ LLM units)
        prim_scores, prim_gidx, prim_uidx, prim_cnt = [], [], [], []
        fall_scores, fall_gidx, fall_uidx, fall_cnt = [], [], [], []

        for gi, (grp, gain_u, sc_u, free_u, c_u) in enumerate(
            zip(groups, group_gains, group_scores, group_frees, group_counts)
        ):
            if branch == "vision":
                if mode in ("random", "risk_only"):
                    p_mask = free_u
                else:
                    # Safe Selective Gate (Eq. 14): Gain_i^V > 0 AND Score_i^V > tau_gate
                    p_mask = free_u & (gain_u > 0.0) & (sc_u > float(tau_gate))
                f_mask = torch.zeros_like(free_u)
            else:
                if mode in ("random", "risk_only"):
                    p_mask = free_u
                    f_mask = torch.zeros_like(free_u)
                else:
                    p_mask = free_u & (gain_u > 0.0)
                    f_mask = (free_u & ~p_mask) if not text_strict_positive_gain else torch.zeros_like(free_u)

            p_idx = p_mask.nonzero(as_tuple=True)[0]
            if p_idx.numel() > 0:
                prim_scores.append(sc_u[p_idx])
                prim_gidx.append(torch.full_like(p_idx, gi))
                prim_uidx.append(p_idx)
                prim_cnt.append(c_u[p_idx])

            f_idx = f_mask.nonzero(as_tuple=True)[0]
            if f_idx.numel() > 0:
                fall_scores.append(sc_u[f_idx])
                fall_gidx.append(torch.full_like(f_idx, gi))
                fall_uidx.append(f_idx)
                fall_cnt.append(c_u[f_idx])

        n_gate_eligible_units = sum(int(t.numel()) for t in prim_uidx)

        def _consume_tensors(s_list, g_list, u_list, c_list) -> None:
            nonlocal used_params
            if not s_list:
                return
            all_s = torch.cat(s_list)
            all_g = torch.cat(g_list)
            all_u = torch.cat(u_list)
            all_c = torch.cat(c_list)
            min_c = int(all_c.min().item())
            order = torch.argsort(all_s, descending=True, stable=True)
            g_arr = all_g[order].tolist()
            u_arr = all_u[order].tolist()
            c_arr = all_c[order].tolist()
            for gi_i, ui_i, c_val in zip(g_arr, u_arr, c_arr):
                if used_params + min_c > K_global_params:
                    break
                if used_params + c_val > K_global_params:
                    continue
                if used_group_units[gi_i] + 1 > group_unit_caps[gi_i]:
                    continue
                selected_unit_masks[gi_i][ui_i] = True
                used_group_units[gi_i] += 1
                used_params += c_val

        _consume_tensors(prim_scores, prim_gidx, prim_uidx, prim_cnt)
        if branch == "text" and fall_scores and used_params < K_global_params:
            _consume_tensors(fall_scores, fall_gidx, fall_uidx, fall_cnt)

    # ---------- Pass 4: materialize per-parameter BoolTensor masks & diagnostics ----------
    ticket_masks: Dict[str, torch.Tensor] = {}
    sel_gain_sum = 0.0
    sel_cost_sum = 0.0
    sel_rho_sum = 0.0
    sel_units = 0
    free_units_total = 0
    free_pos_gain_units = 0
    free_gain_mean_x_sel = 0.0
    free_cost_mean_x_sel = 0.0
    per_group_stats: Dict[str, Dict[str, Any]] = {}
    per_module_kind: Dict[str, List[int]] = {}

    for gi, (grp, u_mask, gain_u, cost_u, rho_u, free_u, c_u) in enumerate(
        zip(groups, selected_unit_masks, group_gains, group_costs, group_rhos, group_frees, group_counts)
    ):
        param_masks = materialize_group_mask(u_mask, grp)
        if effective_prev is not None:
            for pname, pmask in param_masks.items():
                if pname in effective_prev:
                    prev_m = effective_prev[pname].bool().view(pmask.shape)
                    assert not bool((pmask & prev_m).any()), f"MATC ticket overlapped frozen coords in {pname}"
        ticket_masks.update(param_masks)

        n_sel_g = int(u_mask.sum().item())
        n_free_g = int(free_u.sum().item())
        sel_units += n_sel_g
        free_units_total += n_free_g
        free_pos_gain_units += int((free_u & (gain_u > 0.0)).sum().item())

        if n_sel_g > 0:
            sel_gain_sum += float(gain_u[u_mask].sum().item())
            sel_cost_sum += float(cost_u[u_mask].sum().item())
            sel_rho_sum += float(rho_u[u_mask].sum().item())
        if n_free_g > 0:
            free_gain_mean_x_sel += float(gain_u[free_u].mean().item()) * n_sel_g
            free_cost_mean_x_sel += float(cost_u[free_u].mean().item()) * n_sel_g

        sel_params_g = int(c_u[u_mask].sum().item())
        tot_params_g = int(c_u.sum().item())
        per_group_stats[grp.group_id] = {
            "selected_units": n_sel_g,
            "total_units": grp.num_units,
            "free_units": n_free_g,
            "selected_frac": n_sel_g / max(grp.num_units, 1),
            "selected_params": sel_params_g,
        }
        pm = per_module_kind.setdefault(grp.module_kind, [0, 0])
        pm[0] += sel_params_g
        pm[1] += tot_params_g

    total_units = sum(g.num_units for g in groups)
    summary = {
        "branch": branch,
        "task_id": int(task_id),
        "total_tasks": int(total_tasks),
        "mode": mode,
        "freeze_mode": freeze_mode,
        "cap_mode": cap_mode,
        "bundle_size": int(bundle_size),
        "n_steps": int(n_steps),
        "lr": float(lr),
        "beta1": float(beta1),
        "momentum_energy_E_N": adam_momentum_energy(n_steps, beta1=beta1),
        "density_cap": float(density),
        "lam": float(lam),
        "gamma_z": float(gamma_z) if branch == "vision" else 0.0,
        "tau_gate": float(tau_gate) if branch == "vision" else None,
        "B": B,
        "n_micro": n_micro,
        "n_contrast_micro": n_contrast,
        "contrast_failed": bool(contrast_failed),
        "use_omega_pi": bool(use_pi),
        "use_omega_z": bool(use_z),
        "med_gain": med_gain,
        "med_cost": med_cost if has_cost else 0.0,
        "total_branch_params": total_branch_params,
        "total_free_params": total_free_params,
        "budget_params": K_global_params,
        "selected_params": used_params,
        "selected_param_frac": used_params / max(total_branch_params, 1),
        "selected_units": sel_units,
        "total_units": total_units,
        "free_units": free_units_total,
        "free_pos_gain_units": free_pos_gain_units,
        "gate_eligible_units": n_gate_eligible_units,
        "gate_collapsed_to_frozen": bool(branch == "vision" and sel_units == 0),
        "mean_rho_selected": (sel_rho_sum / sel_units) if sel_units > 0 else 0.0,
        "gain_ratio_vs_random": (sel_gain_sum / max(free_gain_mean_x_sel, EPS)) if sel_units > 0 else 0.0,
        "cost_ratio_vs_random": (
            (sel_cost_sum / max(free_cost_mean_x_sel, EPS)) if (sel_units > 0 and has_cost) else None
        ),
        "per_module_kind_frac": {k: v[0] / max(v[1], 1) for k, v in per_module_kind.items()},
        "per_group": per_group_stats,
        "seconds": time.time() - t0,
    }
    return ticket_masks, summary


def main() -> None:
    ap = argparse.ArgumentParser(description="MATC modality-aware ticket selector (Eqs. 7-14, 26, 30, 31).")
    ap.add_argument("--branch", choices=["text", "vision"], required=True)
    ap.add_argument("--calib", default=None, help="Calibration stats .pt from MATCCalibGRPOTrainer")
    ap.add_argument("--shapes_from", default=None, help="Model dir or .pt file (needed for --mode random)")
    ap.add_argument("--prev_cummask", default=None, help="Previous task cumulative mask .pt")
    ap.add_argument("--prev_fisher", default=None, help="Cumulative behavioral Fisher omega_pi_{t-1}.pt")
    ap.add_argument("--prev_omega_z", default=None, help="Cumulative visual Jacobian energy omega_z_{t-1}.pt")
    ap.add_argument("--merge_with_ticket", default=None,
                    help="Optional existing ticket .pt (e.g. Text ticket S_t^L) to merge into joint ticket S_t^V U S_t^L")
    ap.add_argument("--out_ticket", required=True, help="Output ticket .pt path")
    ap.add_argument("--out_cummask", default=None, help="Optional output cumulative mask .pt path")
    ap.add_argument("--out_json", default=None, help="Optional output diagnostics JSON path")
    ap.add_argument("--task_id", type=int, required=True)
    ap.add_argument("--total_tasks", type=int, default=5)
    ap.add_argument("--n_steps", type=int, required=True, help="Forecast horizon N (N_T for Text, N_V for Vision)")
    ap.add_argument("--density", type=float, default=0.10, help="Global param budget fraction for this branch")
    ap.add_argument("--lam", type=float, default=1.0, help="Risk weight lambda_L or lambda_V (Eq. 13)")
    ap.add_argument("--gamma_z", type=float, default=1.0, help="Visual Jacobian weight gamma_Z (Eq. 12)")
    ap.add_argument("--tau_gate", type=float, default=0.0, help="Safe Selective Gate threshold tau_gate (Eq. 14)")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--eps_a", type=float, default=1e-12)
    ap.add_argument("--mean_uncertainty_weight", type=float, default=1.0)
    ap.add_argument("--bundle_size", type=int, default=1, help="Channel bundle size B_ch (Appendix A.2)")
    ap.add_argument("--freeze_mode", choices=["disjoint", "reusable"], default="disjoint")
    ap.add_argument("--cap_mode", choices=["fair_share", "per_group", "none"], default="fair_share")
    ap.add_argument("--mode", choices=["matc", "gain_only", "risk_only", "random"], default="matc")
    ap.add_argument("--no_bias_correction", action="store_true")
    ap.add_argument("--no_normalize_risk_terms", action="store_true")
    ap.add_argument("--text_strict_positive_gain", action="store_true")
    ap.add_argument("--no_require_reward_contrast", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    calib = _safe_load_pt(args.calib)
    if calib is None:
        if args.mode != "random":
            raise SystemExit(f"--calib {args.calib} not found (required for mode={args.mode})")
        if not args.shapes_from:
            raise SystemExit("--shapes_from is required when --calib is omitted")
        param_shapes = collect_shapes_from_path(args.shapes_from, branch=args.branch)
    else:
        param_shapes = {k: tuple(v.shape) for k, v in calib["mean"].items()}

    prev_cum = _safe_load_pt(args.prev_cummask, "cumulative") or {}
    omega_pi = _safe_load_pt(args.prev_fisher, "omega")
    omega_z = _safe_load_pt(args.prev_omega_z, "omega_z")

    branch_ticket, summary = select_matc_branch_ticket(
        branch=args.branch,
        calib=calib,
        param_shapes=param_shapes,
        n_steps=args.n_steps,
        density=args.density,
        lam=args.lam,
        gamma_z=args.gamma_z,
        tau_gate=args.tau_gate,
        lr=args.lr,
        beta1=args.beta1,
        eps_a=args.eps_a,
        mean_uncertainty_weight=args.mean_uncertainty_weight,
        bias_correct=not args.no_bias_correction,
        normalize_risk_terms=not args.no_normalize_risk_terms,
        bundle_size=args.bundle_size,
        task_id=args.task_id,
        total_tasks=args.total_tasks,
        freeze_mode=args.freeze_mode,
        cap_mode=args.cap_mode,
        mode=args.mode,
        text_strict_positive_gain=args.text_strict_positive_gain,
        require_reward_contrast=not args.no_require_reward_contrast,
        prev_cumulative=prev_cum,
        omega_pi=omega_pi,
        omega_z=omega_z,
        seed=args.seed,
    )

    # Optionally merge with an existing ticket (e.g. Text ticket S_t^L -> joint ticket S_t^V U S_t^L)
    final_ticket = branch_ticket
    if args.merge_with_ticket:
        other = _safe_load_pt(args.merge_with_ticket, "ticket")
        if other is None:
            raise SystemExit(f"--merge_with_ticket {args.merge_with_ticket} not found or invalid")
        final_ticket = merge_ticket_masks(other, branch_ticket)
        summary["merged_with"] = args.merge_with_ticket
        summary["joint_active_params"] = sum(int(m.sum().item()) for m in final_ticket.values())

    os.makedirs(os.path.dirname(os.path.abspath(args.out_ticket)), exist_ok=True)
    torch.save({"ticket": final_ticket, "meta": summary}, args.out_ticket)

    if args.out_cummask:
        updated_cum = merge_ticket_masks(prev_cum, final_ticket)
        os.makedirs(os.path.dirname(os.path.abspath(args.out_cummask)), exist_ok=True)
        torch.save({"cumulative": updated_cum, "meta": summary}, args.out_cummask)

    out_json = args.out_json or os.path.splitext(args.out_ticket)[0] + ".json"
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    # Print compact console summary (omit per_group map for readability)
    compact = {k: v for k, v in summary.items() if k != "per_group"}
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
