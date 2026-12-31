"""Tests for Rademacher visual sensitivity Omega^Z (Eqs. 11, 27-29) and MATC ticket selection (Eqs. 7-14, 30-31)."""
from __future__ import annotations

import math
import pytest
import torch

from conftest import make_tiny_qwen2_5_vl, make_tiny_qwen3_vl
from src.compute_visual_sensitivity import compute_visual_sensitivity_from_batches
from src.matc_select import (
    adam_momentum_energy,
    compute_coord_gain_and_disp2,
    select_matc_branch_ticket,
)
from src.matc_utils import (
    collect_shapes_from_model,
    discover_vision_unit_groups,
    get_visual_module,
    reduce_tensor_to_channels,
)
from src.matc_visual import (
    compute_image_token_splits,
    extract_visual_tensors,
    normalize_visual_features,
)


def _exact_brute_force_omega_z(model: torch.nn.Module, pv: torch.Tensor, thw: torch.Tensor):
    """Exact ground-truth per-channel ||D_tilde_q(I)||_F^2 / e_ch by differentiating every output coord."""
    visual = get_visual_module(model)
    vis_shapes = collect_shapes_from_model(model, branch="vision")
    groups = discover_vision_unit_groups(vis_shapes, bundle_size=1)
    eligible = {s.name for g in groups for s in g.tensors}
    params = dict(model.named_parameters())
    for n, p in params.items():
        p.requires_grad_(n in eligible)

    merge_size = int(getattr(visual, "spatial_merge_size", 1))
    accum = {g.group_id: torch.zeros(g.num_channels, dtype=torch.float64) for g in groups}

    vis_out = visual(pv, grid_thw=thw)
    pooler, deepstack = extract_visual_tensors(vis_out)
    splits = compute_image_token_splits(thw, merge_size, pooler.shape[0])
    branches = normalize_visual_features(pooler, deepstack, splits, delta_z=1e-6)
    flat_vec = torch.cat([b.reshape(-1) for b in branches], dim=0)

    # Differentiate every single output scalar to obtain the exact Frobenius norm squared
    n_out = flat_vec.numel()
    for idx in range(n_out):
        for n in eligible:
            params[n].grad = None
        flat_vec[idx].backward(retain_graph=(idx < n_out - 1))
        for g in groups:
            ch_sq = torch.zeros(g.num_channels, dtype=torch.float64)
            for spec in g.tensors:
                gr = params[spec.name].grad
                if gr is not None:
                    ch_sq += reduce_tensor_to_channels(gr.detach().float().pow(2), spec).double()
            accum[g.group_id] += ch_sq

    n_imgs = int(thw.shape[0])
    return {
        g.group_id: (accum[g.group_id] / (float(n_imgs) * float(g.elems_per_channel))).float()
        for g in groups
    }


@pytest.mark.parametrize("builder", [make_tiny_qwen3_vl, make_tiny_qwen2_5_vl])
def test_rademacher_omega_z_matches_exact_jacobian_frobenius_norm(builder):
    model = builder(seed=5)
    # Shrink image to 2x2 patches -> 1 merged token so brute-force exact Jacobian runs in < 1s
    vcfg = model.config.vision_config
    patch_dim = 3 * int(vcfg.temporal_patch_size) * int(vcfg.patch_size) ** 2
    torch.manual_seed(99)
    pv = torch.randn(4, patch_dim)
    thw = torch.tensor([[1, 2, 2]], dtype=torch.long)

    # Verify Eq. (27) unit Frobenius scale per image
    visual = get_visual_module(model)
    with torch.no_grad():
        pool, ds = extract_visual_tensors(visual(pv, grid_thw=thw))
        norm_b = normalize_visual_features(pool, ds, [1], delta_z=1e-6)
        total_norm2 = sum(float((b * b).sum().item()) for b in norm_b)
        assert abs(total_norm2 - 1.0) < 1e-4

    # Exact brute-force vs. Hutchinson-Rademacher estimator (K_rad = 64 probes)
    exact = _exact_brute_force_omega_z(model, pv, thw)
    prev_req = {n: p.requires_grad for n, p in model.named_parameters()}
    est, meta = compute_visual_sensitivity_from_batches(
        model=model,
        image_batches=[(pv, thw)],
        num_rademacher=64,
        delta_z=1e-6,
        seed=42,
        log_every=0,
    )
    # Verify requires_grad state is cleanly restored
    for n, p in model.named_parameters():
        assert p.requires_grad == prev_req[n]

    assert meta["n_images"] == 1
    assert set(est.keys()) == set(exact.keys())
    for gid in exact:
        e_vec = exact[gid]
        r_vec = est[gid]
        assert float(e_vec.sum().item()) > 0.0
        # Global block mean within 15% and channel-level Pearson correlation > 0.94
        rel_err_mean = abs(float(r_vec.mean().item()) - float(e_vec.mean().item())) / float(e_vec.mean().item())
        assert rel_err_mean < 0.15, f"{gid}: mean rel_err={rel_err_mean:.3f}"
        ec = e_vec - e_vec.mean()
        rc = r_vec - r_vec.mean()
        corr = float((ec * rc).sum().item() / (ec.norm().item() * rc.norm().item() + 1e-12))
        assert corr > 0.94, f"{gid}: corr={corr:.3f}"


def test_rademacher_omega_z_multi_image_batch_unbiased():
    """Verify batched Rademacher (2 images/batch) also matches exact per-image average."""
    model = make_tiny_qwen3_vl(seed=6)
    vcfg = model.config.vision_config
    patch_dim = 3 * int(vcfg.temporal_patch_size) * int(vcfg.patch_size) ** 2
    torch.manual_seed(123)
    pv1 = torch.randn(4, patch_dim)
    pv2 = torch.randn(4, patch_dim)
    thw1 = torch.tensor([[1, 2, 2]], dtype=torch.long)

    ex1 = _exact_brute_force_omega_z(model, pv1, thw1)
    ex2 = _exact_brute_force_omega_z(model, pv2, thw1)
    ex_avg = {k: 0.5 * (ex1[k] + ex2[k]) for k in ex1}

    pv_both = torch.cat([pv1, pv2], dim=0)
    thw_both = torch.tensor([[1, 2, 2], [1, 2, 2]], dtype=torch.long)
    est, meta = compute_visual_sensitivity_from_batches(
        model=model,
        image_batches=[(pv_both, thw_both)],
        num_rademacher=64,
        delta_z=1e-6,
        seed=7,
        log_every=0,
    )
    assert meta["n_images"] == 2
    for gid in ex_avg:
        rel_err = abs(float(est[gid].mean().item()) - float(ex_avg[gid].mean().item())) / float(ex_avg[gid].mean().item())
        assert rel_err < 0.20, f"{gid}: multi-image batch rel_err={rel_err:.3f}"


@pytest.mark.parametrize("n_steps", [1, 2, 5, 16, 50])
@pytest.mark.parametrize("beta1", [0.0, 0.5, 0.9, 0.99])
def test_adam_momentum_energy_matches_bruteforce_double_sum(n_steps, beta1):
    got = adam_momentum_energy(n_steps, beta1=beta1)
    # Direct O(N^2) definition from Appendix C.3 Eq. (30)
    expected = 0.0
    for h in range(1, n_steps + 1):
        w_h = 0.0
        for n in range(h, n_steps + 1):
            w_h += ((1.0 - beta1) * (beta1 ** (n - h))) / (1.0 - (beta1 ** n))
        expected += w_h * w_h
    assert abs(got - expected) < 1e-11
    if beta1 == 0.0:
        assert abs(got - float(n_steps)) < 1e-12
    if n_steps == 1:
        assert abs(got - 1.0) < 1e-12


def test_coord_gain_and_disp2_noise_floor_and_unbiased_gain():
    # Pure noise coordinate: mean_hat = 0, m2 = 0.04, n_micro = 16, B = 4, beta1 = 0
    mean = torch.tensor([0.0, 0.2])
    m2 = torch.tensor([0.04, 0.04 + 0.04])  # coord 0: pure noise; coord 1: signal mu=0.2 + var=0.04
    gain, disp2, rho = compute_coord_gain_and_disp2(
        mean=mean,
        m2=m2,
        B=4.0,
        n_micro=16,
        n_steps=20,
        lr=1e-3,
        beta1=0.0,
        eps_a=0.0,
        mean_uncertainty_weight=0.0,
        bias_correct=True,
    )
    # Coord 0 (pure noise): Gain == 0, rho == 0, disp2 == exact Adam noise floor eta^2 * N!
    assert float(gain[0].item()) == 0.0
    assert float(rho[0].item()) == 0.0
    assert abs(float(disp2[0].item()) - (1e-3 ** 2) * 20.0) < 1e-11
    # Coord 1 (true signal): Gain > 0, rho > 0, disp2 > eta^2 * N
    assert float(gain[1].item()) > 0.0
    assert float(rho[1].item()) > 0.5
    assert float(disp2[1].item()) > float(disp2[0].item())


def test_matc_vision_selection_dual_risk_and_safe_selective_gate():
    model = make_tiny_qwen3_vl(seed=11)
    vis_shapes = collect_shapes_from_model(model, branch="vision")
    groups = discover_vision_unit_groups(vis_shapes, bundle_size=1)

    # Construct synthetic Vision calibration stats on block 0 (48 channels) & block 1 (48 channels):
    # - Channel 0..3 in block 0: HIGH true signal, LOW Omega^Z -> selective! Should be chosen first.
    # - Channel 4..7 in block 0: SAME true signal, HUGE Omega^Z -> collateral risk! Should be rejected/ranked low.
    # - Channel 8..47 in block 0 & all block 1: PURE NOISE (mu=0, var>0) -> Gain=0 -> blocked by Safe Gate!
    mean_d = {n: torch.zeros(s) for n, s in vis_shapes.items()}
    m2_d = {n: torch.full(s, 0.01) for n, s in vis_shapes.items()}  # pure noise everywhere

    for spec in groups[0].tensors:
        m = mean_d[spec.name]
        v2 = m2_d[spec.name]
        for ch in range(8):
            if spec.name.endswith(".bias"):
                m[ch] = 0.20
                v2[ch] = 0.20 ** 2 + 0.001
            elif spec.axis == 0:
                m[ch, :] = 0.20
                v2[ch, :] = 0.20 ** 2 + 0.001
            else:
                m[:, ch] = 0.20
                v2[:, ch] = 0.20 ** 2 + 0.001

    calib = {"mean": mean_d, "m2": m2_d, "B": 4, "n_micro": 16, "n_contrast_micro": 16}
    omega_z = {
        "visual.blocks.0.mlp": torch.cat([
            torch.full((4,), 0.1),   # channels 0..3: safe/selective
            torch.full((4,), 50.0),  # channels 4..7: dangerous collateral drift
            torch.full((40,), 1.0),
        ]),
        "visual.blocks.1.mlp": torch.ones(48),
    }

    # Select with budget up to 10% (9 channels), tau_gate = 0.0 -> ONLY safe channels 0..3 pass!
    tk_vis, summary = select_matc_branch_ticket(
        branch="vision",
        calib=calib,
        param_shapes=vis_shapes,
        n_steps=100,
        density=0.10,
        lam=1.0,
        gamma_z=1.0,
        tau_gate=0.0,
        omega_z=omega_z,
        cap_mode="none",
    )
    assert not summary["gate_collapsed_to_frozen"]
    assert summary["selected_units"] == 4
    selected_ch = tk_vis["model.visual.blocks.0.mlp.linear_fc1.bias"].nonzero(as_tuple=True)[0].tolist()
    assert selected_ch == [0, 1, 2, 3], f"Expected selective channels [0,1,2,3], got {selected_ch}"
    assert not bool(tk_vis["model.visual.blocks.1.mlp.linear_fc1.bias"].any())

    # --- Safe Selective Gate Auto-Collapse Test 1: pure noise everywhere -> Frozen-ViT! ---
    pure_noise_calib = {
        "mean": {n: torch.zeros(s) for n, s in vis_shapes.items()},
        "m2": {n: torch.full(s, 0.05) for n, s in vis_shapes.items()},
        "B": 4,
        "n_micro": 16,
        "n_contrast_micro": 16,
    }
    tk_empty, sum_empty = select_matc_branch_ticket(
        branch="vision",
        calib=pure_noise_calib,
        param_shapes=vis_shapes,
        n_steps=100,
        density=0.10,
        lam=1.0,
        gamma_z=1.0,
        tau_gate=0.0,
        omega_z=omega_z,
    )
    assert sum_empty["gate_collapsed_to_frozen"] is True
    assert sum_empty["selected_units"] == 0
    assert sum(int(m.sum().item()) for m in tk_empty.values()) == 0

    # --- Safe Selective Gate Auto-Collapse Test 2: zero reward contrast -> Frozen-ViT! ---
    no_contrast_calib = {**calib, "n_contrast_micro": 0}
    tk_nc, sum_nc = select_matc_branch_ticket(
        branch="vision",
        calib=no_contrast_calib,
        param_shapes=vis_shapes,
        n_steps=100,
        density=0.10,
        omega_z=omega_z,
        require_reward_contrast=True,
    )
    assert sum_nc["contrast_failed"] is True
    assert sum_nc["gate_collapsed_to_frozen"] is True
    assert sum_nc["selected_units"] == 0


def test_disjoint_vs_reusable_and_fair_share_caps_across_tasks():
    model = make_tiny_qwen3_vl(seed=13)
    txt_shapes = collect_shapes_from_model(model, branch="text")

    mean_d = {n: torch.full(s, 0.15) for n, s in txt_shapes.items()}
    m2_d = {n: torch.full(s, 0.15 ** 2 + 0.001) for n, s in txt_shapes.items()}
    calib = {"mean": mean_d, "m2": m2_d, "B": 4, "n_micro": 16, "n_contrast_micro": 16}

    # Task 1 of 5 with fair_share cap (each module capped at ceil(free / 5) = 20%)
    tk1, sum1 = select_matc_branch_ticket(
        branch="text",
        calib=calib,
        param_shapes=txt_shapes,
        n_steps=100,
        density=0.15,
        task_id=1,
        total_tasks=5,
        freeze_mode="disjoint",
        cap_mode="fair_share",
    )
    assert sum1["selected_params"] <= sum1["budget_params"]
    for gid, gstat in sum1["per_group"].items():
        assert gstat["selected_units"] <= math.ceil(gstat["total_units"] / 5)

    # Task 2 of 5 in disjoint mode -> ZERO overlap with Task 1!
    tk2, sum2 = select_matc_branch_ticket(
        branch="text",
        calib=calib,
        param_shapes=txt_shapes,
        n_steps=100,
        density=0.15,
        task_id=2,
        total_tasks=5,
        freeze_mode="disjoint",
        cap_mode="fair_share",
        prev_cumulative=tk1,
    )
    for k in tk1:
        assert not bool((tk1[k] & tk2[k]).any()), f"Overlap in disjoint mode for {k}"

    # Task 2 in reusable mode -> allows overlap when same channels dominate
    tk2_reuse, _ = select_matc_branch_ticket(
        branch="text",
        calib=calib,
        param_shapes=txt_shapes,
        n_steps=100,
        density=0.15,
        task_id=2,
        total_tasks=5,
        freeze_mode="reusable",
        cap_mode="fair_share",
        prev_cumulative=tk1,
    )
    total_overlap = sum(int((tk1[k] & tk2_reuse[k]).sum().item()) for k in tk1)
    assert total_overlap > 0
