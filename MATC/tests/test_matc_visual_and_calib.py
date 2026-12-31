"""Tests for MATC visual signal de-dilution (Eqs. 5-6, 25) and MATCCalibGRPOTrainer."""
from __future__ import annotations

import copy
import torch
import pytest

from conftest import (
    DummyAccelerator,
    DummyGRPOArgs,
    make_qwen_vl_batch,
    make_tiny_qwen2_5_vl,
    make_tiny_qwen3_vl,
)
from src.matc_utils import collect_shapes_from_model, get_visual_module
from src.matc_visual import (
    SpatialMeanVisualHook,
    compute_per_token_logps,
    compute_visual_sensitivity_delta,
    compute_visual_token_weights,
    compute_weighted_rlvr_loss,
    extract_multimodal_kwargs,
    extract_visual_tensors,
    normalize_visual_features,
    rebuild_visual_output,
    spatial_flatten_tokens,
)
from src.trainer.matc_calib_trainer import MATCCalibGRPOTrainer


def test_spatial_mean_hook_flattens_pooler_and_deepstack_multi_resolution():
    model = make_tiny_qwen3_vl(seed=2)
    visual = get_visual_module(model)

    # Two images with DIFFERENT resolutions: 4x4 (4 merged tokens) and 4x6 (6 merged tokens)
    patch_dim = 3 * 2 * 4 * 4
    pv = torch.randn(16 + 24, patch_dim)
    thw = torch.tensor([[1, 4, 4], [1, 4, 6]], dtype=torch.long)

    with torch.no_grad():
        orig = visual(pv, grid_thw=thw)
        orig_pool, orig_ds = extract_visual_tensors(orig)
        assert orig_pool.shape[0] == 10
        assert len(orig_ds) == 2

        with SpatialMeanVisualHook(visual) as hook:
            flat = visual(pv, grid_thw=thw)
            assert hook.invoked_count == 1
        flat_pool, flat_ds = extract_visual_tensors(flat)

    assert type(flat) is type(orig)
    assert flat_pool.shape == orig_pool.shape
    assert len(flat_ds) == len(orig_ds)

    # Image 1 (tokens 0:4) and Image 2 (tokens 4:10) each equal their exact spatial mean
    assert torch.allclose(flat_pool[:4], orig_pool[:4].mean(dim=0, keepdim=True).expand(4, -1), atol=1e-6)
    assert torch.allclose(flat_pool[4:], orig_pool[4:].mean(dim=0, keepdim=True).expand(6, -1), atol=1e-6)
    for o_ds, f_ds in zip(orig_ds, flat_ds):
        assert torch.allclose(f_ds[:4], o_ds[:4].mean(dim=0, keepdim=True).expand(4, -1), atol=1e-6)
        assert torch.allclose(f_ds[4:], o_ds[4:].mean(dim=0, keepdim=True).expand(6, -1), atol=1e-6)

    # Also verify tuple (transformers 4.57.x) and plain tensor (Qwen2-VL) rebuild round-trip
    tup_orig = (orig_pool, orig_ds)
    tup_new = rebuild_visual_output(tup_orig, flat_pool, flat_ds)
    assert isinstance(tup_new, tuple) and torch.equal(tup_new[0], flat_pool)
    ten_new = rebuild_visual_output(orig_pool, flat_pool, [])
    assert torch.is_tensor(ten_new) and torch.equal(ten_new, flat_pool)


def test_visual_sensitivity_delta_textured_vs_uniform_and_text_only():
    model = make_tiny_qwen3_vl(seed=3)
    model.eval()

    # Textured image -> spatial flattening changes visual tokens -> delta > 0
    batch_tex = make_qwen_vl_batch(model, batch_size=2, uniform_image=False, seed=10)
    inp_ids = torch.cat([batch_tex["prompt_ids"], batch_tex["completion_ids"]], dim=1)
    att_mask = torch.cat([batch_tex["prompt_mask"], batch_tex["completion_mask"]], dim=1)
    mm = extract_multimodal_kwargs(batch_tex)
    with torch.no_grad():
        logps = compute_per_token_logps(model, inp_ids, att_mask, batch_tex["completion_ids"], 1.0, mm)
        delta_tex = compute_visual_sensitivity_delta(model, inp_ids, att_mask, batch_tex["completion_ids"], logps, 1.0, mm)
    assert float(delta_tex.max().item()) > 1e-4

    # Uniform image (every patch identical) still differs slightly across positions due to
    # Qwen3-VL 2D pos_embed + RoPE, so its delta must be much smaller than a textured image.
    batch_uni = make_qwen_vl_batch(model, batch_size=2, uniform_image=True, seed=10)
    mm_uni = extract_multimodal_kwargs(batch_uni)
    with torch.no_grad():
        logps_u = compute_per_token_logps(model, inp_ids, att_mask, batch_uni["completion_ids"], 1.0, mm_uni)
        delta_uni = compute_visual_sensitivity_delta(model, inp_ids, att_mask, batch_uni["completion_ids"], logps_u, 1.0, mm_uni)
    assert float(delta_tex.mean().item()) > float(delta_uni.mean().item()) * 5.0

    # Single merged visual token (2x2 patches / 2x2 merge = 1 token): Z_bar_v(I) == Z_v(I) identically -> delta == 0!
    batch_1tok = make_qwen_vl_batch(model, batch_size=2, grid_h=2, grid_w=2, uniform_image=False, seed=10)
    inp_1 = torch.cat([batch_1tok["prompt_ids"], batch_1tok["completion_ids"]], dim=1)
    att_1 = torch.cat([batch_1tok["prompt_mask"], batch_1tok["completion_mask"]], dim=1)
    mm_1 = extract_multimodal_kwargs(batch_1tok)
    with torch.no_grad():
        logps_1 = compute_per_token_logps(model, inp_1, att_1, batch_1tok["completion_ids"], 1.0, mm_1)
        delta_1 = compute_visual_sensitivity_delta(model, inp_1, att_1, batch_1tok["completion_ids"], logps_1, 1.0, mm_1)
    assert float(delta_1.max().item()) < 1e-6

    # Text-only batch (no pixel_values) -> exact zero delta without crashing
    delta_txt = compute_visual_sensitivity_delta(model, inp_ids, att_mask, batch_tex["completion_ids"], logps, 1.0, {})
    assert torch.equal(delta_txt, torch.zeros_like(logps))


def test_compute_visual_token_weights_eq25_invariants():
    # Two prompt groups, G=2 completions per prompt, T=4 tokens (with padding)
    delta = torch.tensor(
        [
            [0.0, 2.0, 100.0, 99.0],  # prompt 0, comp 0 (pos 2 clipped to delta_max=5, pos 3 padded)
            [0.0, 3.0, 0.0, 0.0],     # prompt 0, comp 1
            [0.0, 0.0, 0.0, 0.0],     # prompt 1, comp 0 (purely non-visual!)
            [0.0, 0.0, 0.0, 0.0],     # prompt 1, comp 1
        ],
        dtype=torch.float32,
    )
    mask = torch.tensor(
        [
            [1, 1, 1, 0],
            [1, 1, 0, 0],
            [1, 1, 1, 1],
            [1, 1, 0, 0],
        ],
        dtype=torch.long,
    )
    w = compute_visual_token_weights(delta, mask, delta_max=5.0, eps_w=0.0, eps_0=1e-12, group_size=2)

    # Padding positions are strictly zero
    assert float(w[mask == 0].abs().max().item()) == 0.0
    # Prompt 0 valid tokens: Z_0 = 5, clipped delta sum = 2 + 5 + 3 = 10 -> mean weight over valid tokens == 1.0
    w_p0 = w[:2][mask[:2] == 1]
    assert abs(float(w_p0.mean().item()) - 1.0) < 1e-6
    # Non-visual tokens in prompt 0 (delta=0) have exact zero weight when eps_w=0
    assert float(w[0, 0].item()) == 0.0 and float(w[1, 0].item()) == 0.0
    # Prompt 1 has zero visual sensitivity -> all weights equal eps_w = 0.0
    assert torch.equal(w[2:], torch.zeros_like(w[2:]))

    # With floor eps_w = 0.1, prompt 1 gets exact 0.1 on valid tokens, 0 on padding
    w_fl = compute_visual_token_weights(delta, mask, delta_max=5.0, eps_w=0.1, eps_0=1e-12, group_size=2)
    assert torch.allclose(w_fl[2:][mask[2:] == 1], torch.full((6,), 0.1))
    assert abs(float(w_fl[:2][mask[:2] == 1].mean().item()) - 1.0) < 1e-6


@pytest.mark.parametrize("imp_level", ["sequence", "token"])
@pytest.mark.parametrize("beta", [0.0, 0.05])
def test_weighted_rlvr_loss_zero_weight_blocks_nonvisual_token_gradients(imp_level, beta):
    # Verify Eq. (6): tokens with w_vis == 0 contribute EXACT ZERO gradient even in GSPO ("sequence")!
    logps = torch.randn((2, 5), requires_grad=True)
    old_logps = logps.detach().clone()
    ref_logps = (logps.detach() - 0.1).clone()
    mask = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 0, 0]], dtype=torch.long)
    adv = torch.tensor([1.0, -1.0])

    # Only token index 1 in seq 0 and index 2 in seq 1 are visual; all others have w_vis = 0
    w_vis = torch.tensor([[0.0, 4.0, 0.0, 0.0, 0.0], [0.0, 0.0, 3.0, 0.0, 0.0]])

    loss = compute_weighted_rlvr_loss(
        per_token_logps=logps,
        old_per_token_logps=old_logps,
        completion_mask=mask,
        advantages=adv,
        token_weights=w_vis,
        ref_per_token_logps=ref_logps,
        importance_sampling_level=imp_level,
        loss_type="grpo",
        beta=beta,
    )
    loss.backward()
    g = logps.grad
    assert g is not None
    # Visual tokens have non-zero gradients
    assert abs(float(g[0, 1].item())) > 1e-4
    assert abs(float(g[1, 2].item())) > 1e-4
    # EVERY non-visual and padding token has EXACT ZERO gradient!
    non_vis_mask = w_vis == 0.0
    assert float(g[non_vis_mask].abs().max().item()) == 0.0


@pytest.mark.parametrize("imp_level", ["sequence", "token"])
def test_matc_calib_trainer_vision_and_text_with_gradient_checkpointing(tmp_path, imp_level):
    """Critical end-to-end calibration check on real Qwen3-VL with non-reentrant gradient checkpointing."""
    model = make_tiny_qwen3_vl(seed=7)
    # Enable non-reentrant gradient checkpointing + input require grads (exact train_grpo.py setup!)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    init_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    args = DummyGRPOArgs(
        learning_rate=0.0,
        weight_decay=0.0,
        gradient_accumulation_steps=2,
        max_steps=2,
        num_generations=2,
        importance_sampling_level=imp_level,
    )

    # --- 1) Vision branch calibration (token de-diluted) ---
    vis_out = str(tmp_path / f"calib_vis_{imp_level}.pt")
    trainer_v = MATCCalibGRPOTrainer(
        calib_stats_out=vis_out,
        calib_branch="vision",
        visual_dedilute=True,
        delta_max=5.0,
        weight_floor=0.0,
        model=model,
        args=args,
        accelerator=DummyAccelerator(),
    )

    for step in range(3):
        batch = make_qwen_vl_batch(model, batch_size=2, seed=100 + step)
        loss = trainer_v._compute_loss(model, batch)
        trainer_v._n_micro += 1
        loss.backward()
        # Because calibration hook returns zeros, optimizer grads on all ViT params are exact 0
        for name, p in model.named_parameters():
            if p.requires_grad and p.grad is not None:
                assert float(p.grad.abs().max().item()) == 0.0

    payload_v = trainer_v.save_calibration_stats()
    trainer_v.remove_hooks()

    assert payload_v["branch"] == "vision"
    assert payload_v["visual_dedilute"] is True
    assert payload_v["n_micro"] == 3
    assert payload_v["n_contrast_micro"] == 3
    assert payload_v["visual_delta_mean"] > 0.0
    assert payload_v["visual_active_token_frac"] > 0.0

    # Verify ALL ViT MLP tensors (including block 0 behind frozen patch_embed!) received non-zero stats in fp32
    vis_expected = set(collect_shapes_from_model(model, branch="vision"))
    assert set(payload_v["mean"].keys()) == vis_expected
    for name, m_t in payload_v["mean"].items():
        assert m_t.dtype == torch.float32
        assert payload_v["m2"][name].dtype == torch.float32
        assert float(payload_v["m2"][name].max().item()) > 0.0, f"Zero grad through checkpointed block for {name}!"

    # Model weights remain bit-identical after calibration
    for k, v in model.state_dict().items():
        assert torch.equal(v, init_sd[k]), f"Weight {k} changed during Vision calibration!"

    # --- 2) Text branch calibration (full-sequence) ---
    txt_out = str(tmp_path / f"calib_txt_{imp_level}.pt")
    trainer_t = MATCCalibGRPOTrainer(
        calib_stats_out=txt_out,
        calib_branch="text",
        model=model,
        args=args,
        accelerator=DummyAccelerator(),
    )
    for step in range(3):
        batch = make_qwen_vl_batch(model, batch_size=2, seed=200 + step)
        inp_ids = torch.cat([batch["prompt_ids"], batch["completion_ids"]], dim=1)
        att_mask = torch.cat([batch["prompt_mask"], batch["completion_mask"]], dim=1)
        mm = extract_multimodal_kwargs(batch)
        logps = compute_per_token_logps(model, inp_ids, att_mask, batch["completion_ids"], 1.0, mm)
        loss = compute_weighted_rlvr_loss(
            per_token_logps=logps,
            old_per_token_logps=logps.detach(),
            completion_mask=batch["completion_mask"],
            advantages=batch["advantages"],
            token_weights=None,
            importance_sampling_level=imp_level,
        )
        trainer_t._record_contrast(batch)
        trainer_t._n_micro += 1
        loss.backward()

    payload_t = trainer_t.save_calibration_stats()
    trainer_t.remove_hooks()

    txt_expected = set(collect_shapes_from_model(model, branch="text"))
    assert set(payload_t["mean"].keys()) == txt_expected
    for name in txt_expected:
        assert float(payload_t["m2"][name].float().max().item()) > 0.0
    for k, v in model.state_dict().items():
        assert torch.equal(v, init_sd[k]), f"Weight {k} changed during Text calibration!"
