"""Unit tests for MATC parameter eligibility, structured unit discovery, and mask algebra."""
from __future__ import annotations

import pytest
import torch

from conftest import make_tiny_qwen2_5_vl, make_tiny_qwen2_vl, make_tiny_qwen3_vl
from src.matc_utils import (
    canon_param_name,
    collect_shapes_from_model,
    discover_text_unit_groups,
    discover_vision_unit_groups,
    get_visual_module,
    group_free_unit_mask,
    is_matc_eligible,
    is_text_eligible,
    is_vision_mlp_param,
    materialize_group_mask,
    merge_ticket_masks,
    reduce_group_to_units,
    ticket_has_vision_params,
)


@pytest.mark.parametrize(
    "builder,expected_vis_tensors_per_block,expected_vis_channels",
    [
        (make_tiny_qwen3_vl, 3, 48),   # linear_fc1.weight, linear_fc1.bias, linear_fc2.weight
        (make_tiny_qwen2_5_vl, 5, 48), # gate_proj.w/b, up_proj.w/b, down_proj.w
        (make_tiny_qwen2_vl, 3, 64),   # fc1.weight, fc1.bias, fc2.weight (embed_dim=32 * mlp_ratio=2)
    ],
)
def test_vision_and_text_unit_discovery_across_architectures(
    builder, expected_vis_tensors_per_block, expected_vis_channels
):
    model = builder(seed=0)
    assert get_visual_module(model) is not None

    vis_shapes = collect_shapes_from_model(model, branch="vision")
    txt_shapes = collect_shapes_from_model(model, branch="text")
    both_shapes = collect_shapes_from_model(model, branch="both")

    assert set(vis_shapes).isdisjoint(set(txt_shapes))
    assert set(both_shapes) == set(vis_shapes) | set(txt_shapes)

    # Strictly excluded components must never enter Vision or Text pools
    for name, p in model.named_parameters():
        shp = tuple(p.shape)
        if any(
            bad in name
            for bad in (
                "patch_embed",
                "pos_embed",
                "merger",
                "deepstack",
                "embed_tokens",
                "lm_head",
                "norm",
                "visual.blocks.0.attn",
                "linear_fc2.bias",
                "down_proj.bias",
                "fc2.bias",
            )
        ):
            assert not is_vision_mlp_param(name, shp), f"Unexpectedly included in Vision pool: {name}"
            assert not is_text_eligible(name, shp), f"Unexpectedly included in Text pool: {name}"
            assert not is_matc_eligible(name, shp, branch="both")

    vis_groups = discover_vision_unit_groups(vis_shapes, bundle_size=1)
    assert len(vis_groups) == 2
    for blk, grp in enumerate(vis_groups):
        assert grp.group_id == f"visual.blocks.{blk}.mlp"
        assert grp.branch == "vision"
        assert grp.num_channels == expected_vis_channels
        assert grp.num_units == expected_vis_channels
        assert len(grp.tensors) == expected_vis_tensors_per_block
        # Sum of unit_param_counts equals exact total scalar elements across all group tensors
        total_elems = sum(torch.Size(t.shape).numel() for t in grp.tensors)
        assert int(grp.unit_param_counts().sum().item()) == total_elems

    txt_groups = discover_text_unit_groups(txt_shapes, bundle_size=1)
    # 2 layers x (q, k, v, o + 1 paired SwiGLU mlp) = 10 groups
    assert len(txt_groups) == 10
    mlp_groups = [g for g in txt_groups if g.module_kind == "mlp"]
    assert len(mlp_groups) == 2
    for mg in mlp_groups:
        assert len(mg.tensors) == 3  # gate_proj, up_proj, down_proj paired by channel
        assert mg.num_channels == 64
        total_elems = sum(torch.Size(t.shape).numel() for t in mg.tensors)
        assert int(mg.unit_param_counts().sum().item()) == total_elems


@pytest.mark.parametrize("bundle_size", [1, 4, 5])
def test_bundling_reduction_materialization_and_free_mask_roundtrip(bundle_size):
    model = make_tiny_qwen3_vl(seed=1)
    vis_shapes = collect_shapes_from_model(model, branch="vision")
    groups = discover_vision_unit_groups(vis_shapes, bundle_size=bundle_size)
    grp = groups[0]  # 48 channels -> 48, 12, or 10 bundles (trailing bundle size 3 for B=5)

    # Exact param count conservation even with partial trailing bundle
    total_elems = sum(torch.Size(t.shape).numel() for t in grp.tensors)
    c_u = grp.unit_param_counts()
    assert int(c_u.sum().item()) == total_elems
    if bundle_size == 5:
        assert grp.num_units == 10
        assert int(c_u[-1].item()) == 3 * grp.elems_per_channel

    # Reduction of all-ones tensor equals exact unit_param_counts
    ones_map = {t.name: torch.ones(t.shape, dtype=torch.float32) for t in grp.tensors}
    reduced = reduce_group_to_units(ones_map, grp)
    assert torch.equal(reduced.long(), c_u)

    # Materialize selected bundles -> verify exact coords active & exact free_mask recovery
    u_mask = torch.zeros(grp.num_units, dtype=torch.bool)
    u_mask[0] = True
    u_mask[-1] = True
    param_masks = materialize_group_mask(u_mask, grp)

    active_coords = sum(int(m.sum().item()) for m in param_masks.values())
    expected_coords = int(c_u[0].item() + c_u[-1].item())
    assert active_coords == expected_coords
    assert ticket_has_vision_params(param_masks)

    # Verify structural consistency across fc1.weight (axis=0), fc1.bias (1D), fc2.weight (axis=1)
    fc1_w = param_masks["model.visual.blocks.0.mlp.linear_fc1.weight"]
    fc1_b = param_masks["model.visual.blocks.0.mlp.linear_fc1.bias"]
    fc2_w = param_masks["model.visual.blocks.0.mlp.linear_fc2.weight"]
    assert torch.equal(fc1_w.all(dim=1), fc1_b)
    assert torch.equal(fc1_w.any(dim=1), fc1_b)
    assert torch.equal(fc2_w.all(dim=0), fc1_b)
    assert torch.equal(fc2_w.any(dim=0), fc1_b)

    # Round-trip free_mask recovery
    free_after = group_free_unit_mask(param_masks, grp)
    assert torch.equal(free_after, ~u_mask)


def test_merge_ticket_masks_and_canonical_names():
    a = {"t1": torch.tensor([True, False]), "t2": torch.tensor([False, False])}
    b = {"t1": torch.tensor([False, True]), "t3": torch.tensor([True])}
    m = merge_ticket_masks(a, b)
    assert torch.equal(m["t1"], torch.tensor([True, True]))
    assert torch.equal(m["t2"], torch.tensor([False, False]))
    assert torch.equal(m["t3"], torch.tensor([True]))

    assert canon_param_name("visual.blocks.0.mlp.linear_fc1.weight") == "model.visual.blocks.0.mlp.linear_fc1.weight"
    assert canon_param_name("model.layers.0.mlp.gate_proj.weight") == "model.language_model.layers.0.mlp.gate_proj.weight"
