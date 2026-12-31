"""Core allocation-unit discovery and parameter-mask utilities for MATC.

MATC (Modality-Aware Ticket Calibration) operates on asymmetric parameter units:
  * Vision branch (P_V): disjoint MLP channel units (or contiguous channel bundles
    of size B_ch) inside ViT blocks (`visual.blocks.<blk>.mlp.*`), grouping each
    channel's input projection row(s), per-channel bias(es), and output projection
    column together. Shared output biases, patch_embed, merger, deepstack mergers,
    attention, and norms are excluded from the Vision ticket pool.
  * Text branch (P_L): LLM decoder linear weights (`language_model.layers.<l>.*`),
    supporting both structured units (SwiGLU MLP channels + attention output rows,
    Appendix A.2) and coordinate-level units (for direct ablation vs. IAT-CL).

Supports Qwen3-VL (`linear_fc1`/`linear_fc2`), Qwen3-VL-MoE, Qwen2.5-VL
(`gate_proj`/`up_proj`/`down_proj`), and Qwen2-VL (`fc1`/`fc2`).
"""
from __future__ import annotations

import glob
import math
import os
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch

_VIS_MLP_RE = re.compile(
    r"^(?:model\.)?visual\.blocks\.(\d+)\.mlp\."
    r"(linear_fc1|linear_fc2|fc1|fc2|gate_proj|up_proj|down_proj)\.(weight|bias)$"
)
_LLM_LAYER_RE = re.compile(
    r"^(?:model\.)?(?:language_model\.)?layers\.(\d+)\.([^.]+)\.([^.]+)\.(weight|bias)$"
)


@dataclass(frozen=True)
class TensorSliceSpec:
    """One tensor participating in a structured module unit group."""

    name: str
    axis: int  # 0 = rows/channel-first, 1 = cols/channel-second
    shape: Tuple[int, ...]
    elems_per_channel: int


@dataclass(frozen=True)
class ModuleUnitGroup:
    """A module block whose channels form contiguous allocation units."""

    group_id: str       # e.g. "visual.blocks.0.mlp" or "language_model.layers.0.mlp"
    branch: str         # "vision" | "text"
    module_kind: str    # "vis_mlp" | "mlp" | "q_proj" | "k_proj" | "v_proj" | "o_proj" | ...
    layer_idx: int
    num_channels: int
    bundle_size: int
    tensors: Tuple[TensorSliceSpec, ...]

    @property
    def num_units(self) -> int:
        return math.ceil(self.num_channels / self.bundle_size)

    @property
    def elems_per_channel(self) -> int:
        return sum(t.elems_per_channel for t in self.tensors)

    def unit_channel_bounds(self, unit_idx: int) -> Tuple[int, int]:
        start = unit_idx * self.bundle_size
        end = min(start + self.bundle_size, self.num_channels)
        return start, end

    def unit_param_counts(self) -> torch.Tensor:
        """Exact number of scalar parameters c_i per unit, shape (num_units,)."""
        counts = []
        epc = self.elems_per_channel
        for u in range(self.num_units):
            s, e = self.unit_channel_bounds(u)
            counts.append((e - s) * epc)
        return torch.tensor(counts, dtype=torch.int64)


def canon_param_name(name: str) -> str:
    """Canonicalize HF/safetensors parameter names across Qwen-VL checkpoints."""
    k = name
    k = re.sub(r"^model\.layers\.", "model.language_model.layers.", k)
    k = re.sub(r"^model\.embed_tokens\.", "model.language_model.embed_tokens.", k)
    k = re.sub(r"^model\.norm\.", "model.language_model.norm.", k)
    k = re.sub(r"^visual\.", "model.visual.", k)
    return k


def param_shape(param: torch.nn.Parameter) -> Tuple[int, ...]:
    """Full shape of a parameter, also under DeepSpeed ZeRO-3 (`ds_shape`)."""
    shape = getattr(param, "ds_shape", None)
    return tuple(shape) if shape is not None else tuple(param.shape)


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    """Unwrap DDP / DeepSpeed / Accelerate wrappers to reach the HF model."""
    cur = model
    while hasattr(cur, "module"):
        cur = cur.module
    return cur


def get_visual_module(model: torch.nn.Module) -> Optional[torch.nn.Module]:
    """Locate the vision encoder module (`visual`) on Qwen2/2.5/3-VL models."""
    base = unwrap_model(model)
    # Prefer `base.model.visual` when present because Qwen3VLModel.forward invokes
    # `self.visual(...)` directly on `base.model`.
    inner = getattr(base, "model", None)
    if inner is not None and hasattr(inner, "visual") and isinstance(inner.visual, torch.nn.Module):
        return inner.visual
    if hasattr(base, "visual") and isinstance(base.visual, torch.nn.Module):
        return base.visual
    # Fallback for PEFT-wrapped models
    for candidate_attr in ("base_model", "model"):
        sub = getattr(base, candidate_attr, None)
        if sub is not None and sub is not base:
            found = get_visual_module(sub)
            if found is not None:
                return found
    return None


def is_text_eligible(name: str, shape: Sequence[int]) -> bool:
    """Eligible LLM decoder 2-D linear weights (matching IAT-CL & MATC Text pool)."""
    cn = canon_param_name(name)
    return (
        "language_model.layers." in cn
        and cn.endswith(".weight")
        and len(shape) == 2
    )


def is_vision_mlp_param(name: str, shape: Sequence[int]) -> bool:
    """Eligible ViT block MLP per-channel parameters (excluding shared out bias)."""
    m = _VIS_MLP_RE.match(name)
    if not m:
        return False
    proj, kind = m.group(2), m.group(3)
    # Output projection bias (linear_fc2.bias / fc2.bias / down_proj.bias) is shared
    # across all channels (shape (d_vis,)) and therefore is NOT a per-channel param.
    if proj in ("linear_fc2", "fc2", "down_proj"):
        return kind == "weight" and len(shape) == 2
    # Input / gate / up projections: 2-D weights (d_ff, d_vis) and optional 1-D biases (d_ff,)
    if kind == "weight":
        return len(shape) == 2
    if kind == "bias":
        return len(shape) == 1
    return False


def is_matc_eligible(name: str, shape: Sequence[int], branch: str = "both") -> bool:
    """Check whether a parameter belongs to MATC's Text, Vision, or combined pool."""
    if branch == "text":
        return is_text_eligible(name, shape)
    if branch == "vision":
        return is_vision_mlp_param(name, shape)
    if branch == "both":
        return is_text_eligible(name, shape) or is_vision_mlp_param(name, shape)
    raise ValueError(f"Unknown branch: {branch!r}. Expected 'text', 'vision', or 'both'.")


def discover_vision_unit_groups(
    param_shapes: Dict[str, Tuple[int, ...]],
    bundle_size: int = 1,
) -> List[ModuleUnitGroup]:
    """Group ViT MLP parameters by block into disjoint per-channel allocation units."""
    if bundle_size < 1:
        raise ValueError(f"bundle_size must be >= 1, got {bundle_size}")

    by_block: Dict[int, List[Tuple[str, str, str, Tuple[int, ...]]]] = {}
    for name, shape in param_shapes.items():
        if not is_vision_mlp_param(name, shape):
            continue
        m = _VIS_MLP_RE.match(name)
        assert m is not None
        blk = int(m.group(1))
        proj, kind = m.group(2), m.group(3)
        by_block.setdefault(blk, []).append((name, proj, kind, tuple(shape)))

    groups: List[ModuleUnitGroup] = []
    for blk in sorted(by_block.keys()):
        entries = sorted(by_block[blk], key=lambda x: x[0])
        specs: List[TensorSliceSpec] = []
        d_ff: Optional[int] = None
        for name, proj, kind, shape in entries:
            if proj in ("linear_fc2", "fc2", "down_proj"):
                axis = 1
                ch = shape[1]
                epc = shape[0]
            else:
                axis = 0
                ch = shape[0]
                epc = shape[1] if len(shape) == 2 else 1
            if d_ff is None:
                d_ff = ch
            elif ch != d_ff:
                raise ValueError(
                    f"Inconsistent channel count in visual.blocks.{blk}.mlp: "
                    f"{name} has {ch} along axis {axis}, expected {d_ff}"
                )
            specs.append(TensorSliceSpec(name=name, axis=axis, shape=shape, elems_per_channel=epc))

        assert d_ff is not None and specs
        groups.append(
            ModuleUnitGroup(
                group_id=f"visual.blocks.{blk}.mlp",
                branch="vision",
                module_kind="vis_mlp",
                layer_idx=blk,
                num_channels=d_ff,
                bundle_size=bundle_size,
                tensors=tuple(specs),
            )
        )
    return groups


def discover_text_unit_groups(
    param_shapes: Dict[str, Tuple[int, ...]],
    bundle_size: int = 1,
) -> List[ModuleUnitGroup]:
    """Group LLM decoder linear weights into structured units (Appendix A.2):

    * SwiGLU MLP blocks (`gate_proj`, `up_proj`, `down_proj`) are grouped by hidden
      channel `q` across all three matrices (`gate_proj` row, `up_proj` row, `down_proj` col).
    * Standard 2-layer MLPs (`fc1`, `fc2`) or MoE experts are grouped when paired, or
      otherwise treated as row-wise linear units.
    * Attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`) are grouped by output row.
    """
    if bundle_size < 1:
        raise ValueError(f"bundle_size must be >= 1, got {bundle_size}")

    mlp_by_layer: Dict[int, Dict[str, Tuple[str, Tuple[int, ...]]]] = {}
    other_linear: List[Tuple[int, str, str, Tuple[int, ...]]] = []

    for name, shape in sorted(param_shapes.items()):
        if not is_text_eligible(name, shape):
            continue
        cn = canon_param_name(name)
        m = _LLM_LAYER_RE.match(cn)
        if m:
            layer_idx = int(m.group(1))
            submod, proj = m.group(2), m.group(3)
            if submod == "mlp" and proj in ("gate_proj", "up_proj", "down_proj"):
                mlp_by_layer.setdefault(layer_idx, {})[proj] = (name, tuple(shape))
                continue
            other_linear.append((layer_idx, submod, proj, (name, tuple(shape))))
        else:
            # Generic fallback (e.g., MoE expert linear weights): output-row units
            other_linear.append((-1, "other", name.split(".")[-2], (name, tuple(shape))))

    groups: List[ModuleUnitGroup] = []

    # 1) Attention and other non-paired linear projections (output-row units)
    for layer_idx, submod, proj, (name, shape) in sorted(other_linear, key=lambda x: (x[0], x[1], x[2], x[3][0])):
        d_out, d_in = shape
        gid = f"language_model.layers.{layer_idx}.{submod}.{proj}" if layer_idx >= 0 else name
        groups.append(
            ModuleUnitGroup(
                group_id=gid,
                branch="text",
                module_kind=proj,
                layer_idx=layer_idx,
                num_channels=d_out,
                bundle_size=bundle_size,
                tensors=(TensorSliceSpec(name=name, axis=0, shape=shape, elems_per_channel=d_in),),
            )
        )

    # 2) Paired SwiGLU MLP channel units
    for layer_idx in sorted(mlp_by_layer.keys()):
        projs = mlp_by_layer[layer_idx]
        if {"gate_proj", "up_proj", "down_proj"}.issubset(projs.keys()):
            g_name, g_shp = projs["gate_proj"]
            u_name, u_shp = projs["up_proj"]
            d_name, d_shp = projs["down_proj"]
            d_ff = g_shp[0]
            if u_shp[0] != d_ff or d_shp[1] != d_ff:
                raise ValueError(
                    f"Mismatched SwiGLU dims in layer {layer_idx}: "
                    f"gate={g_shp}, up={u_shp}, down={d_shp}"
                )
            specs = (
                TensorSliceSpec(name=g_name, axis=0, shape=g_shp, elems_per_channel=g_shp[1]),
                TensorSliceSpec(name=u_name, axis=0, shape=u_shp, elems_per_channel=u_shp[1]),
                TensorSliceSpec(name=d_name, axis=1, shape=d_shp, elems_per_channel=d_shp[0]),
            )
            groups.append(
                ModuleUnitGroup(
                    group_id=f"language_model.layers.{layer_idx}.mlp",
                    branch="text",
                    module_kind="mlp",
                    layer_idx=layer_idx,
                    num_channels=d_ff,
                    bundle_size=bundle_size,
                    tensors=specs,
                )
            )
        else:
            # Partial MLP tensors: fall back to row-wise units per tensor
            for proj, (name, shape) in sorted(projs.items()):
                groups.append(
                    ModuleUnitGroup(
                        group_id=f"language_model.layers.{layer_idx}.mlp.{proj}",
                        branch="text",
                        module_kind=proj,
                        layer_idx=layer_idx,
                        num_channels=shape[0],
                        bundle_size=bundle_size,
                        tensors=(TensorSliceSpec(name=name, axis=0, shape=shape, elems_per_channel=shape[1]),),
                    )
                )

    groups.sort(key=lambda g: (g.layer_idx, g.group_id))
    return groups


def reduce_tensor_to_channels(tensor: torch.Tensor, spec: TensorSliceSpec) -> torch.Tensor:
    """Sum a per-coordinate tensor along non-channel dimensions -> shape (num_channels,)."""
    t = tensor.float().view(spec.shape)
    if t.ndim == 1:
        return t
    if spec.axis == 0:
        return t.sum(dim=1)
    if spec.axis == 1:
        return t.sum(dim=0)
    raise ValueError(f"Unsupported channel axis {spec.axis} for shape {spec.shape}")


def reduce_channels_to_units(channel_vals: torch.Tensor, bundle_size: int) -> torch.Tensor:
    """Sum per-channel values into contiguous bundles of size `bundle_size`."""
    if bundle_size == 1:
        return channel_vals
    n = channel_vals.numel()
    n_full = (n // bundle_size) * bundle_size
    parts = []
    if n_full > 0:
        parts.append(channel_vals[:n_full].view(-1, bundle_size).sum(dim=1))
    if n_full < n:
        parts.append(channel_vals[n_full:].sum().unsqueeze(0))
    return torch.cat(parts, dim=0)


def reduce_group_to_units(
    tensor_map: Dict[str, torch.Tensor],
    group: ModuleUnitGroup,
) -> torch.Tensor:
    """Aggregate a dict of per-coordinate tensors into per-unit sums for `group`."""
    ch_sum = torch.zeros(group.num_channels, dtype=torch.float32)
    for spec in group.tensors:
        if spec.name in tensor_map:
            ch_sum = ch_sum + reduce_tensor_to_channels(tensor_map[spec.name], spec)
    return reduce_channels_to_units(ch_sum, group.bundle_size)


def group_free_unit_mask(
    prev_cumulative: Optional[Dict[str, torch.Tensor]],
    group: ModuleUnitGroup,
) -> torch.Tensor:
    """Boolean mask of shape (group.num_units,): True iff all coords in unit are free."""
    if not prev_cumulative:
        return torch.ones(group.num_units, dtype=torch.bool)
    used_ch = torch.zeros(group.num_channels, dtype=torch.bool)
    for spec in group.tensors:
        if spec.name not in prev_cumulative:
            continue
        m = prev_cumulative[spec.name].bool().view(spec.shape)
        if m.ndim == 1:
            used_ch |= m
        elif spec.axis == 0:
            used_ch |= m.any(dim=1)
        else:
            used_ch |= m.any(dim=0)
    if group.bundle_size == 1:
        return ~used_ch
    free_u = []
    for u in range(group.num_units):
        s, e = group.unit_channel_bounds(u)
        free_u.append(not bool(used_ch[s:e].any()))
    return torch.tensor(free_u, dtype=torch.bool)


def materialize_group_mask(
    unit_mask: torch.Tensor,
    group: ModuleUnitGroup,
) -> Dict[str, torch.Tensor]:
    """Expand a boolean unit mask (num_units,) into exact per-parameter BoolTensors."""
    unit_mask = unit_mask.bool().view(-1)
    if unit_mask.numel() != group.num_units:
        raise ValueError(
            f"unit_mask length {unit_mask.numel()} != {group.num_units} for {group.group_id}"
        )
    if group.bundle_size == 1:
        ch_mask = unit_mask
    else:
        ch_mask = torch.zeros(group.num_channels, dtype=torch.bool)
        for u in range(group.num_units):
            if bool(unit_mask[u]):
                s, e = group.unit_channel_bounds(u)
                ch_mask[s:e] = True

    out: Dict[str, torch.Tensor] = {}
    for spec in group.tensors:
        if len(spec.shape) == 1:
            out[spec.name] = ch_mask.clone()
        elif spec.axis == 0:
            out[spec.name] = ch_mask.unsqueeze(1).expand(spec.shape).clone()
        elif spec.axis == 1:
            out[spec.name] = ch_mask.unsqueeze(0).expand(spec.shape).clone()
        else:
            raise ValueError(f"Unsupported axis {spec.axis}")
    return out


def merge_ticket_masks(
    *tickets: Optional[Dict[str, torch.Tensor]],
) -> Dict[str, torch.Tensor]:
    """Union multiple `{param_name: BoolTensor}` ticket dicts into one combined ticket."""
    merged: Dict[str, torch.Tensor] = {}
    for tk in tickets:
        if not tk:
            continue
        for k, v in tk.items():
            vb = v.bool().contiguous()
            if k in merged:
                if merged[k].shape != vb.shape:
                    raise ValueError(f"Shape mismatch merging ticket for {k}: {merged[k].shape} vs {vb.shape}")
                merged[k] = merged[k] | vb
            else:
                merged[k] = vb.clone()
    return merged


def collect_shapes_from_model(
    model: torch.nn.Module,
    branch: str = "both",
) -> Dict[str, Tuple[int, ...]]:
    """Collect `{name: shape}` of MATC-eligible parameters directly from a live model."""
    out: Dict[str, Tuple[int, ...]] = {}
    for n, p in model.named_parameters():
        shp = param_shape(p)
        if is_matc_eligible(n, shp, branch=branch):
            out[n] = shp
    return out


def collect_shapes_from_path(
    path: str,
    branch: str = "both",
) -> Dict[str, Tuple[int, ...]]:
    """Collect `{name: shape}` of eligible parameters from a model dir (safetensors) or `.pt` file."""
    if os.path.isfile(path):
        obj = torch.load(path, map_location="cpu", weights_only=True)
        for key in ("mean", "ticket", "cumulative", "omega"):
            if isinstance(obj, dict) and key in obj and isinstance(obj[key], dict):
                return {
                    n: tuple(v.shape)
                    for n, v in obj[key].items()
                    if is_matc_eligible(n, tuple(v.shape), branch=branch)
                }
        raise ValueError(f"Could not extract parameter shapes from {path}")

    from safetensors import safe_open

    out: Dict[str, Tuple[int, ...]] = {}
    for sf in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
        with safe_open(sf, framework="pt") as h:
            for k in h.keys():
                shp = tuple(h.get_slice(k).get_shape())
                ck = canon_param_name(k)
                if is_matc_eligible(ck, shp, branch=branch):
                    out[ck] = shp
    if not out:
        raise SystemExit(f"No MATC-eligible ({branch}) tensors found in {path}")
    return out


def ticket_has_vision_params(ticket: Dict[str, torch.Tensor]) -> bool:
    """Return True if a ticket activates at least one Vision parameter coordinate."""
    for name, mask in ticket.items():
        if is_vision_mlp_param(name, tuple(mask.shape)) and bool(mask.any()):
            return True
    return False
