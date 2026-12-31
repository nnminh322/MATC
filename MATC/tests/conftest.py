"""Shared fixtures for testing MATC on real miniature Qwen3-VL, Qwen2.5-VL, and Qwen2-VL models."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Any, Dict, Tuple

import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (REPO_ROOT, os.path.join(REPO_ROOT, "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from transformers.models.qwen2_5_vl import (
    Qwen2_5_VLConfig,
    Qwen2_5_VLForConditionalGeneration,
)
from transformers.models.qwen2_vl import (
    Qwen2VLConfig,
    Qwen2VLForConditionalGeneration,
)
from transformers.models.qwen3_vl import (
    Qwen3VLConfig,
    Qwen3VLForConditionalGeneration,
)


def make_tiny_qwen3_vl(seed: int = 0) -> Qwen3VLForConditionalGeneration:
    torch.manual_seed(seed)
    cfg = Qwen3VLConfig(
        image_token_id=10,
        video_token_id=11,
        vision_start_token_id=12,
        vision_end_token_id=13,
        vision_config=dict(
            depth=2,
            hidden_size=32,
            intermediate_size=48,
            num_heads=4,
            out_hidden_size=48,
            patch_size=4,
            spatial_merge_size=2,
            temporal_patch_size=2,
            deepstack_visual_indexes=[0, 1],
        ),
        text_config=dict(
            hidden_size=48,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=128,
            max_position_embeddings=256,
            head_dim=12,
            rope_scaling=dict(rope_type="default", mrope_section=[2, 2, 2]),
        ),
    )
    model = Qwen3VLForConditionalGeneration(cfg)
    model.config.use_cache = False
    return model


def make_tiny_qwen2_5_vl(seed: int = 0) -> Qwen2_5_VLForConditionalGeneration:
    torch.manual_seed(seed)
    cfg = Qwen2_5_VLConfig(
        image_token_id=10,
        video_token_id=11,
        vision_start_token_id=12,
        vision_end_token_id=13,
        vision_config=dict(
            depth=2,
            hidden_size=32,
            intermediate_size=48,
            num_heads=4,
            out_hidden_size=48,
            patch_size=4,
            spatial_merge_size=2,
            temporal_patch_size=2,
            fullatt_block_indexes=[0, 1],
        ),
        text_config=dict(
            hidden_size=48,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=128,
            max_position_embeddings=256,
            rope_scaling=dict(type="default", mrope_section=[2, 2, 2]),
        ),
    )
    model = Qwen2_5_VLForConditionalGeneration(cfg)
    model.config.use_cache = False
    return model


def make_tiny_qwen2_vl(seed: int = 0) -> Qwen2VLForConditionalGeneration:
    torch.manual_seed(seed)
    cfg = Qwen2VLConfig(
        image_token_id=10,
        video_token_id=11,
        vision_start_token_id=12,
        vision_end_token_id=13,
        vision_config=dict(
            depth=2,
            embed_dim=32,
            mlp_ratio=2,
            num_heads=4,
            hidden_size=48,
            patch_size=4,
            spatial_merge_size=2,
            temporal_patch_size=2,
        ),
        text_config=dict(
            hidden_size=48,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=128,
            max_position_embeddings=256,
            rope_scaling=dict(type="default", mrope_section=[2, 2, 2]),
        ),
    )
    model = Qwen2VLForConditionalGeneration(cfg)
    model.config.use_cache = False
    return model


def make_qwen_vl_batch(
    model: torch.nn.Module,
    batch_size: int = 2,
    grid_h: int = 4,
    grid_w: int = 4,
    comp_len: int = 6,
    uniform_image: bool = False,
    seed: int = 123,
) -> Dict[str, Any]:
    """Build a valid TRL-format GRPO multimodal batch matching `model`'s exact vision config."""
    gen = torch.Generator().manual_seed(seed)
    vcfg = model.config.vision_config
    patch_size = int(getattr(vcfg, "patch_size", 4))
    temporal_patch_size = int(getattr(vcfg, "temporal_patch_size", 2))
    merge_size = int(getattr(vcfg, "spatial_merge_size", 2))
    in_ch = int(getattr(vcfg, "in_channels", getattr(vcfg, "in_chans", 3)))
    img_tok = int(model.config.image_token_id)
    vstart = int(model.config.vision_start_token_id)
    vend = int(model.config.vision_end_token_id)

    n_patches_per_img = grid_h * grid_w
    patch_dim = in_ch * temporal_patch_size * patch_size * patch_size
    n_vis_tokens = n_patches_per_img // (merge_size * merge_size)

    if uniform_image:
        # All patches identical -> spatial mean Z_bar_v(I) == Z_v(I)
        one_patch = torch.randn((1, patch_dim), generator=gen)
        pixel_values = one_patch.repeat(batch_size * n_patches_per_img, 1)
    else:
        pixel_values = torch.randn((batch_size * n_patches_per_img, patch_dim), generator=gen)

    image_grid_thw = torch.tensor([[1, grid_h, grid_w]] * batch_size, dtype=torch.long)

    # Prompt: [bos=1, vstart, img_tok * n_vis_tokens, vend, q1, q2]
    prompt_row = [1, vstart] + [img_tok] * n_vis_tokens + [vend, 20, 21]
    prompt_ids = torch.tensor([prompt_row] * batch_size, dtype=torch.long)
    prompt_mask = torch.ones_like(prompt_ids)

    completion_ids = torch.randint(30, 120, (batch_size, comp_len), generator=gen, dtype=torch.long)
    completion_mask = torch.ones_like(completion_ids)
    # Alternate positive / negative advantages so group has non-zero reward contrast
    advantages = torch.tensor(
        [1.0 if i % 2 == 0 else -1.0 for i in range(batch_size)],
        dtype=torch.float32,
    )

    return {
        "prompt_ids": prompt_ids,
        "prompt_mask": prompt_mask,
        "completion_ids": completion_ids,
        "completion_mask": completion_mask,
        "advantages": advantages,
        "pixel_values": pixel_values,
        "image_grid_thw": image_grid_thw,
    }


@dataclass
class DummyGRPOArgs:
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    gradient_accumulation_steps: int = 1
    max_steps: int = 2
    num_generations: int = 2
    temperature: float = 1.0
    beta: float = 0.0
    epsilon: float = 3e-4
    epsilon_high: float = 4e-4
    importance_sampling_level: str = "sequence"
    loss_type: str = "grpo"


class DummyAccelerator:
    def __init__(self, device: torch.device = torch.device("cpu")):
        self.device = device

    def unwrap_model(self, model):
        return model
