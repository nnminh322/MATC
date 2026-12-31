"""Shared helpers for Interference-Aware Ticket selection (IAT-CL).

Ticket-eligible parameters = 2-D linear weights inside the LLM decoder layers
(q/k/v/o_proj, gate/up/down_proj).  Everything else (vision tower, merger,
deepstack mergers, norms, embed_tokens, lm_head) is frozen for the whole
sequence of tasks, so the "exact freeze" guarantee holds for them trivially.
"""
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def param_shape(param):
    """Full shape of a parameter, also under ZeRO-3 (ds_shape)."""
    shape = getattr(param, "ds_shape", None)
    return tuple(shape) if shape is not None else tuple(param.shape)


def is_ticket_eligible(name, shape):
    return (
        "language_model.layers." in name
        and name.endswith(".weight")
        and len(shape) == 2
    )


def eligible_names(model):
    return [n for n, p in model.named_parameters() if is_ticket_eligible(n, param_shape(p))]


def is_main_process():
    import torch.distributed as dist
    return (not dist.is_available()) or (not dist.is_initialized()) or dist.get_rank() == 0
