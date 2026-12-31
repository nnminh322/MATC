"""Lazy trainer exports so individual trainers can be imported without optional deps."""
import importlib

_EXPORTS = {
    "QwenSFTTrainer": ".sft_trainer",
    "QwenSFTOLoRATrainer": ".olora_trainer",
    "QwenSFTRegLoRATrainer": ".reglora_trainer",
    "CLGRPOTrainer": ".grpo_trainer_cl",
    "SparseGRPOTrainer": ".sparse_grpo_trainer",
    "CalibGRPOTrainer": ".calib_grpo_trainer",
    "MATCCalibGRPOTrainer": ".matc_calib_trainer",
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str):
    if name in _EXPORTS:
        mod = importlib.import_module(_EXPORTS[name], __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
