# MATC — Modality-Aware Ticket Calibration

Implementation of **MATC (Algorithm 1)** from [proposal_v7.md](../../../proposal_v7.md) for replay-free continual VLM reasoning on MRCL.

## Quickstart

```bash
# Run from the MATC repository root (using the trlQwen / vllmQwen environments)
BASE_MODEL=/path/Qwen3-VL-2B-Instruct BASE_PATH=/path/MRCL bash scripts/MATC/run_matc.sh

# For Qwen3-VL-4B:
MODEL_TAG=Qwen3-VL-4B BASE_MODEL=/path/Qwen3-VL-4B-Instruct BASE_PATH=/path/MRCL bash scripts/MATC/run_matc.sh
```

## Per-Task Pipeline (Algorithm 1)

| Stage | Module | Description |
|---|---|---|
| 0 *(opt.)* | `src/compute_visual_sensitivity.py` | Pretrained visual Jacobian anchor $\gamma_0 F_0^Z$ (ViT-only Rademacher, Eq. 11) |
| 1a | `MATCCalibGRPOTrainer` (`--calib_branch text`) | Full-sequence RLVR calibration on LLM linear units at $\theta_{t-1}$ (`lr=0`) |
| 1b | `src/matc_select.py --branch text` | Select structured Text ticket $\mathcal{S}_t^L$ (SwiGLU MLP channels + Attention rows) |
| 1c | `SparseGRPOTrainer` + `verify_freeze.py` | **Text-First** sparse RLVR for $T_0$ steps on $\mathcal{S}_t^L$ (ViT bitwise frozen) |
| 2a | `MATCCalibGRPOTrainer` (`--calib_branch vision`) | Token-de-diluted Vision calibration at $(v^{(0)}, l^{(T_0)})$ via $\bar{Z}_v(I)$ (Eqs. 5–6, 25) |
| 2b | `src/matc_select.py --branch vision` | Score ViT MLP channels with $(\Omega^\pi + \gamma_Z \Omega^Z)$, apply **Safe Selective Gate** (Eq. 14), merge $\mathcal{S}_t^V \cup \mathcal{S}_t^L$ |
| 3 | `SparseGRPOTrainer` + `verify_freeze.py` | Joint sparse RLVR for $N_V = N_T - T_0$ steps (fresh Adam) + bitwise freeze check vs. $\theta_{t-1}$ |
| 4 | `scripts/MATC/eval.sh` + `src/matc_report.py` | vLLM greedy evaluation on tasks $1 \dots t$ + spurious-forgetting format diagnostics |
| 5 | `compute_fisher.py --include_vision_mlp` & `compute_visual_sensitivity.py` | Update replay-free dual sensitivity memory $(\Omega_{t+1}^\pi, \Omega_{t+1}^Z)$ |

## Key Environment Knobs (`scripts/MATC/config.sh`)

- `TEXT_DENSITY` (`0.10`), `VISION_DENSITY` (`0.05`): Global budget fractions $K_{t,L}, K_{t,V}$.
- `T0_RATIO` (`0.15`): Text-First step share $T_0 / N_T$ (`0` disables Text-First for ablation).
- `VISUAL_DEDILUTE` (`True`), `DELTA_MAX` (`5.0`), `WEIGHT_FLOOR` (`0.0`): Token visual de-dilution controls (Eq. 25).
- `LAM_L` (`1.0`), `LAM_V` (`1.0`), `GAMMA_Z` (`1.0`), `GAMMA_0` (`0.5`), `TAU_GATE` (`0.0`): Risk and Safe Selective Gate weights (Eqs. 11–14).
- `SELECT_MODE` (`matc | gain_only | risk_only | random`), `FREEZE_MODE` (`disjoint | reusable`), `CAP_MODE` (`fair_share | per_group | none`).
