# IAT-CL — Interference-Aware Ticket selection (main run, Qwen3-VL-2B)

```bash
# from the CPO repo root, same conda envs as the paper scripts (trlQwen / vllmQwen)
BASE_MODEL=/path/Qwen3-VL-2B-Instruct BASE_PATH=/path/MRCL bash scripts/IAT-CL/run_iat.sh
```

Per task t (MedBookVQA -> Navigation -> We-Math2 -> Puzzle -> FinMME):

| stage | code | output |
|---|---|---|
| 1. calibration, lr=0, N_cal=16 GSPO steps at theta_{t-1} | `CalibGRPOTrainer` | `calib/task_t.pt` (E[g], E[g^2], B) |
| 2. ticket selection, score = b~ - lambda r~, top-10%/tensor among free coords | `src/select_ticket.py` | `tickets/ticket_t.pt`, `cummask_t.pt`, `ticket_t.json` |
| 3. sparse GSPO on m_t (vision+merger+norms+embeddings frozen, wd=0) | `SparseGRPOTrainer` | `training/<task>/` |
| 4. exact-freeze check (bitwise, exits 1 on violation) | `src/verify_freeze.py` | `verify/task_t.json` |
| 5. Fisher Omega_t on 256 on-policy rollouts (T=0.8), cumulative | `src/compute_fisher.py` | `fisher/omega_t.pt` |
| 6. eval on tasks 1..t (identical to GSPO-CL eval) | `eval.sh` | `results/Qwen3-VL-2B/IAT-CL/...` |

Re-running resumes (markers in `checkpoints/.../IAT-CL/state`). Final table: `python src/summarize_results.py --results_dir ./results/Qwen3-VL-2B/IAT-CL --datasets MedBookVQA Navigation We-Math2 Puzzle FinMME`.

Knobs (env vars, see `config.sh`): `LR` (1e-5), `DENSITY` (0.10), `LAM` (1.0), `SELECT_MODE` (ias|benefit|random), `CALIB_STEPS` (16), `FISHER_SAMPLES` (256).
Batch = paper setting (8 GPUs x 8 completions x GA 4, 16 steps/generation); on 1/2/4 GPUs GA and steps/generation are rescaled so the global batch is unchanged.
Calibration keeps two fp32 buffers of the LLM linear weights on every GPU (~11 GB for 2B).
To run on a different output dir, set `IAT_CKPT_ROOT` / `IAT_RES_ROOT`.

## Diagnostics added for the E2 / capacity / spurious-forgetting questions

- `select_ticket.py`: bias-corrected SNR (ĝ² − Var/n), coordinates with positive estimated benefit are always ranked first;
  `--mode risk` (TaLoS-like) and `--mode benefit` (FISH-like) ablations; `--ranking global`; `ticket_t.json` now reports
  `capacity_benefit_retention` (benefit kept vs. the unconstrained choice), `wanted_frozen_frac` and
  `per_module_frac_global` (where a global ranking would put capacity).
- `DUMP_STEPS`: fp32 master values of the ticket coordinates at the given steps (`dynamics/task_t/`), analysed by
  `analyze_dynamics.py` (predicted vs. realised squared movement per horizon, Adam/SNR view vs. SGD |g| view, sign test).
- `compute_fisher.py`: Ω = raw sum of task Fisher matrices (sum of old-task KL curvatures); `FISHER_NORMALIZE=1` restores
  the per-task mean-1 normalisation.
- `format_diagnostics.py`: per (after task i, on task j) share of answers without `\boxed{}`, truncated, or with the wrong
  answer type/alphabet, and the share of each accuracy drop that coincides with format failures (spurious forgetting).
  Works on any result dir with the eval.sh layout, e.g. the GSPO/CPO baselines.
