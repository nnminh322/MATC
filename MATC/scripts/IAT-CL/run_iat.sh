#!/bin/bash
# IAT-CL main run on MRCL (MedBookVQA -> Navigation -> We-Math2 -> Puzzle -> FinMME).
# Per task t:  calibrate (lr=0) -> select ticket m_t -> sparse GSPO on m_t -> verify exact freeze
#              -> [REPORT train] -> eval on tasks 1..t (vLLM, greedy) -> [REPORT eval]
#              -> Fisher Omega_t (skipped for the last task)
# Re-running resumes: finished stages are skipped via marker files in $IAT_CKPT_ROOT/state.
#
# Usage (from the CPO repo root):
#   BASE_MODEL=/path/Qwen3-VL-2B-Instruct BASE_PATH=/path/MRCL bash scripts/IAT-CL/run_iat.sh
# Python environments: either conda envs (TRAIN_ENV / EVAL_ENV, default trlQwen / vllmQwen as in the paper)
# or virtualenvs (TRAIN_VENV / EVAL_VENV = venv directories, used by the notebook).
set -euo pipefail

BASE_MODEL=${BASE_MODEL:-/your_model_path/Qwen/Qwen3-VL-2B-Instruct}
BASE_PATH=${BASE_PATH:-/your_data_path}
TRAIN_ENV=${TRAIN_ENV:-trlQwen}
EVAL_ENV=${EVAL_ENV:-vllmQwen}
TRAIN_VENV=${TRAIN_VENV:-}
EVAL_VENV=${EVAL_VENV:-}
START_TASK=${START_TASK:-1}
CLEAN_CKPT=${CLEAN_CKPT:-1}     # 1 = delete checkpoint-* (optimizer states) after a task is verified

DATASETS=(
    "MedBookVQA"
    "Navigation"
    "We-Math2"
    "Puzzle"
    "FinMME"
)

if [ -z "$TRAIN_VENV" ] || [ -z "$EVAL_VENV" ]; then
    if command -v conda >/dev/null 2>&1; then
        CONDA_PATH=$(conda info --base 2>/dev/null || true)
        if [ -n "$CONDA_PATH" ] && [ -f "$CONDA_PATH/etc/profile.d/conda.sh" ]; then
            set +u; source "$CONDA_PATH/etc/profile.d/conda.sh" 2>/dev/null || true; set -u
        fi
    fi
fi
use_env() {  # $1 = train | eval
    local venv name
    if [ "$1" = "train" ]; then venv=$TRAIN_VENV; name=$TRAIN_ENV; else venv=$EVAL_VENV; name=$EVAL_ENV; fi
    set +u
    if [ -n "$venv" ] && [ -f "$venv/bin/activate" ]; then
        source "$venv/bin/activate"
    elif [ -n "$name" ] && command -v conda >/dev/null 2>&1; then
        conda activate "$name" 2>/dev/null || true
    fi
    set -u
    echo "[env] $1 -> $(command -v python)"
}

source scripts/IAT-CL/config.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$(pwd):$(pwd)/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

STATE=${IAT_CKPT_ROOT}/state
LOGS=${IAT_CKPT_ROOT}/logs
mkdir -p "$STATE" "$LOGS" "${IAT_CKPT_ROOT}/calib" "${IAT_CKPT_ROOT}/tickets" "${IAT_CKPT_ROOT}/fisher" \
         "${IAT_CKPT_ROOT}/verify" "${IAT_CKPT_ROOT}/reports"
exec > >(tee -a "${IAT_CKPT_ROOT}/pipeline.log") 2>&1

# DeepSpeed's launcher ignores CUDA_VISIBLE_DEVICES (it re-numbers GPUs from 0) -> translate it into --include
ds_launch() {
    if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
        env -u CUDA_VISIBLE_DEVICES deepspeed --include "localhost:${CUDA_VISIBLE_DEVICES}" "$@"
    else
        deepspeed "$@"
    fi
}
done_mark() { touch "${STATE}/task$1.$2.done"; }
is_done()   { [ -f "${STATE}/task$1.$2.done" ]; }
stamp()     { echo "[$(date '+%F %T')] $*"; }
report()    { python src/iat_report.py --root "$IAT_CKPT_ROOT" --res_root "$IAT_RES_ROOT" --datasets "${DATASETS[@]}" "$@" \
                  | tee -a "${IAT_CKPT_ROOT}/reports/all_reports.txt" || true; }

use_env train
echo "======================================================================"
stamp "IAT-CL start | model ${BASE_MODEL} | data ${BASE_PATH}"
echo "GPUs ${NUM_DEVICES} (${GPU_MEM_GB:-?} GB each) | per-GPU batch ${BATCH_PER_DEVICE} x GA ${GRAD_ACC} = $(( NUM_DEVICES * BATCH_PER_DEVICE * GRAD_ACC )) completions/step"
echo "steps/generation ${STEPS_PER_GEN} (paper ${SPG_PAPER}) -> paper-exact batching: ${PAPER_EXACT}"
echo "density ${DENSITY} | lambda ${LAM} | mode ${SELECT_MODE} | ranking ${RANKING} | lr ${LR} | N_cal ${CALIB_STEPS} | Fisher n ${FISHER_SAMPLES} | FA2 off=${DISABLE_FA2:-1}"
echo "fp32 ticket trajectory at steps: ${DUMP_STEPS:-off}"
echo "ckpt ${IAT_CKPT_ROOT} | results ${IAT_RES_ROOT}"
python - <<'PY' || true
import torch, transformers, trl
print(f"torch {torch.__version__} cuda {torch.version.cuda} | transformers {transformers.__version__} | trl {trl.__version__}")
for i in range(torch.cuda.device_count()):
    print(f"  cuda:{i} {torch.cuda.get_device_name(i)}")
PY
echo "======================================================================"

N_TASKS=${#DATASETS[@]}
for TASK_ID in $(seq "$START_TASK" "$N_TASKS"); do
    CUR=${DATASETS[$((TASK_ID - 1))]}
    MODEL_IN=$(task_model_path "$TASK_ID")
    MAX_STEPS=$(task_max_steps "$CUR")
    DATA_PATH=${BASE_PATH}/${CUR}/jsons/train/data.json
    MEDIA_DIR=${BASE_PATH}/${CUR}/images
    OUT_DIR=${IAT_CKPT_ROOT}/training/${CUR}
    CALIB=${IAT_CKPT_ROOT}/calib/task_${TASK_ID}.pt
    TICKET=${IAT_CKPT_ROOT}/tickets/ticket_${TASK_ID}.pt
    PREV_CUM=${IAT_CKPT_ROOT}/tickets/cummask_$((TASK_ID - 1)).pt
    PREV_FISHER=${IAT_CKPT_ROOT}/fisher/omega_$((TASK_ID - 1)).pt
    echo ""
    stamp "############ Task ${TASK_ID}/${N_TASKS}: ${CUR} (N_T=${MAX_STEPS}) from ${MODEL_IN}"
    use_env train

    # 1) calibration: gradient statistics at theta_{t-1} on task t (lr = 0, model unchanged)
    if [ "$SELECT_MODE" = "random" ] && ! is_done "$TASK_ID" calib; then done_mark "$TASK_ID" calib; fi
    if ! is_done "$TASK_ID" calib; then
        stamp "[task ${TASK_ID}] calibration (${CALIB_STEPS} steps, lr=0) -> log ${LOGS}/task${TASK_ID}_calib.log"
        if [ "$IS_T4" = "1" ]; then
            CUDA_VISIBLE_DEVICES=0 python3 src/train/train_grpo.py $(calib_args) \
                --model_id "$MODEL_IN" --data_path "$DATA_PATH" --image_folder "$MEDIA_DIR" \
                --output_dir "${IAT_CKPT_ROOT}/calib_run/${CUR}" \
                --max_steps "$CALIB_STEPS" --learning_rate 0.0 --weight_decay 0.0 \
                --save_strategy no \
                --calib_stats_out "$CALIB" --calib_steps "$CALIB_STEPS" 2>&1 | tee "${LOGS}/task${TASK_ID}_calib.log"
        else
            ds_launch src/train/train_grpo.py $(calib_args) \
                --model_id "$MODEL_IN" --data_path "$DATA_PATH" --image_folder "$MEDIA_DIR" \
                --output_dir "${IAT_CKPT_ROOT}/calib_run/${CUR}" \
                --max_steps "$CALIB_STEPS" --learning_rate 0.0 --weight_decay 0.0 \
                --save_strategy no \
                --calib_stats_out "$CALIB" --calib_steps "$CALIB_STEPS" 2>&1 | tee "${LOGS}/task${TASK_ID}_calib.log"
        fi
        done_mark "$TASK_ID" calib
    fi

    # 2) ticket selection (CPU)
    if ! is_done "$TASK_ID" select; then
        stamp "[task ${TASK_ID}] ticket selection"
        python src/select_ticket.py --calib "$CALIB" --shapes_from "$MODEL_IN" \
            --prev_cummask "$PREV_CUM" --prev_fisher "$PREV_FISHER" \
            --out_dir "${IAT_CKPT_ROOT}/tickets" --task_id "$TASK_ID" \
            --density "$DENSITY" --lam "$LAM" --mode "$SELECT_MODE" --ranking "$RANKING" \
            --n_steps "$MAX_STEPS" --seed "$SEED" 2>&1 | tee "${LOGS}/task${TASK_ID}_select.log"
        done_mark "$TASK_ID" select
    fi

    # 3) sparse GSPO on the ticket (vision / merger / norms / embeddings frozen, wd = 0)
    if ! is_done "$TASK_ID" train; then
        stamp "[task ${TASK_ID}] sparse GSPO training (${MAX_STEPS} steps) -> log ${LOGS}/task${TASK_ID}_train.log"
        mkdir -p "$OUT_DIR"
        DUMP_ARGS=""
        if [ -n "$DUMP_STEPS" ]; then
            DUMP_ARGS="--ticket_dump_dir ${IAT_CKPT_ROOT}/dynamics/task_${TASK_ID} --ticket_dump_steps $DUMP_STEPS"
        fi
        ds_launch src/train/train_grpo.py $(gspo_common_args) \
            --model_id "$MODEL_IN" --data_path "$DATA_PATH" --image_folder "$MEDIA_DIR" \
            --output_dir "$OUT_DIR" \
            --max_steps "$MAX_STEPS" --learning_rate "$LR" --weight_decay 0.0 \
            --save_strategy steps --save_steps 50 --save_total_limit 1 \
            --ticket_mask_path "$TICKET" $DUMP_ARGS 2>&1 | tee -a "${LOGS}/task${TASK_ID}_train.log"
        done_mark "$TASK_ID" train
    fi

    # 4) exact-freeze check: only coordinates of m_t may differ from theta_{t-1}
    if ! is_done "$TASK_ID" verify; then
        stamp "[task ${TASK_ID}] exact-freeze verification"
        python src/verify_freeze.py --prev_model "$MODEL_IN" --cur_model "$OUT_DIR" \
            --ticket "$TICKET" --out_json "${IAT_CKPT_ROOT}/verify/task_${TASK_ID}.json" 2>&1 | tee "${LOGS}/task${TASK_ID}_verify.log"
        done_mark "$TASK_ID" verify
        if [ "$CLEAN_CKPT" = "1" ]; then rm -rf "$OUT_DIR"/checkpoint-*; fi   # fp32 ticket values are kept in dynamics/
        if [ -f "$CALIB" ] && ls "${IAT_CKPT_ROOT}/dynamics/task_${TASK_ID}"/step_*.pt >/dev/null 2>&1; then
            python src/analyze_dynamics.py --calib "$CALIB" --ticket "$TICKET" \
                --dyn_dir "${IAT_CKPT_ROOT}/dynamics/task_${TASK_ID}" --metrics "$OUT_DIR/metrics.jsonl" \
                --n_steps "$MAX_STEPS" --out "${IAT_CKPT_ROOT}/dynamics/task_${TASK_ID}/analysis.json" \
                2>&1 | tee "${LOGS}/task${TASK_ID}_dynamics.log" || true
        fi
        report --stage train --task_id "$TASK_ID"
    fi

    # 5) evaluation on tasks 1..t (identical protocol to scripts/GSPO-CL/eval.sh)
    if ! is_done "$TASK_ID" eval; then
        stamp "[task ${TASK_ID}] evaluation on tasks 1..${TASK_ID} -> log ${LOGS}/task${TASK_ID}_eval.log"
        use_env eval
        bash scripts/IAT-CL/eval.sh "$BASE_PATH" "$TASK_ID" "${DATASETS[@]}" 2>&1 | tee "${LOGS}/task${TASK_ID}_eval.log"
        done_mark "$TASK_ID" eval
        use_env train
        report --stage eval --task_id "$TASK_ID"
    fi

    # 6) Fisher of the new policy on its own rollouts (needed by tasks t+1..T)
    if [ "$TASK_ID" -lt "$N_TASKS" ] && ! is_done "$TASK_ID" fisher; then
        stamp "[task ${TASK_ID}] Fisher (${FISHER_SAMPLES} rollouts)"
        use_env train
        FISHER_ARGS=""
        if [ "$TASK_ID" -gt 1 ]; then FISHER_ARGS="--prev_fisher $PREV_FISHER"; fi
        if [ "${FISHER_NORMALIZE:-0}" = "1" ]; then FISHER_ARGS="$FISHER_ARGS --normalize_per_task"; fi
        if [ "$DISABLE_FA2" = "1" ]; then FISHER_ARGS="$FISHER_ARGS --disable_flash_attn2"; fi
        if [ "$IS_T4" = "1" ]; then
            CUDA_VISIBLE_DEVICES=0 python3 src/compute_fisher.py \
                --model_path "$OUT_DIR" --data_path "$DATA_PATH" --image_folder "$MEDIA_DIR" \
                --prompt_path src/dataset/prompts_2.yaml \
                --out "${IAT_CKPT_ROOT}/fisher/omega_${TASK_ID}.pt" \
                --num_samples "$FISHER_SAMPLES" --temperature 0.8 --max_new_tokens 2048 \
                --seed "$SEED" $FISHER_ARGS 2>&1 | tee "${LOGS}/task${TASK_ID}_fisher.log"
        else
            torchrun --nproc_per_node="$NUM_DEVICES" --master_port=$((29600 + TASK_ID)) src/compute_fisher.py \
                --model_path "$OUT_DIR" --data_path "$DATA_PATH" --image_folder "$MEDIA_DIR" \
                --prompt_path src/dataset/prompts_2.yaml \
                --out "${IAT_CKPT_ROOT}/fisher/omega_${TASK_ID}.pt" \
                --num_samples "$FISHER_SAMPLES" --temperature 0.8 --max_new_tokens 2048 \
                --seed "$SEED" $FISHER_ARGS 2>&1 | tee "${LOGS}/task${TASK_ID}_fisher.log"
        fi
        done_mark "$TASK_ID" fisher
    fi
    stamp "task ${TASK_ID} (${CUR}) done"
done

use_env train
report --stage final
stamp "IAT-CL finished"
