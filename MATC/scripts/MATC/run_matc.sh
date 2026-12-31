#!/bin/bash
# MATC — Modality-Aware Ticket Calibration main run on MRCL (Algorithm 1, proposal_v7.md).
#
# Per task t (MedBookVQA -> Navigation -> We-Math2 -> Puzzle -> FinMME):
#   [Task 1 optional] Stage 0: Pretrained visual Jacobian anchor gamma_0 * F_0^Z (Eq. 11)
#   Stage 1a: Text full-sequence calibration at theta_{t-1} (lr=0)
#   Stage 1b: Text ticket selection S_t^L
#   Stage 1c: Text-First sparse RLVR on S_t^L for T_0 steps -> (v^(0), l^(T_0)) + freeze verify
#   Stage 2a: Vision token-de-diluted calibration at (v^(0), l^(T_0)) (Eqs. 5-6, lr=0)
#   Stage 2b: Vision selection + Safe Selective Gate (Eqs. 13-14) + merge S_t^V U S_t^L
#   Stage 3 : Joint sparse RLVR on S_t^V U S_t^L for N_V = N_T - T_0 steps + bitwise freeze verify
#   Stage 4 : Evaluation on tasks 1..t (vLLM greedy) + MATC report
#   Stage 5 : Update dual sensitivity memory Omega_{t+1}^pi (LLM + ViT) & Omega_{t+1}^Z (ViT Rademacher)
#
# Usage (from the MATC repo root):
#   BASE_MODEL=/path/Qwen3-VL-2B-Instruct BASE_PATH=/path/MRCL bash scripts/MATC/run_matc.sh
set -euo pipefail

BASE_MODEL=${BASE_MODEL:-/your_model_path/Qwen/Qwen3-VL-2B-Instruct}
BASE_PATH=${BASE_PATH:-/your_data_path}
TRAIN_ENV=${TRAIN_ENV:-trlQwen}
EVAL_ENV=${EVAL_ENV:-vllmQwen}
TRAIN_VENV=${TRAIN_VENV:-}
EVAL_VENV=${EVAL_VENV:-}
START_TASK=${START_TASK:-1}
CLEAN_CKPT=${CLEAN_CKPT:-1}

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

use_env() {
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

source scripts/MATC/config.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$(pwd):$(pwd)/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

STATE=${MATC_CKPT_ROOT}/state
LOGS=${MATC_CKPT_ROOT}/logs
mkdir -p "$STATE" "$LOGS" \
         "${MATC_CKPT_ROOT}/calib" \
         "${MATC_CKPT_ROOT}/tickets" \
         "${MATC_CKPT_ROOT}/fisher" \
         "${MATC_CKPT_ROOT}/visual_sens" \
         "${MATC_CKPT_ROOT}/verify" \
         "${MATC_CKPT_ROOT}/reports" \
         "${MATC_CKPT_ROOT}/training_text_first" \
         "${MATC_CKPT_ROOT}/training"
exec > >(tee -a "${MATC_CKPT_ROOT}/pipeline.log") 2>&1

ds_launch() {
    if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
        env -u CUDA_VISIBLE_DEVICES deepspeed --include "localhost:${CUDA_VISIBLE_DEVICES}" "$@"
    else
        deepspeed "$@"
    fi
}

run_train_cmd() {
    if [ "$IS_T4" = "1" ]; then
        CUDA_VISIBLE_DEVICES=0 python3 "$@"
    else
        ds_launch "$@"
    fi
}

done_mark() { touch "${STATE}/task$1.$2.done"; }
is_done()   { [ -f "${STATE}/task$1.$2.done" ]; }
stamp()     { echo "[$(date '+%F %T')] $*"; }
report()    { python src/matc_report.py --root "$MATC_CKPT_ROOT" --res_root "$MATC_RES_ROOT" --datasets "${DATASETS[@]}" "$@" \
                  | tee -a "${MATC_CKPT_ROOT}/reports/all_reports.txt" || true; }

use_env train
echo "======================================================================"
stamp "MATC start | model ${BASE_MODEL} | data ${BASE_PATH}"
echo "GPUs ${NUM_DEVICES} (${GPU_MEM_GB:-?} GB) | batch ${BATCH_PER_DEVICE} x GA ${GRAD_ACC} = $(( NUM_DEVICES * BATCH_PER_DEVICE * GRAD_ACC ))"
echo "Text density ${TEXT_DENSITY} (lam=${LAM_L}) | Vision density ${VISION_DENSITY} (lam=${LAM_V}, gamma_Z=${GAMMA_Z}, gamma_0=${GAMMA_0}, tau_gate=${TAU_GATE})"
echo "Text-First ratio ${T0_RATIO} | visual_dedilute=${VISUAL_DEDILUTE} (delta_max=${DELTA_MAX}, floor=${WEIGHT_FLOOR})"
echo "mode=${SELECT_MODE} | freeze_mode=${FREEZE_MODE} | cap_mode=${CAP_MODE} | lr=${LR} | beta1=${ADAM_BETA1}"
echo "ckpt ${MATC_CKPT_ROOT} | results ${MATC_RES_ROOT}"
echo "======================================================================"

N_TASKS=${#DATASETS[@]}

# Optional Stage 0: Pretrained visual Jacobian anchor gamma_0 * F_0^Z (Eq. 11)
ANCHOR_OMEGA_Z=${MATC_CKPT_ROOT}/visual_sens/omega_z_0.pt
USE_ANCHOR=$(python3 -c "print('1' if float('${GAMMA_0}') > 0.0 else '0')")
if [ "$USE_ANCHOR" = "1" ] && ! is_done 0 anchor_z; then
    FIRST_TASK=${DATASETS[0]}
    stamp "[task 0] Pretrained visual Jacobian anchor gamma_0=${GAMMA_0} * F_0^Z on ${FIRST_TASK} images"
    VS_ARGS=""
    if [ "$DISABLE_FA2" = "1" ]; then VS_ARGS="$VS_ARGS --disable_flash_attn2"; fi
    if [ "$IS_T4" = "1" ] || [ "$NUM_DEVICES" -eq 1 ]; then
        python3 src/compute_visual_sensitivity.py \
            --model_path "$BASE_MODEL" \
            --data_path "${BASE_PATH}/${FIRST_TASK}/jsons/train/data.json" \
            --image_folder "${BASE_PATH}/${FIRST_TASK}/images" \
            --prompt_path src/dataset/prompts_2.yaml \
            --out "$ANCHOR_OMEGA_Z" \
            --weight "$GAMMA_0" \
            --num_samples "$VISUAL_SENS_SAMPLES" \
            --num_rademacher "$VISUAL_RADEMACHER_K" \
            --normalize_per_task --seed "$SEED" $VS_ARGS 2>&1 | tee "${LOGS}/task0_anchor_z.log"
    else
        torchrun --nproc_per_node="$NUM_DEVICES" --master_port=29690 src/compute_visual_sensitivity.py \
            --model_path "$BASE_MODEL" \
            --data_path "${BASE_PATH}/${FIRST_TASK}/jsons/train/data.json" \
            --image_folder "${BASE_PATH}/${FIRST_TASK}/images" \
            --prompt_path src/dataset/prompts_2.yaml \
            --out "$ANCHOR_OMEGA_Z" \
            --weight "$GAMMA_0" \
            --num_samples "$VISUAL_SENS_SAMPLES" \
            --num_rademacher "$VISUAL_RADEMACHER_K" \
            --normalize_per_task --seed "$SEED" $VS_ARGS 2>&1 | tee "${LOGS}/task0_anchor_z.log"
    fi
    done_mark 0 anchor_z
fi

for TASK_ID in $(seq "$START_TASK" "$N_TASKS"); do
    CUR=${DATASETS[$((TASK_ID - 1))]}
    MODEL_IN=$(task_model_path "$TASK_ID")
    MAX_STEPS=$(task_max_steps "$CUR")
    T0_STEPS=$(compute_t0_steps "$MAX_STEPS")
    NV_STEPS=$(( MAX_STEPS - T0_STEPS ))

    DATA_PATH=${BASE_PATH}/${CUR}/jsons/train/data.json
    MEDIA_DIR=${BASE_PATH}/${CUR}/images
    TF_OUT_DIR=${MATC_CKPT_ROOT}/training_text_first/${CUR}
    OUT_DIR=${MATC_CKPT_ROOT}/training/${CUR}

    CALIB_TXT=${MATC_CKPT_ROOT}/calib/task_${TASK_ID}_text.pt
    CALIB_VIS=${MATC_CKPT_ROOT}/calib/task_${TASK_ID}_vision.pt
    TICKET_TXT=${MATC_CKPT_ROOT}/tickets/ticket_${TASK_ID}_text.pt
    TICKET_JOINT=${MATC_CKPT_ROOT}/tickets/ticket_${TASK_ID}_joint.pt
    CUMMASK_CUR=${MATC_CKPT_ROOT}/tickets/cummask_${TASK_ID}.pt
    PREV_CUM=${MATC_CKPT_ROOT}/tickets/cummask_$((TASK_ID - 1)).pt
    PREV_FISHER=${MATC_CKPT_ROOT}/fisher/omega_pi_$((TASK_ID - 1)).pt
    PREV_OMEGA_Z=${MATC_CKPT_ROOT}/visual_sens/omega_z_$((TASK_ID - 1)).pt

    echo ""
    stamp "############ Task ${TASK_ID}/${N_TASKS}: ${CUR} (N_T=${MAX_STEPS} = T_0:${T0_STEPS} + N_V:${NV_STEPS}) from ${MODEL_IN}"
    use_env train

    # ---------- Stage 1a: Text Calibration (full-sequence, lr=0) ----------
    if [ "$SELECT_MODE" = "random" ] && ! is_done "$TASK_ID" calib_text; then done_mark "$TASK_ID" calib_text; fi
    if ! is_done "$TASK_ID" calib_text; then
        stamp "[task ${TASK_ID}] Stage 1a: Text calibration (${CALIB_STEPS_TEXT} steps, lr=0)"
        run_train_cmd src/train/train_grpo.py $(calib_common_args) \
            --model_id "$MODEL_IN" --data_path "$DATA_PATH" --image_folder "$MEDIA_DIR" \
            --output_dir "${MATC_CKPT_ROOT}/calib_run/${CUR}_text" \
            --max_steps "$CALIB_STEPS_TEXT" --learning_rate 0.0 --weight_decay 0.0 \
            --save_strategy no \
            --calib_branch text --calib_stats_out "$CALIB_TXT" --calib_steps "$CALIB_STEPS_TEXT" \
            2>&1 | tee "${LOGS}/task${TASK_ID}_calib_text.log"
        done_mark "$TASK_ID" calib_text
    fi

    # ---------- Stage 1b: Text Ticket Selection S_t^L ----------
    if ! is_done "$TASK_ID" select_text; then
        stamp "[task ${TASK_ID}] Stage 1b: Text ticket selection S_t^L"
        python src/matc_select.py \
            --branch text --calib "$CALIB_TXT" --shapes_from "$MODEL_IN" \
            --prev_cummask "$PREV_CUM" --prev_fisher "$PREV_FISHER" \
            --out_ticket "$TICKET_TXT" --out_json "${MATC_CKPT_ROOT}/tickets/ticket_${TASK_ID}_text.json" \
            --task_id "$TASK_ID" --total_tasks "$N_TASKS" --n_steps "$MAX_STEPS" \
            --density "$TEXT_DENSITY" --lam "$LAM_L" --lr "$LR" --beta1 "$ADAM_BETA1" \
            --mean_uncertainty_weight "$MEAN_UNC_WEIGHT" --bundle_size "$TEXT_BUNDLE" \
            --freeze_mode "$FREEZE_MODE" --cap_mode "$CAP_MODE" --mode "$SELECT_MODE" \
            --seed "$SEED" 2>&1 | tee "${LOGS}/task${TASK_ID}_select_text.log"
        done_mark "$TASK_ID" select_text
    fi

    # ---------- Stage 1c: Text-First Sparse Training (T_0 steps) ----------
    if [ "$T0_STEPS" -gt 0 ]; then
        TEXT_FIRST_MODEL="$TF_OUT_DIR"
        if ! is_done "$TASK_ID" train_text_first; then
            TXT_ACTIVE=$(python3 -c "import json; d=json.load(open('${MATC_CKPT_ROOT}/tickets/ticket_${TASK_ID}_text.json')); print(d['selected_params'])")
            if [ "$TXT_ACTIVE" -eq 0 ]; then
                stamp "[task ${TASK_ID}] Stage 1c: Text ticket empty (0 active params) -> copying ${MODEL_IN}"
                rm -rf "$TF_OUT_DIR" && cp -r "$MODEL_IN" "$TF_OUT_DIR"
            else
                stamp "[task ${TASK_ID}] Stage 1c: Text-First sparse RLVR (${T0_STEPS} steps, ViT frozen)"
                mkdir -p "$TF_OUT_DIR"
                ds_launch src/train/train_grpo.py $(gspo_common_args) \
                    --model_id "$MODEL_IN" --data_path "$DATA_PATH" --image_folder "$MEDIA_DIR" \
                    --output_dir "$TF_OUT_DIR" \
                    --max_steps "$T0_STEPS" --learning_rate "$LR" --weight_decay 0.0 \
                    --save_strategy no \
                    --ticket_mask_path "$TICKET_TXT" \
                    2>&1 | tee -a "${LOGS}/task${TASK_ID}_train_text_first.log"
            fi
            done_mark "$TASK_ID" train_text_first
        fi
        if ! is_done "$TASK_ID" verify_text_first; then
            stamp "[task ${TASK_ID}] Stage 1c verify: exact-freeze check after Text-First"
            python src/verify_freeze.py \
                --prev_model "$MODEL_IN" --cur_model "$TF_OUT_DIR" \
                --ticket "$TICKET_TXT" --out_json "${MATC_CKPT_ROOT}/verify/task_${TASK_ID}_text_first.json" \
                2>&1 | tee "${LOGS}/task${TASK_ID}_verify_text_first.log"
            done_mark "$TASK_ID" verify_text_first
        fi
    else
        TEXT_FIRST_MODEL="$MODEL_IN"
    fi

    # ---------- Stage 2a: Vision De-diluted Calibration at (v^(0), l^(T_0)) ----------
    if [ "$SELECT_MODE" = "random" ] && ! is_done "$TASK_ID" calib_vision; then done_mark "$TASK_ID" calib_vision; fi
    if ! is_done "$TASK_ID" calib_vision; then
        stamp "[task ${TASK_ID}] Stage 2a: Vision calibration at ${TEXT_FIRST_MODEL} (dedilute=${VISUAL_DEDILUTE}, lr=0)"
        run_train_cmd src/train/train_grpo.py $(calib_common_args) \
            --model_id "$TEXT_FIRST_MODEL" --data_path "$DATA_PATH" --image_folder "$MEDIA_DIR" \
            --output_dir "${MATC_CKPT_ROOT}/calib_run/${CUR}_vision" \
            --max_steps "$CALIB_STEPS_VISION" --learning_rate 0.0 --weight_decay 0.0 \
            --save_strategy no \
            --calib_branch vision \
            --calib_visual_dedilute "$VISUAL_DEDILUTE" \
            --calib_delta_max "$DELTA_MAX" \
            --calib_weight_floor "$WEIGHT_FLOOR" \
            --calib_stats_out "$CALIB_VIS" --calib_steps "$CALIB_STEPS_VISION" \
            2>&1 | tee "${LOGS}/task${TASK_ID}_calib_vision.log"
        done_mark "$TASK_ID" calib_vision
    fi

    # ---------- Stage 2b: Vision Selection + Safe Selective Gate + Merge S_t^V U S_t^L ----------
    if ! is_done "$TASK_ID" select_vision; then
        stamp "[task ${TASK_ID}] Stage 2b: Vision selection + Safe Selective Gate + joint ticket merge"
        python src/matc_select.py \
            --branch vision --calib "$CALIB_VIS" --shapes_from "$TEXT_FIRST_MODEL" \
            --prev_cummask "$PREV_CUM" --prev_fisher "$PREV_FISHER" --prev_omega_z "$PREV_OMEGA_Z" \
            --merge_with_ticket "$TICKET_TXT" \
            --out_ticket "$TICKET_JOINT" --out_cummask "$CUMMASK_CUR" \
            --out_json "${MATC_CKPT_ROOT}/tickets/ticket_${TASK_ID}_vision.json" \
            --task_id "$TASK_ID" --total_tasks "$N_TASKS" --n_steps "$NV_STEPS" \
            --density "$VISION_DENSITY" --lam "$LAM_V" --gamma_z "$GAMMA_Z" --tau_gate "$TAU_GATE" \
            --lr "$LR" --beta1 "$ADAM_BETA1" --mean_uncertainty_weight "$MEAN_UNC_WEIGHT" \
            --bundle_size "$VISION_BUNDLE" --freeze_mode "$FREEZE_MODE" --cap_mode "$CAP_MODE" \
            --mode "$SELECT_MODE" --seed "$SEED" 2>&1 | tee "${LOGS}/task${TASK_ID}_select_vision.log"
        done_mark "$TASK_ID" select_vision
    fi

    # ---------- Stage 3: Joint Sparse Training (N_V = N_T - T_0 steps, fresh Adam) ----------
    if ! is_done "$TASK_ID" train_joint; then
        JOINT_ACTIVE=$(python3 -c "import json; d=json.load(open('${MATC_CKPT_ROOT}/tickets/ticket_${TASK_ID}_vision.json')); print(d.get('joint_active_params', d['selected_params']))")
        if [ "$JOINT_ACTIVE" -eq 0 ]; then
            stamp "[task ${TASK_ID}] Stage 3: Joint ticket empty (0 active params) -> copying ${TEXT_FIRST_MODEL}"
            rm -rf "$OUT_DIR" && cp -r "$TEXT_FIRST_MODEL" "$OUT_DIR"
        else
            stamp "[task ${TASK_ID}] Stage 3: Joint sparse RLVR (${NV_STEPS} steps on S_t^V U S_t^L)"
            mkdir -p "$OUT_DIR"
            DUMP_ARGS=""
            if [ -n "$DUMP_STEPS" ]; then
                DUMP_ARGS="--ticket_dump_dir ${MATC_CKPT_ROOT}/dynamics/task_${TASK_ID} --ticket_dump_steps $DUMP_STEPS"
            fi
            ds_launch src/train/train_grpo.py $(gspo_common_args) \
                --model_id "$TEXT_FIRST_MODEL" --data_path "$DATA_PATH" --image_folder "$MEDIA_DIR" \
                --output_dir "$OUT_DIR" \
                --max_steps "$NV_STEPS" --learning_rate "$LR" --weight_decay 0.0 \
                --save_strategy steps --save_steps 50 --save_total_limit 1 \
                --ticket_mask_path "$TICKET_JOINT" $DUMP_ARGS \
                2>&1 | tee -a "${LOGS}/task${TASK_ID}_train_joint.log"
        fi
        done_mark "$TASK_ID" train_joint
    fi

    # Verify bitwise freeze against task-start checkpoint theta_{t-1}
    if ! is_done "$TASK_ID" verify_joint; then
        stamp "[task ${TASK_ID}] Stage 3 verify: exact-freeze check vs theta_{t-1}"
        python src/verify_freeze.py \
            --prev_model "$MODEL_IN" --cur_model "$OUT_DIR" \
            --ticket "$TICKET_JOINT" --out_json "${MATC_CKPT_ROOT}/verify/task_${TASK_ID}_joint.json" \
            2>&1 | tee "${LOGS}/task${TASK_ID}_verify_joint.log"
        done_mark "$TASK_ID" verify_joint
        if [ "$CLEAN_CKPT" = "1" ]; then
            rm -rf "$OUT_DIR"/checkpoint-* "$TF_OUT_DIR"
        fi
        report --stage train --task_id "$TASK_ID"
    fi

    # ---------- Stage 4: Evaluation on tasks 1..t ----------
    if ! is_done "$TASK_ID" eval; then
        stamp "[task ${TASK_ID}] Stage 4: Evaluation on tasks 1..${TASK_ID}"
        use_env eval
        bash scripts/MATC/eval.sh "$BASE_PATH" "$TASK_ID" "${DATASETS[@]}" 2>&1 | tee "${LOGS}/task${TASK_ID}_eval.log"
        done_mark "$TASK_ID" eval
        use_env train
        report --stage eval --task_id "$TASK_ID"
    fi

    # ---------- Stage 5: Update Dual Sensitivity Memory (Omega^pi and Omega^Z) ----------
    if [ "$TASK_ID" -lt "$N_TASKS" ]; then
        if ! is_done "$TASK_ID" fisher_pi; then
            stamp "[task ${TASK_ID}] Stage 5a: Behavioral Fisher Omega^pi (LLM + ViT MLP, ${FISHER_SAMPLES} rollouts)"
            use_env train
            FISHER_ARGS="--include_vision_mlp"
            if [ "$TASK_ID" -gt 1 ]; then FISHER_ARGS="$FISHER_ARGS --prev_fisher $PREV_FISHER"; fi
            if [ "${FISHER_NORMALIZE:-1}" = "1" ]; then FISHER_ARGS="$FISHER_ARGS --normalize_per_task"; fi
            if [ "$DISABLE_FA2" = "1" ]; then FISHER_ARGS="$FISHER_ARGS --disable_flash_attn2"; fi
            if [ "$IS_T4" = "1" ] || [ "$NUM_DEVICES" -eq 1 ]; then
                python3 src/compute_fisher.py \
                    --model_path "$OUT_DIR" --data_path "$DATA_PATH" --image_folder "$MEDIA_DIR" \
                    --prompt_path src/dataset/prompts_2.yaml \
                    --out "${MATC_CKPT_ROOT}/fisher/omega_pi_${TASK_ID}.pt" \
                    --num_samples "$FISHER_SAMPLES" --temperature 0.8 --max_new_tokens 2048 \
                    --seed "$SEED" $FISHER_ARGS 2>&1 | tee "${LOGS}/task${TASK_ID}_fisher_pi.log"
            else
                torchrun --nproc_per_node="$NUM_DEVICES" --master_port=$((29600 + TASK_ID)) src/compute_fisher.py \
                    --model_path "$OUT_DIR" --data_path "$DATA_PATH" --image_folder "$MEDIA_DIR" \
                    --prompt_path src/dataset/prompts_2.yaml \
                    --out "${MATC_CKPT_ROOT}/fisher/omega_pi_${TASK_ID}.pt" \
                    --num_samples "$FISHER_SAMPLES" --temperature 0.8 --max_new_tokens 2048 \
                    --seed "$SEED" $FISHER_ARGS 2>&1 | tee "${LOGS}/task${TASK_ID}_fisher_pi.log"
            fi
            done_mark "$TASK_ID" fisher_pi
        fi

        if ! is_done "$TASK_ID" visual_z; then
            stamp "[task ${TASK_ID}] Stage 5b: Visual Jacobian Energy Omega^Z (ViT-only Rademacher, ${VISUAL_SENS_SAMPLES} images)"
            use_env train
            VS_ARGS="--normalize_per_task"
            if [ -f "$PREV_OMEGA_Z" ]; then VS_ARGS="$VS_ARGS --prev_omega_z $PREV_OMEGA_Z"; fi
            if [ "$DISABLE_FA2" = "1" ]; then VS_ARGS="$VS_ARGS --disable_flash_attn2"; fi
            if [ "$IS_T4" = "1" ] || [ "$NUM_DEVICES" -eq 1 ]; then
                python3 src/compute_visual_sensitivity.py \
                    --model_path "$OUT_DIR" --data_path "$DATA_PATH" --image_folder "$MEDIA_DIR" \
                    --prompt_path src/dataset/prompts_2.yaml \
                    --out "${MATC_CKPT_ROOT}/visual_sens/omega_z_${TASK_ID}.pt" \
                    --num_samples "$VISUAL_SENS_SAMPLES" --num_rademacher "$VISUAL_RADEMACHER_K" \
                    --seed "$SEED" $VS_ARGS 2>&1 | tee "${LOGS}/task${TASK_ID}_visual_z.log"
            else
                torchrun --nproc_per_node="$NUM_DEVICES" --master_port=$((29700 + TASK_ID)) src/compute_visual_sensitivity.py \
                    --model_path "$OUT_DIR" --data_path "$DATA_PATH" --image_folder "$MEDIA_DIR" \
                    --prompt_path src/dataset/prompts_2.yaml \
                    --out "${MATC_CKPT_ROOT}/visual_sens/omega_z_${TASK_ID}.pt" \
                    --num_samples "$VISUAL_SENS_SAMPLES" --num_rademacher "$VISUAL_RADEMACHER_K" \
                    --seed "$SEED" $VS_ARGS 2>&1 | tee "${LOGS}/task${TASK_ID}_visual_z.log"
            fi
            done_mark "$TASK_ID" visual_z
        fi
    fi
    stamp "task ${TASK_ID} (${CUR}) done"
done

use_env train
report --stage final
stamp "MATC finished"
