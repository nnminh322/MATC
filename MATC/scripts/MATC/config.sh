#!/bin/bash
# Shared configuration for the MATC (Modality-Aware Ticket Calibration) pipeline on MRCL.
# Every parameter can be overridden via environment variables, e.g.:
#   VISION_DENSITY=0.05 TAU_GATE=0.0 BASE_MODEL=... BASE_PATH=... bash scripts/MATC/run_matc.sh

MODEL_TAG=${MODEL_TAG:-Qwen3-VL-2B}
METHOD_TAG=${METHOD_TAG:-MATC}
export MATC_CKPT_ROOT=${MATC_CKPT_ROOT:-./checkpoints/${MODEL_TAG}/${METHOD_TAG}}
export MATC_RES_ROOT=${MATC_RES_ROOT:-./results/${MODEL_TAG}/${METHOD_TAG}}

# ---- MATC hyper-parameters (Sections 4.1-4.4 & Appendices C-D) ----
LR=${LR:-1e-5}                              # sparse training lr
TEXT_DENSITY=${TEXT_DENSITY:-0.10}          # global Text budget fraction K_{t,L}
VISION_DENSITY=${VISION_DENSITY:-0.05}      # global Vision MLP budget cap K_{t,V}
T0_RATIO=${T0_RATIO:-0.15}                  # Text-First warmup share T_0 / N_T (0 disables Text-First)
LAM_L=${LAM_L:-1.0}                         # Text risk weight lambda_L
LAM_V=${LAM_V:-1.0}                         # Vision risk weight lambda_V (Eq. 13)
GAMMA_Z=${GAMMA_Z:-1.0}                     # Vision Jacobian energy weight gamma_Z (Eq. 12)
GAMMA_0=${GAMMA_0:-0.5}                     # Pretrained visual anchor weight gamma_0 (Eq. 11; 0 disables anchor)
TAU_GATE=${TAU_GATE:-0.0}                   # Safe Selective Gate threshold tau_gate (Eq. 14)
VISUAL_DEDILUTE=${VISUAL_DEDILUTE:-True}    # Token-level visual signal de-dilution (Eqs. 5-6)
DELTA_MAX=${DELTA_MAX:-5.0}                 # Upper clip delta_max on visual token shift (Eq. 25)
WEIGHT_FLOOR=${WEIGHT_FLOOR:-0.0}           # Floor eps_w in [0, 1) for visual token weights (Eq. 25)
VISION_BUNDLE=${VISION_BUNDLE:-1}           # ViT MLP channel bundle size B_ch (Appendix A.2)
TEXT_BUNDLE=${TEXT_BUNDLE:-1}               # LLM structured unit bundle size
FREEZE_MODE=${FREEZE_MODE:-disjoint}        # disjoint (hard-freeze old tickets) | reusable
CAP_MODE=${CAP_MODE:-fair_share}            # fair_share (App. D.1) | per_group | none
SELECT_MODE=${SELECT_MODE:-matc}            # matc | gain_only | risk_only | random
ADAM_BETA1=${ADAM_BETA1:-0.9}               # Adam beta1 for momentum energy E(N) (Eq. 30)
MEAN_UNC_WEIGHT=${MEAN_UNC_WEIGHT:-1.0}     # Finite-sample mean uncertainty term weight (Eq. 30)

CALIB_STEPS_TEXT=${CALIB_STEPS_TEXT:-16}        # N_cal for Text branch
CALIB_STEPS_VISION=${CALIB_STEPS_VISION:-16}    # N_cal for Vision branch
FISHER_SAMPLES=${FISHER_SAMPLES:-256}           # n_F rollouts for behavioral Fisher Omega^pi
VISUAL_SENS_SAMPLES=${VISUAL_SENS_SAMPLES:-256} # n_F images for Rademacher Omega^Z
VISUAL_RADEMACHER_K=${VISUAL_RADEMACHER_K:-2}   # K_rad Rademacher probes per image
DUMP_STEPS=${DUMP_STEPS:-}                      # optional fp32 ticket trajectory steps
SEED=${SEED:-42}

# ---- GPU Architecture Detection (Explicit Tesla T4 handling) ----
if [ -z "${IS_T4:-}" ]; then
    GPU_NAMES=$(nvidia-smi --query-gpu=gpu_name --format=csv,noheader 2>/dev/null || echo "")
    if echo "$GPU_NAMES" | grep -qi "T4"; then
        IS_T4=1
    else
        IS_T4=0
    fi
fi

if [ -z "${NUM_DEVICES:-}" ]; then
    if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
        NUM_DEVICES=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .)
    else
        NUM_DEVICES=$(nvidia-smi --list-gpus 2>/dev/null | wc -l)
        if (( NUM_DEVICES < 1 )); then NUM_DEVICES=1; fi
    fi
fi
if (( NUM_DEVICES < 1 || 8 % NUM_DEVICES != 0 )); then
    echo "NUM_DEVICES=${NUM_DEVICES}: must be 1, 2, 4 or 8"; exit 1
fi

if [ -z "${GPU_MEM_GB:-}" ]; then
    GPU_MEM_GB=$( (nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null || true) | head -1 | awk '{print int($1/1024)}')
fi

TARGET_GLOBAL_BATCH=${TARGET_GLOBAL_BATCH:-256}

if [ "$IS_T4" = "1" ]; then
    NUM_GENERATIONS=${NUM_GENERATIONS:-2}
    BATCH_PER_DEVICE=${BATCH_PER_DEVICE:-2}
    GRAD_ACC=$(( TARGET_GLOBAL_BATCH / (NUM_DEVICES * BATCH_PER_DEVICE) ))
    DS_CONFIG=${DS_CONFIG:-scripts/zero2.json}
    GEN_PER_RANK=${GEN_PER_RANK:-4}
    MAX_COMPLETION_LEN=${MAX_COMPLETION_LEN:-1024}
    DATALOADER_WORKERS=${DATALOADER_WORKERS:-1}
    PRECISION_ARGS="--bf16 False --fp16 True --tf32 False"
    FA2_FLAG=True
    DISABLE_FA2=1
else
    PRECISION_ARGS="--bf16 True --fp16 False --tf32 True"
    _PY=python3
    if [ -n "${TRAIN_VENV:-}" ] && [ -x "${TRAIN_VENV}/bin/python" ]; then _PY="${TRAIN_VENV}/bin/python"; fi
    HAS_FA2=$("$_PY" -c "import flash_attn; print('OK')" 2>/dev/null || echo "")
    if [ -n "$HAS_FA2" ] && [ "${DISABLE_FA2:-0}" = "0" ]; then
        FA2_FLAG=False
        DISABLE_FA2=0
    else
        FA2_FLAG=True
        DISABLE_FA2=1
    fi
    NUM_GENERATIONS=${NUM_GENERATIONS:-8}
    if [ -z "${BATCH_PER_DEVICE:-}" ]; then
        if (( ${GPU_MEM_GB:-80} < 24 )); then
            BATCH_PER_DEVICE=4
        else
            BATCH_PER_DEVICE=8
        fi
    fi
    GRAD_ACC=$(( TARGET_GLOBAL_BATCH / (NUM_DEVICES * BATCH_PER_DEVICE) ))
    DS_CONFIG=${DS_CONFIG:-scripts/zero2.json}
    if [ -z "${GEN_PER_RANK:-}" ]; then
        if (( NUM_DEVICES == 1 && ${GPU_MEM_GB:-80} < 90 )); then GEN_PER_RANK=64; else GEN_PER_RANK=128; fi
    fi
    MAX_COMPLETION_LEN=${MAX_COMPLETION_LEN:-2048}
    DATALOADER_WORKERS=${DATALOADER_WORKERS:-4}
fi
export DISABLE_FA2

SPG_PAPER=$(( 128 / NUM_DEVICES ))
SPG_MEM=$(( GEN_PER_RANK / BATCH_PER_DEVICE ))
STEPS_PER_GEN=$(( SPG_PAPER < SPG_MEM ? SPG_PAPER : SPG_MEM ))
if (( STEPS_PER_GEN == SPG_PAPER )); then PAPER_EXACT=yes; else PAPER_EXACT=no; fi

task_max_steps() {
    case "$1" in
        MedBookVQA|CVQA|Chemistry) echo 200 ;;
        InstructFollow) echo 100 ;;
        *) echo 600 ;;
    esac
}

compute_t0_steps() {
    local total=$1
    python3 -c "t0 = int(round(float('${T0_RATIO}') * int('${total}'))); print(max(0, min(t0, int('${total}') - 1)))"
}

task_model_path() {
    local tid=$1
    if [ "$tid" -eq 1 ]; then echo "$BASE_MODEL"; else echo "${MATC_CKPT_ROOT}/training/${DATASETS[$((tid - 2))]}"; fi
}

gspo_common_args() {
    echo --use_liger_kernel False \
         --deepspeed "$DS_CONFIG" \
         --prompt_path src/dataset/prompts_2.yaml \
         --remove_unused_columns False \
         --freeze_vision_tower True \
         --freeze_llm False \
         --freeze_merger True \
         $PRECISION_ARGS \
         --disable_flash_attn2 $FA2_FLAG \
         --num_generations $NUM_GENERATIONS \
         --per_device_train_batch_size $BATCH_PER_DEVICE \
         --gradient_accumulation_steps $GRAD_ACC \
         --steps_per_generation $STEPS_PER_GEN \
         --max_completion_length $MAX_COMPLETION_LEN \
         --image_min_pixels $((128 * 32 * 32)) \
         --image_max_pixels $((512 * 32 * 32)) \
         --warmup_ratio 0.1 \
         --lr_scheduler_type cosine \
         --logging_steps 1 \
         --gradient_checkpointing True \
         --report_to tensorboard \
         --lazy_preprocess True \
         --dataloader_num_workers $DATALOADER_WORKERS \
         --beta 0.0 \
         --temperature 0.8 --top_p 1.0 --top_k 0 --repetition_penalty 1.0 \
         --epsilon 3e-4 --epsilon_high 4e-4 \
         --importance_sampling_level sequence \
         --loss_type grpo \
         --seed $SEED
}

calib_common_args() {
    local ds_arg="--deepspeed $DS_CONFIG"
    local ga_arg="$GRAD_ACC"
    if [ "$IS_T4" = "1" ]; then
        ds_arg=""
        ga_arg=$(( TARGET_GLOBAL_BATCH / BATCH_PER_DEVICE ))
    fi
    echo --use_liger_kernel False \
         $ds_arg \
         --prompt_path src/dataset/prompts_2.yaml \
         --remove_unused_columns False \
         --freeze_vision_tower True \
         --freeze_llm False \
         --freeze_merger True \
         $PRECISION_ARGS \
         --disable_flash_attn2 $FA2_FLAG \
         --num_generations $NUM_GENERATIONS \
         --per_device_train_batch_size $BATCH_PER_DEVICE \
         --gradient_accumulation_steps $ga_arg \
         --steps_per_generation $STEPS_PER_GEN \
         --max_completion_length $MAX_COMPLETION_LEN \
         --image_min_pixels $((128 * 32 * 32)) \
         --image_max_pixels $((512 * 32 * 32)) \
         --warmup_ratio 0.1 \
         --lr_scheduler_type cosine \
         --logging_steps 1 \
         --gradient_checkpointing True \
         --report_to tensorboard \
         --lazy_preprocess True \
         --dataloader_num_workers $DATALOADER_WORKERS \
         --beta 0.0 \
         --temperature 0.8 --top_p 1.0 --top_k 0 --repetition_penalty 1.0 \
         --epsilon 3e-4 --epsilon_high 4e-4 \
         --importance_sampling_level sequence \
         --loss_type grpo \
         --seed $SEED
}
