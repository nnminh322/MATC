#!/bin/bash
# Shared configuration for the IAT-CL pipeline (Qwen3-VL-2B, MRCL 5 tasks).
# Every value can be overridden from the environment, e.g.  LR=2e-5 bash scripts/IAT-CL/run_iat.sh

MODEL_TAG=${MODEL_TAG:-Qwen3-VL-2B}
METHOD_TAG=${METHOD_TAG:-IAT-CL}
export IAT_CKPT_ROOT=${IAT_CKPT_ROOT:-./checkpoints/${MODEL_TAG}/${METHOD_TAG}}
export IAT_RES_ROOT=${IAT_RES_ROOT:-./results/${MODEL_TAG}/${METHOD_TAG}}

# ---- method hyper-parameters (untuned defaults, see proposal Sec. 5) ----
DENSITY=${DENSITY:-0.10}          # ticket size per tensor per task (fraction of the tensor)
LAM=${LAM:-1.0}                   # lambda in score = b~ - lambda r~
SELECT_MODE=${SELECT_MODE:-ias}   # ias | benefit (FISH-like) | risk (TaLoS-like) | random  -- the last three are ablations
RANKING=${RANKING:-per_tensor}    # per_tensor (as CPO) | global (lets IAT choose which modules get capacity)
DUMP_STEPS=${DUMP_STEPS:-25,50,100,200,400,600}   # fp32 ticket trajectory for E2 ("" disables); step 0 + last always saved
LR=${LR:-1e-5}                    # sparse training lr (GSPO full-model baseline uses 5e-6)
CALIB_STEPS=${CALIB_STEPS:-16}    # N_cal optimizer steps at lr=0
FISHER_SAMPLES=${FISHER_SAMPLES:-256}
SEED=${SEED:-42}             # HF default seed, same as the GSPO/CPO scripts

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
    echo "======================================================================"
    echo ">>> [PHÁT HIỆN GPU TESLA T4] Áp dụng cấu hình tối ưu chống OOM cho Tesla T4:"
    echo "    - Precision: FP16=True, BF16=False, TF32=False (tránh lỗi Ampere)"
    echo "    - Flash-Attention: Tắt (T4 không hỗ trợ FA2)"
    echo "    - DeepSpeed: ZeRO-2 (chuẩn theo yêu cầu của CalibGRPOTrainer)"
    echo "    - Micro-Batch/Dev: $BATCH_PER_DEVICE | Num Generations: $NUM_GENERATIONS"
    echo "    - Gradient Accumulation: $GRAD_ACC (Bảo toàn chuẩn Global Batch = $(( NUM_DEVICES * BATCH_PER_DEVICE * GRAD_ACC )))"
    echo "    - Max Completion Length: $MAX_COMPLETION_LEN (chống OOM KV Cache trên 15GB VRAM)"
    echo "    - Dataloader Workers: $DATALOADER_WORKERS (chống fork cạn RAM 30GB)"
    echo "======================================================================"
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

task_max_steps() {   # same schedule as gspo.sh
    case "$1" in
        MedBookVQA|CVQA|Chemistry) echo 200 ;;
        InstructFollow) echo 100 ;;
        *) echo 600 ;;
    esac
}

task_model_path() {  # model that task $1 starts from ($1 = TASK_ID, 1-based)
    local tid=$1
    if [ "$tid" -eq 1 ]; then echo "$BASE_MODEL"; else echo "${IAT_CKPT_ROOT}/training/${DATASETS[$((tid - 2))]}"; fi
}

# GSPO arguments shared by the calibration pass and the sparse training run.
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

calib_args() {
    local ds_arg="--deepspeed $DS_CONFIG"
    local ga_arg="$GRAD_ACC"
    if [ "$IS_T4" = "1" ]; then
        ds_arg=""
        # For 1 GPU on T4, scale GA to keep exact same effective step batch (256 completions/step)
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
