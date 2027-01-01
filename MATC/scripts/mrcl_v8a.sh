#!/usr/bin/env bash
# The default action can never start a main run.
set -euo pipefail
cd "$(dirname "$0")/.."
root=${MATC_ROOT:-/data/matc}
export HF_HOME=${HF_HOME:-"$root/hf_cache"}
export DATA_DIR=${DATA_DIR:-"$root/data"}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export MALLOC_ARENA_MAX=2
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF MATC_SHORT_STOP_AT
if [[ -x "$root/.venv-vllm/bin/python" ]]; then
    export PATH="$root/.venv-vllm/bin:$PATH"
fi
# Refuse a shared card without stopping or modifying any other jobs.
if [[ ${1:-bench} == bench || ${1:-bench} == train ]]; then
    python -m scripts.v7.v8_preflight
fi
mkdir -p "$root/runs"
if (( $# > 1 )); then echo "Usage: bash scripts/mrcl_v8a.sh bench|train" >&2; exit 2; fi
runner=(python -m torch.distributed.run --standalone --nproc_per_node=2 run.py)
args=(--method v8a --engine vllm --benchmark mrcl --profile full --backbone q3-4b
      --download --workers 1 --data-dir "$DATA_DIR" --seed "${SEED:-42}"
      --kv-gib "${KV_GIB:-14}" --gen-batch "${GEN_BATCH:-96}"
      --micro-batch "${MICRO_BATCH:-4}" --micro-tokens "${MICRO_TOKENS:-4096}")
case "${1:-bench}" in
    bench)
        dest=$(mktemp -d "$root/runs/v8a-bench-XXXXXXXX")
        echo "V8-A benchmark only. Output: $dest"
        df -h "$dest"
        free -h
        "${runner[@]}" speed "${args[@]}" --output-dir "$dest" --speed-tasks "${TASK:-Navigation}" \
            2>&1 | tee "$dest/benchmark.log"
        echo "Report: $dest/report.json"
        ;;
    train)
        dest=${V8_OUT:-"$root/runs/v8a-4b-s${SEED:-42}"}
        mkdir -p "$dest"
        if [[ -f "$dest/config.json" ]]; then args+=(--resume); fi
        "${runner[@]}" train "${args[@]}" --output-dir "$dest" 2>&1 | tee -a "$dest/train.log"
        python run.py table "$dest" --out "$dest/table.md"
        ;;
    *) echo "Usage: bash scripts/mrcl_v8a.sh bench|train" >&2; exit 2 ;;
esac
