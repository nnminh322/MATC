#!/usr/bin/env bash
# One bounded run. A retry in this directory shares the original deadline.
set -euo pipefail
cd "$(dirname "$0")/.."
root=${MATC_ROOT:-/data/matc}
export HF_HOME=${HF_HOME:-"$root/hf_cache"}
export DATA_DIR=${DATA_DIR:-"$root/data"}
preset=mrcl-15h-2gpu
runner=(bash scripts/mrcl_full.sh --engine vllm --short-mrcl)
if [[ ${1:-} == turbo ]]; then
    preset=mrcl-15h-turbo-2gpu
    runner=(bash scripts/mrcl_auto.sh turbo)
    shift
elif [[ ${1:-} == auto ]]; then
    preset=mrcl-15h-auto-2gpu
    runner=(bash scripts/mrcl_auto.sh)
    shift
fi
export OUT=${MATC_SHORT_OUT:-"$root/runs/$preset"}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export GPUS=2 BACKBONE=q3-4b METHODS=matc SEEDS=42
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF
if [[ -x "$root/.venv-vllm/bin/python" ]]; then
    export PATH="$root/.venv-vllm/bin:$PATH"
fi
if (( $# != 0 )); then echo "Usage: bash scripts/mrcl_15h.sh [auto|turbo]" >&2; exit 2; fi
command -v timeout >/dev/null || { echo "GNU timeout is required" >&2; exit 2; }
command -v flock >/dev/null || { echo "flock is required" >&2; exit 2; }
mkdir -p "$OUT"
if [[ -s "$OUT/table-s42.md" ]]; then
    echo "Completed: $OUT/table-s42.md"
    exit 0
fi
exec 9>"$OUT/.run.lock"
flock -n 9 || { echo "Another run already owns $OUT" >&2; exit 2; }
# The clock includes setup, downloads and time between retries.
deadline_file="$OUT/deadline.epoch"
if [[ ! -e "$deadline_file" ]]; then
    echo "$(( $(date +%s) + 54000 ))" > "$deadline_file.tmp"
    mv "$deadline_file.tmp" "$deadline_file"
fi
read -r deadline < "$deadline_file"
[[ "$deadline" =~ ^[0-9]{10}$ ]] || { echo "Invalid deadline" >&2; exit 2; }
# Ask for a clean stop at 14h55. TERM at 14h58 and KILL 60s later if needed.
export MATC_SHORT_STOP_AT=$((deadline - 300))
remaining=$((deadline - $(date +%s) - 120))
if (( remaining <= 180 )); then
    echo "15h window exhausted. Retained checkpoints are in $OUT" >&2
    exit 124
fi
echo "MRCL $preset · 2 GPUs · MATC seed 42 · output $OUT · timeout in ${remaining}s"
set +e
timeout --kill-after=60s "${remaining}s" "${runner[@]}" \
    2>&1 | tee -a "$OUT/console.log"
status=$?
set -e
if (( status != 0 )); then
    echo "Run stopped (status $status). Inspect $OUT/console.log. Only completed rows are valid." >&2
    exit "$status"
fi
echo "Result: $OUT/table-s42.md"
