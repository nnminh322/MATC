#!/usr/bin/env bash
# Only the speed command is invoked. The 15h projection is for a later run.
set -euo pipefail
cd "$(dirname "$0")/.."
root=${MATC_ROOT:-/data/matc}
export HF_HOME=${HF_HOME:-"$root/hf_cache"}
export DATA_DIR=${DATA_DIR:-"$root/data"}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export GPUS=2
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF MATC_SHORT_STOP_AT
if [[ -x "$root/.venv-vllm/bin/python" ]]; then
    export PATH="$root/.venv-vllm/bin:$PATH"
fi
if (( $# != 0 )); then echo "Usage: bash scripts/mrcl_kernel_bench.sh" >&2; exit 2; fi
mkdir -p "$root/runs"
dest=$(mktemp -d "$root/runs/fit-kernels-XXXXXXXX")
echo "Benchmark only. Logs and report in $dest"
bash scripts/mrcl_rtx.sh speed --short-mrcl --fast-rollout \
    --timed-steps "${TIMED_STEPS:-1}" --kernel-report "$dest/report.json" \
    2>&1 | tee "$dest/benchmark.log"
echo "Report: $dest/report.json"
