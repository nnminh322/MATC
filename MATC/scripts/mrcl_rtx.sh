#!/usr/bin/env bash
# One independent vLLM engine per data-parallel trainer. No separate inference GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
export GPUS=${GPUS:-1}
export DATA_DIR=${DATA_DIR:-data}
export BACKBONE=q3-4b
if [[ "$GPUS" != 1 && "$GPUS" != 2 ]]; then
    echo "Set GPUS=1 or GPUS=2" >&2
    exit 2
fi
mode=${1:-speed}
if (( $# )); then shift; fi
for flag in "$@"; do
    case "$flag" in
        --rtx96)
            export OUT=${OUT:-runs/mrcl-rtx96-${GPUS}gpu}
            export METHODS=${METHODS:-matc}
            ;;
        --engine*|--data-dir*) echo "Use DATA_DIR and the vLLM backend" >&2; exit 2;;
    esac
done
export OUT=${OUT:-runs/mrcl-vllm-${GPUS}gpu}
case "$mode" in
    speed)
        runner=(python)
        if [[ "$GPUS" == 2 ]]; then
            runner=(python -m torch.distributed.run --standalone --nproc_per_node=2)
        fi
        exec "${runner[@]}" run.py speed --engine vllm --download --data-dir "$DATA_DIR" \
            --speed-tasks MedBookVQA Navigation We-Math2 Puzzle FinMME "$@"
        ;;
    train)
        exec bash scripts/mrcl_full.sh --engine vllm "$@"
        ;;
    *) echo "Usage: GPUS=1 bash scripts/mrcl_rtx.sh speed|train [options]" >&2; exit 2 ;;
esac
