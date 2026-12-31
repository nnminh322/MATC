#!/usr/bin/env bash
# One host. Run matched methods serially, split a global batch over N GPUs.
set -euo pipefail
cd "$(dirname "$0")/.."
read -r -a methods <<< "${METHODS:-matc text recal raw2 answer dense}"
read -r -a seeds <<< "${SEEDS:-42}"
gpus=${GPUS:-1}
backbone=${BACKBONE:-q3-4b}
root=${OUT:-runs/mrcl-full-$backbone}
data=${DATA_DIR:-data}
mkdir -p "$root"
base=(--benchmark mrcl --profile full --backbone "$backbone" --data-dir "$data")
for flag in "$@"; do
  case "$flag" in
    --output-dir*|--method*|--seed*|--profile*|--benchmark*|--backbone*|--data-dir*|--resume*|--download*)
      echo "Set METHODS, SEEDS, OUT, DATA_DIR and BACKBONE via environment" >&2; exit 2;;
  esac
done
runner=(python)
if (( gpus>1 )); then
  runner=(python -m torch.distributed.run --standalone --nproc_per_node="$gpus")
fi
for method in "${methods[@]}"; do
  python run.py plan "${base[@]}" --method "$method" "$@" >/dev/null
done
python run.py data --benchmark mrcl --data-dir "$data"
all=()
for seed in "${seeds[@]}"; do
  done_runs=()
  for method in "${methods[@]}"; do
    dest="$root/$method-s$seed"
    output=(--output-dir "$dest")
    if [[ -f "$dest/config.json" ]]; then output+=(--resume); fi
    "${runner[@]}" run.py train "${base[@]}" --method "$method" --seed "$seed" \
      "${output[@]}" "$@"
    done_runs+=("$dest")
    all+=("$dest")
    python run.py table "${done_runs[@]}" --out "$root/table-s$seed.md"
  done
  python run.py table "${all[@]}" --out "$root/table.md"
done
