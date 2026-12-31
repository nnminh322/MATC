#!/usr/bin/env bash
# Called under the same timeout as training. Only fit data may affect the schedule.
set -euo pipefail
cd "$(dirname "$0")/.."
plan="${OUT:?}/budget.json"
probe=(--short-mrcl --fast-fit --timed-steps 1 --budget-file "$plan")
if [[ ${1:-} == turbo ]]; then
    probe+=(--fast-rollout --batch-sampling)
fi
if [[ ! -s "$plan" ]]; then
    bash scripts/mrcl_rtx.sh speed "${probe[@]}"
fi
read -r steps kernel below sampling < <(python - "$plan" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1]))
print(cfg["short_steps"], "shared" if cfg["fast_fit"] else "standard", int(cfg["below_224"]), int(cfg.get("batch_sampling",False)))
PY
)
if [[ "$below" == 1 ]]; then
    echo "WARNING: 224 scheduled steps may exceed the time window even with this kernel." >&2
fi
flags=(--short-mrcl --short-steps "$steps")
if [[ "$kernel" == shared ]]; then flags+=(--fast-fit); fi
if [[ ${1:-} == turbo ]]; then
    flags+=(--fast-rollout)
    if [[ "$sampling" == 1 ]]; then flags+=(--batch-sampling); fi
    echo "Batched sampling: $sampling. Check target_margin_minutes in $plan for 504/602 steps."
fi
echo "Locked schedule: $steps retained steps, $kernel fit. See $plan"
exec bash scripts/mrcl_full.sh --engine vllm "${flags[@]}"
