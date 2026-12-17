#!/usr/bin/env bash
# Train ACT on the simulated wiping dataset (scripts/make_sim_dataset.py).
#
# The validation episodes (UMI 34-43, never augmented) are the last episodes of
# the dataset; LeRobot's eval_split holds out the last ceil(n * split) episodes,
# so the split is chosen to hold out exactly those. Eval loss on them is logged
# every EVAL_STEPS. Log: $OUT/train.log (parsed by scripts/plot_training.py).
#
#   bash scripts/train_act.sh                  # defaults below
#   STEPS=2000 BATCH=8 bash scripts/train_act.sh   # smoke test
set -euo pipefail
cd "$(dirname "$0")/.."

DATA=${DATA:-$HOME/data/kinova_umi/lerobot/sim_wipe_kinova}
STEPS=${STEPS:-40000}
BATCH=${BATCH:-32}
EVAL_STEPS=${EVAL_STEPS:-1000}
SAVE_FREQ=${SAVE_FREQ:-5000}
LOG_FREQ=${LOG_FREQ:-50}
DEVICE=${DEVICE:-cuda}
WORKERS=${WORKERS:-8}
RUN=${RUN:-act_wipe_sim}
OUT=${OUT:-outputs/train/$RUN}
PY=${PY:-python}

SPLIT=$($PY - "$DATA" <<'EOF'
import json, sys
info = json.load(open(f"{sys.argv[1]}/meta/info.json"))
n = info["total_episodes"]
lo, hi = map(int, info["splits"]["validation"].split(":"))
assert hi == n, "validation episodes must be last"
print(f"{(hi - lo - 0.5) / n:.6f}")
EOF
)
echo "dataset $DATA, eval_split $SPLIT"

mkdir -p "$(dirname "$OUT")"
rm -rf "$OUT"
lerobot-train \
  --dataset.repo_id=local/sim_wipe_kinova \
  --dataset.root="$DATA" \
  --dataset.eval_split="$SPLIT" \
  --policy.type=act \
  --policy.device="$DEVICE" \
  --policy.push_to_hub=false \
  --policy.chunk_size=50 \
  --policy.n_action_steps=25 \
  --batch_size="$BATCH" \
  --steps="$STEPS" \
  --eval_steps="$EVAL_STEPS" \
  --save_freq="$SAVE_FREQ" \
  --log_freq="$LOG_FREQ" \
  --num_workers="$WORKERS" \
  --env_eval_freq=0 \
  --trackio.enable=false \
  --job_name="$RUN" \
  --output_dir="$OUT" 2>&1 | tee "$OUT.log"
mv "$OUT.log" "$OUT/train.log"
