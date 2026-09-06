#!/usr/bin/env bash
set -euo pipefail
cd /home/caolindong/projects/mobileposer
export PYTHONUNBUFFERED=1
W3=experiments/week3_pos_rsb
LOG=$W3/outputs/logs/haar
echo "[$(date -Is)] eval step1"
python $W3/eval.py --no-ablation --config $W3/configs/haar.yaml --device cuda:3 \
  2>&1 | tee "$LOG/eval_step1.log"
echo "[$(date -Is)] eval step2"
python $W3/eval_step2.py --config $W3/configs/haar.yaml --device cuda:3 \
  2>&1 | tee "$LOG/eval_step2.log"
echo "[$(date -Is)] eval step3"
python $W3/eval_step3.py --config $W3/configs/haar.yaml --device cuda:3 \
  2>&1 | tee "$LOG/eval_step3.log"
echo "[$(date -Is)] Haar cascade eval done"
