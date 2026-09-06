#!/usr/bin/env bash
# Haar SO(3) retrain + cascade eval. Does not touch Euler live checkpoints.
set -euo pipefail
ROOT=/home/caolindong/projects/mobileposer
cd "$ROOT"
export PYTHONUNBUFFERED=1
W3=experiments/week3_pos_rsb
W2=experiments/week2_rot_ext
LOG=$W3/outputs/logs/haar
mkdir -p "$LOG" "$W2/outputs/logs/haar"

echo "[$(date -Is)] build week3 Haar norm_stats"
python $W3/dataset/build_amass.py --config $W3/configs/haar.yaml --skip-index \
  2>&1 | tee "$LOG/build_amass.log"

echo "[$(date -Is)] train week3 pos (cuda:3) + week2 dual (cuda:4)"
python $W3/train.py --config $W3/configs/haar.yaml --device cuda:3 \
  2>&1 | tee "$LOG/train_step1.log" &
PID1=$!
python $W2/train_dual.py --config $W2/configs/haar.yaml --device cuda:4 \
  2>&1 | tee "$W2/outputs/logs/haar/train_dual.log" &
PID2=$!
wait $PID1
echo "[$(date -Is)] week3 train exit $?"
wait $PID2
echo "[$(date -Is)] week2 dual train exit $?"

test -f $W3/outputs/checkpoints/haar/best_joint_acc.pt
test -f $W2/outputs/checkpoints/haar/best_rot_err_dual.pt

echo "[$(date -Is)] eval step1"
python $W3/eval.py --no-ablation --config $W3/configs/haar.yaml --device cuda:3 \
  2>&1 | tee "$LOG/eval_step1.log"
echo "[$(date -Is)] eval step2"
python $W3/eval_step2.py --config $W3/configs/haar.yaml --device cuda:3 \
  2>&1 | tee "$LOG/eval_step2.log"
echo "[$(date -Is)] eval step3"
python $W3/eval_step3.py --config $W3/configs/haar.yaml --device cuda:3 \
  2>&1 | tee "$LOG/eval_step3.log"
echo "[$(date -Is)] Haar cascade done"
