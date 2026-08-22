#!/bin/zsh
# Wait for the d71 training PID to exit, verify it COMPLETED (not crashed),
# then launch the held-out eval on unseen attacks A07-A19.
# Guarded on purpose: evaluating a crashed run produces a number that looks
# real and means nothing.
set -u
cd /Users/apple/Documents/DetectSynth
PID=26766
LOG=logs/train_d71.log

while kill -0 "$PID" 2>/dev/null; do sleep 30; done

if ! grep -q "TRAINING COMPLETE" "$LOG"; then
  echo "GUARD: d71 exited WITHOUT completing - not evaluating. Tail:"
  tail -5 "$LOG"
  exit 1
fi

if [ ! -f weights/detect_synth.d71.pth.meta.json ]; then
  echo "GUARD: no feature sidecar beside d71 - refusing (D7.4)."
  exit 1
fi

echo "d71 training complete; starting eval on unseen attacks A07-A19"
caffeinate -is venv/bin/python evaluate.py \
  --data-dir /Users/apple/Downloads/archive/LA/LA \
  --weights weights/detect_synth.d71.pth \
  --out results/eval_results_d71.json \
  --cache results/eval_scores_d71.npz
echo "EVAL DONE rc=$?"
