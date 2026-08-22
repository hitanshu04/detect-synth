#!/bin/zsh
# Auto-eval d72 once its training completes, then run the 3-way comparison.
#
# STOPS THERE ON PURPOSE. d73 (reverb) is meant to layer on whichever model
# WINS, and that is not known until these evals land. Chaining it blindly would
# repeat the attribution mistake that made d51 and d62 uninterpretable.
set -u
cd /Users/apple/Documents/DetectSynth
LOG=logs/train_d72.log

# Wait for the d72 chain (guard + training) to finish entirely.
while pgrep -f "chain_d72.sh" >/dev/null 2>&1; do sleep 30; done

if grep -q "GUARD:" "$LOG" 2>/dev/null; then
  echo "GUARD tripped upstream - d72 never started. Nothing to evaluate."
  exit 1
fi
if ! grep -q "TRAINING COMPLETE" "$LOG" 2>/dev/null; then
  echo "GUARD: d72 exited WITHOUT completing - not evaluating. Tail:"
  tail -5 "$LOG"
  exit 1
fi
if [ ! -f weights/detect_synth.d72.pth.meta.json ]; then
  echo "GUARD: no feature sidecar beside d72 - refusing (D7.4)."
  exit 1
fi

echo "=== d72 training complete; evaluating on unseen attacks A07-A19 ==="
caffeinate -is venv/bin/python evaluate.py \
  --data-dir /Users/apple/Downloads/archive/LA/LA \
  --weights weights/detect_synth.d72.pth \
  --out results/eval_results_d72.json \
  --cache results/eval_scores_d72.npz
echo "D72 EVAL DONE rc=$?"

# Per-attack comparison with bootstrap CIs, both candidates vs the d42 baseline.
for cand in d71 d72; do
  if [ -f "results/eval_results_${cand}.json" ]; then
    echo "=== ${cand} vs d42 (per-attack, bootstrap 95% CI) ==="
    venv/bin/python compare_evals.py \
      --baseline results/eval_results_d42.json \
      --candidate "results/eval_results_${cand}.json" \
      --baseline-scores results/eval_scores_d42.npz \
      --candidate-scores "results/eval_scores_${cand}.npz" \
      --bootstrap 200 \
      --out "results/eval_comparison_d42_vs_${cand}.json"
  fi
done
echo "PIPELINE COMPLETE"
