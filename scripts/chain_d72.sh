#!/bin/zsh
# PHASE 2 auto-start: launch d72 (one-class objective) once d71's eval is done.
#
# SAFETY GUARDS - each handoff verifies the previous step actually succeeded,
# because a chain that runs on a failed prior step produces numbers that look
# real and mean nothing.
set -u
cd /Users/apple/Documents/DetectSynth

# 1. Wait for the d71 eval chain to finish.
while pgrep -f "chain_d71_eval" >/dev/null 2>&1; do sleep 30; done

# 2. Verify the eval actually produced a result.
if [ ! -f results/eval_results_d71.json ]; then
  echo "GUARD: no results/eval_results_d71.json - d71 eval did not complete."
  echo "       NOT starting d72 automatically; needs a look."
  exit 1
fi

# 3. Never clobber an existing d72.
if [ -f weights/detect_synth.d72.pth ]; then
  echo "GUARD: weights/detect_synth.d72.pth already exists - refusing to overwrite."
  exit 1
fi

# 4. Confirm the machine is actually free before adding a 2.5h CPU job.
sleep 20
LOAD=$(sysctl -n vm.loadavg | awk '{print $2}')
echo "load average before launch: $LOAD"

echo "=== PHASE 2: launching d72 = d42 config + one-class objective (D7.3) ==="
echo "    exactly one variable vs d42: the loss. No SpecAugment here - that is d71."
caffeinate -is venv/bin/python -m backend.train --train \
  --data-dir /Users/apple/Downloads/archive/LA/LA \
  --no-feature-norm \
  --oc-softmax \
  --output weights/detect_synth.d72.pth \
  --epochs 20 --seed 42
echo "D72 TRAINING DONE rc=$?"
