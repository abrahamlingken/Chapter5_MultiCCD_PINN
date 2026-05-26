#!/usr/bin/env bash
set -euo pipefail

cd ~/Chapter5_MultiCCD_PINN
mkdir -p docs/logs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python -m Current.Training.train_3d_thermal_forward \
  --case TH_A_PureAbsorption \
  --quality formal_fixbc2_v67_pure_absorption_forward \
  --execute-training \
  --results-root Results/Chapter5_Forward_Formal \
  --run-name formal_fixbc2_v67_pure_absorption_forward \
  --output-layout formal_candidate \
  --seed-index 0 \
  --residual-chunk-size 1024 \
  --save-stage-checkpoints \
  --boundary-monitor-samples 4000 \
  > docs/logs/stage2a_formal_forward_training_v67_pure_absorption_forward.log 2>&1
