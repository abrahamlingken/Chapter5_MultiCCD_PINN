#!/usr/bin/env bash
set -euo pipefail

# Export detector-ray measurements from the selected pure-absorption forward PINN,
# then run the joint inverse model against those PINN-predicted measurements.
#
# Override any variable from the shell, for example:
#   DETECTOR_PRESET=GI_HIGH_INFO_12DET_30x30_FOV120_BOUNDARY bash docs/commands/run_joint_inverse_pure_absorption_forwardpinn_measurements.sh

cd "$(dirname "$0")/../.."
mkdir -p docs/logs

CASE="${CASE:-TH_A_PureAbsorption}"
FORWARD_RUN="${FORWARD_RUN:-Results/Chapter5_Forward_Formal/TH_A_PureAbsorption/formal_fixbc2_v67_v63_nboundary2x_local/seed_000}"
DETECTOR_PRESET="${DETECTOR_PRESET:-GI_HIGH_INFO_18DET_30x30_FOV120_ZDIAG020508_BOUNDARY}"
QUALITY="${QUALITY:-joint_v67_formal_grid12_ccd30_i4x64_forwardpinn}"
RESULTS_ROOT="${RESULTS_ROOT:-Results/Chapter5_Inverse_ForwardPINNMeasurements}"
RUN_NAME="${RUN_NAME:-joint_v67_i4x64_grid12_forwardpinn_${DETECTOR_PRESET}_noise00}"
SEED_INDEX="${SEED_INDEX:-0}"
NOISE_LEVEL="${NOISE_LEVEL:-0.0}"
NOISE_MODEL="${NOISE_MODEL:-gao_multiplicative}"
NOISE_SEED="${NOISE_SEED:-123}"

echo "[prepare] exporting forward-PINN detector measurements"
python -m Current.Evaluation.generate_ccd_synthetic_dataset \
  --observation-backend boundary_detector \
  --case "${CASE}" \
  --detector-preset "${DETECTOR_PRESET}" \
  --model-path "${FORWARD_RUN}" \
  --model-load-preference state_dict \
  --output-mode normalized_firstpass \
  --contract-mode report_only \
  --source-intensity-array raw \
  > "docs/logs/prepare_forwardpinn_measurements_${DETECTOR_PRESET}.log" 2>&1

echo "[train] joint inverse with REF_FORWARD_PINN_DATASET"
python -m Current.Training.train_3d_thermal_inverse_joint \
  --case "${CASE}" \
  --quality "${QUALITY}" \
  --detector-preset "${DETECTOR_PRESET}" \
  --reference-name REF_FORWARD_PINN_DATASET \
  --noise-level "${NOISE_LEVEL}" \
  --noise-model "${NOISE_MODEL}" \
  --noise-seed "${NOISE_SEED}" \
  --execute-training \
  --results-root "${RESULTS_ROOT}" \
  --run-name "${RUN_NAME}" \
  --seed-index "${SEED_INDEX}" \
  > "docs/logs/${RUN_NAME}.log" 2>&1

echo "[done] ${RESULTS_ROOT}/${CASE}/${RUN_NAME}/seed_$(printf '%03d' "${SEED_INDEX}")"
