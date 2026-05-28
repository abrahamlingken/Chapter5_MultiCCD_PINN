#!/usr/bin/env bash
set -euo pipefail

# Engineering-15 six CCD-configuration Gao-noise robustness sweep.
#
# Fixed model:
#   joint_v67_formal_grid12_ccd30_i4x64_forwardpinn
#   REF_FORWARD_PINN_DATASET
#   lambda_measurement=20, lambda_pde=0.25, lambda_bc=0.5,
#   lambda_i_negative=0.05
#
# Sweep:
#   six detector configurations, Gao noise labels 0..10 step 1, seeds 0..2.
#
# Example:
#   bash docs/commands/run_joint_inverse_engineering15_six_config_gao_noise0to10_cloud.sh
#   RESUME_COMPLETED=0 bash docs/commands/run_joint_inverse_engineering15_six_config_gao_noise0to10_cloud.sh

cd "$(dirname "$0")/../.."
mkdir -p docs/logs

CASE_NAME="${CASE_NAME:-TH_A_PureAbsorption}"
PYTHON="${PYTHON:-python}"
QUALITY="${QUALITY:-joint_v67_formal_grid12_ccd30_i4x64_forwardpinn}"
REFERENCE_NAME="${REFERENCE_NAME:-REF_FORWARD_PINN_DATASET}"
FORWARD_RUN="${FORWARD_RUN:-Results/Chapter5_Forward_Formal/TH_A_PureAbsorption/formal_fixbc2_v67_v63_nboundary2x_local/seed_000}"
RESULTS_ROOT="${RESULTS_ROOT:-Results/Chapter5_Inverse_Engineering15_SixConfig_GaoNoise0to10_Lmea20}"
NOISE_SEED_BASE="${NOISE_SEED_BASE:-123}"
RESUME_COMPLETED="${RESUME_COMPLETED:-1}"

LAMBDA_MEASUREMENT="${LAMBDA_MEASUREMENT:-20.0}"
LAMBDA_PDE="${LAMBDA_PDE:-0.25}"
LAMBDA_BC="${LAMBDA_BC:-0.5}"
LAMBDA_I_NEGATIVE="${LAMBDA_I_NEGATIVE:-0.05}"

CONFIG_LABELS=(
  "ccd28"
  "ccd123789"
  "ccd25811"
  "ccdall12"
  "eng15_ccd2581114"
  "eng15_all15"
)

CONFIG_DISPLAYS=(
  "CCD(2)(8)"
  "CCD(1)(2)(3)(7)(8)(9)"
  "CCD(2)(5)(8)(11)"
  "12 side CCDs"
  "CCD(2)(5)(8)(11)(14), no z=0"
  "15 CCDs, no z=0"
)

CONFIG_PRESETS=(
  "GI_CURRENT18_CCD28_30x30_FOV120_BOUNDARY"
  "GI_CURRENT18_CCD123789_30x30_FOV120_BOUNDARY"
  "GI_CURRENT18_CCD25811_30x30_FOV120_BOUNDARY"
  "GI_HIGH_INFO_12DET_30x30_FOV120_BOUNDARY"
  "GI_ENGINEERING15_CCD2581114_30x30_FOV120_BOUNDARY"
  "GI_ENGINEERING15_ALL15_30x30_FOV120_BOUNDARY"
)

NOISE_LEVELS=(0 1 2 3 4 5 6 7 8 9 10)
SEED_INDICES=(0 1 2)

seed_dir() {
  printf "seed_%03d" "$1"
}

noise_label() {
  printf "noise%02d" "$1"
}

run_if_needed() {
  local run_name="$1"
  local seed="$2"
  local log_path="$3"
  shift 3

  local summary_path="${RESULTS_ROOT}/${CASE_NAME}/${run_name}/$(seed_dir "${seed}")/joint_inverse_summary.json"
  if [[ "${RESUME_COMPLETED}" == "1" && -s "${summary_path}" ]]; then
    echo "[skip] ${run_name} seed=${seed}: ${summary_path} already exists"
    return 0
  fi

  echo "[run] ${run_name} seed=${seed}"
  "$@" > "${log_path}" 2>&1
}

echo "[start] Engineering-15 six-config Gao-noise sweep 0..10 step 1"
echo "[config] case=${CASE_NAME}"
echo "[config] python=${PYTHON}"
echo "[config] quality=${QUALITY}"
echo "[config] reference=${REFERENCE_NAME}"
echo "[config] forward_run=${FORWARD_RUN}"
echo "[config] results_root=${RESULTS_ROOT}"
echo "[config] noise_model=gao_multiplicative noise_levels=0..10 seed_indices=0,1,2 noise_seed=${NOISE_SEED_BASE}+seed"
echo "[config] loss_weights measurement/pde/bc/i_negative=${LAMBDA_MEASUREMENT}/${LAMBDA_PDE}/${LAMBDA_BC}/${LAMBDA_I_NEGATIVE}"
echo "[config] started=$(date '+%Y-%m-%d %H:%M:%S')"

"${PYTHON}" -m py_compile \
  Current/Configs/detector_presets.py \
  Current/Configs/inverse_quality.py \
  Current/Training/train_3d_thermal_inverse_joint.py \
  Current/Evaluation/generate_ccd_synthetic_dataset.py \
  Current/Utils/inverse_measurement_io.py

if [[ ! -d "${FORWARD_RUN}" ]]; then
  echo "[error] Forward PINN run directory not found: ${FORWARD_RUN}" >&2
  exit 2
fi

for idx in "${!CONFIG_PRESETS[@]}"; do
  preset="${CONFIG_PRESETS[$idx]}"
  label="${CONFIG_LABELS[$idx]}"
  display="${CONFIG_DISPLAYS[$idx]}"

  echo "[prepare] ${display}: ${preset}"
  "${PYTHON}" -m Current.Evaluation.generate_ccd_synthetic_dataset \
    --observation-backend boundary_detector \
    --detector-preset "${preset}" \
    --case "${CASE_NAME}" \
    --model-path "${FORWARD_RUN}" \
    --model-load-preference state_dict \
    --output-mode normalized_firstpass \
    --contract-mode report_only \
    --source-intensity-array raw \
    --outdir "Artifacts/CCD_Synthetic/${CASE_NAME}/${preset}" \
    > "docs/logs/engineering15_six_config_prepare_forwardpinn_${label}.log" 2>&1

  for noise in "${NOISE_LEVELS[@]}"; do
    nlabel="$(noise_label "${noise}")"
    for seed in "${SEED_INDICES[@]}"; do
      noise_seed=$((NOISE_SEED_BASE + seed))
      run_name="joint_v67_i4x64_grid12_forwardpinn_engineering15_${label}_lmea20_${nlabel}_gao"
      log_path="docs/logs/${run_name}_seed$(printf '%03d' "${seed}").log"
      run_if_needed "${run_name}" "${seed}" "${log_path}" \
        "${PYTHON}" -m Current.Training.train_3d_thermal_inverse_joint \
          --case "${CASE_NAME}" \
          --quality "${QUALITY}" \
          --detector-preset "${preset}" \
          --reference-name "${REFERENCE_NAME}" \
          --noise-level "${noise}" \
          --noise-model gao_multiplicative \
          --noise-seed "${noise_seed}" \
          --results-root "${RESULTS_ROOT}" \
          --run-name "${run_name}" \
          --seed-index "${seed}" \
          --lambda-measurement "${LAMBDA_MEASUREMENT}" \
          --lambda-pde "${LAMBDA_PDE}" \
          --lambda-bc "${LAMBDA_BC}" \
          --lambda-i-negative "${LAMBDA_I_NEGATIVE}" \
          --execute-training
    done
  done
done

echo "[done] Engineering-15 six-config Gao-noise sweep completed."
echo "[done] finished=$(date '+%Y-%m-%d %H:%M:%S')"
