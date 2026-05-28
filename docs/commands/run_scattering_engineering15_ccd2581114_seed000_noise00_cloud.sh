#!/usr/bin/env bash
set -euo pipefail

# Single-seed scattering inverse check for the latest selected engineering
# detector combination CCD(2,5,8,11,14).  This intentionally does not run the
# discarded 15CCD option.
#
# Cases:
#   TH_B: kappa=0.5, sigma_s=4.5, g=0.0
#   TH_C: kappa=0.5, sigma_s=4.5, g=0.8
#
# Inverse setting:
#   detector: GI_ENGINEERING15_CCD2581114_30x30_FOV120_BOUNDARY
#   seed_index: 0
#   noise_level: 0
#   lambda_measurement: 20

PROJECT_ROOT="${PROJECT_ROOT:-$HOME/Chapter5_MultiCCD_PINN}"
cd "${PROJECT_ROOT}"
mkdir -p docs/logs

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

PYTHON="${PYTHON:-python}"
SEED_INDEX="${SEED_INDEX:-0}"
NOISE_LEVEL="${NOISE_LEVEL:-0}"
NOISE_MODEL="${NOISE_MODEL:-relative_gaussian}"
NOISE_SEED="${NOISE_SEED:-123}"
DETECTOR_PRESET="${DETECTOR_PRESET:-GI_ENGINEERING15_CCD2581114_30x30_FOV120_BOUNDARY}"
RESULTS_ROOT="${RESULTS_ROOT:-Results/Chapter5_Inverse_Scattering_Engineering15_CCD2581114_Noise00}"
RESUME_COMPLETED="${RESUME_COMPLETED:-1}"
RUN_FORWARD_IF_MISSING="${RUN_FORWARD_IF_MISSING:-1}"

LAMBDA_MEASUREMENT="${LAMBDA_MEASUREMENT:-20.0}"
LAMBDA_PDE="${LAMBDA_PDE:-0.25}"
LAMBDA_BC="${LAMBDA_BC:-0.5}"
LAMBDA_I_NEGATIVE="${LAMBDA_I_NEGATIVE:-0.05}"

N_COLL="${N_COLL:-14336}"
N_BOUNDARY="${N_BOUNDARY:-26624}"
MEASUREMENT_BATCH_SIZE="${MEASUREMENT_BATCH_SIZE:-8192}"
INVERSE_RESIDUAL_CHUNK_SIZE="${INVERSE_RESIDUAL_CHUNK_SIZE:-1024}"
SCATTERING_EVAL_CHUNK_SIZE="${SCATTERING_EVAL_CHUNK_SIZE:-65536}"

echo "[start] engineering15 CCD(2,5,8,11,14) scattering seed000 noise00"
echo "[config] project_root=${PROJECT_ROOT}"
echo "[config] python=${PYTHON}"
echo "[config] detector=${DETECTOR_PRESET}"
echo "[config] results_root=${RESULTS_ROOT}"
echo "[config] seed_index=${SEED_INDEX} noise=${NOISE_LEVEL} noise_model=${NOISE_MODEL}"
echo "[config] loss_weights measurement/pde/bc/i_negative=${LAMBDA_MEASUREMENT}/${LAMBDA_PDE}/${LAMBDA_BC}/${LAMBDA_I_NEGATIVE}"
echo "[config] n_coll=${N_COLL} n_boundary=${N_BOUNDARY} measurement_batch_size=${MEASUREMENT_BATCH_SIZE}"
echo "[config] chunks inverse=${INVERSE_RESIDUAL_CHUNK_SIZE} scattering_eval=${SCATTERING_EVAL_CHUNK_SIZE}"
echo "[config] started=$(date '+%Y-%m-%d %H:%M:%S')"

"${PYTHON}" -m py_compile \
  Current/Configs/detector_presets.py \
  Current/Configs/forward_quality.py \
  Current/Configs/inverse_quality.py \
  Current/Configs/thermal_cases.py \
  Current/EquationModels/RadTrans3D_ThermalSingleBand.py \
  Current/EquationModels/RadTrans3D_ThermalInverseJoint.py \
  Current/Evaluation/generate_ccd_synthetic_dataset.py \
  Current/Training/inverse_joint_helpers.py \
  Current/Training/train_3d_thermal_forward.py \
  Current/Training/train_3d_thermal_inverse_joint.py \
  Current/Utils/inverse_measurement_io.py

ensure_forward_run() {
  local case_name="$1"
  local forward_quality="$2"
  local forward_run_name="$3"
  local forward_log="$4"
  local forward_dir="Results/Chapter5_Forward_Scattering/${case_name}/${forward_run_name}/seed_000"

  if [[ -s "${forward_dir}/model_state_dict.pt" && -s "${forward_dir}/quality_summary.json" ]]; then
    echo "[skip-forward] ${case_name}: found ${forward_dir}"
    return 0
  fi

  if [[ "${RUN_FORWARD_IF_MISSING}" != "1" ]]; then
    echo "[error] missing forward PINN run: ${forward_dir}" >&2
    echo "[hint] set RUN_FORWARD_IF_MISSING=1 to train it automatically." >&2
    exit 2
  fi

  echo "[run-forward] ${case_name}: ${forward_run_name}"
  "${PYTHON}" -m Current.Training.train_3d_thermal_forward \
    --case "${case_name}" \
    --quality "${forward_quality}" \
    --execute-training \
    --results-root Results/Chapter5_Forward_Scattering \
    --run-name "${forward_run_name}" \
    --output-layout formal_candidate \
    --seed-index 0 \
    --residual-chunk-size 512 \
    --save-stage-checkpoints \
    --boundary-monitor-samples 4000 \
    > "${forward_log}" 2>&1
}

generate_detector_dataset() {
  local case_name="$1"
  local forward_run_name="$2"
  local label="$3"
  local forward_dir="Results/Chapter5_Forward_Scattering/${case_name}/${forward_run_name}/seed_000"
  local outdir="Artifacts/CCD_Synthetic/${case_name}/${DETECTOR_PRESET}"
  local log_path="docs/logs/scatter_engineering15_ccd2581114_${label}_generate_dataset.log"

  echo "[dataset] ${case_name}: ${DETECTOR_PRESET}"
  "${PYTHON}" -m Current.Evaluation.generate_ccd_synthetic_dataset \
    --case "${case_name}" \
    --observation-backend boundary_detector \
    --detector-preset "${DETECTOR_PRESET}" \
    --model-path "${forward_dir}" \
    --model-load-preference state_dict \
    --output-mode normalized_firstpass \
    --contract-mode report_only \
    --source-intensity-array raw \
    --outdir "${outdir}" \
    > "${log_path}" 2>&1
}

run_inverse_case() {
  local case_name="$1"
  local inverse_quality="$2"
  local run_name="$3"
  local label="$4"
  local summary_path="${RESULTS_ROOT}/${case_name}/${run_name}/seed_$(printf '%03d' "${SEED_INDEX}")/joint_inverse_summary.json"
  local log_path="docs/logs/scatter_engineering15_ccd2581114_${label}_inverse_seed$(printf '%03d' "${SEED_INDEX}").log"

  if [[ "${RESUME_COMPLETED}" == "1" && -s "${summary_path}" ]]; then
    echo "[skip-inverse] ${case_name}: ${summary_path} already exists"
    return 0
  fi

  echo "[run-inverse] ${case_name}: ${run_name}"
  "${PYTHON}" -m Current.Training.train_3d_thermal_inverse_joint \
    --case "${case_name}" \
    --quality "${inverse_quality}" \
    --detector-preset "${DETECTOR_PRESET}" \
    --reference-name REF_FORWARD_PINN_DATASET \
    --noise-level "${NOISE_LEVEL}" \
    --noise-model "${NOISE_MODEL}" \
    --noise-seed "${NOISE_SEED}" \
    --results-root "${RESULTS_ROOT}" \
    --run-name "${run_name}" \
    --seed-index "${SEED_INDEX}" \
    --n-coll "${N_COLL}" \
    --n-boundary "${N_BOUNDARY}" \
    --measurement-batch-size "${MEASUREMENT_BATCH_SIZE}" \
    --inverse-residual-chunk-size "${INVERSE_RESIDUAL_CHUNK_SIZE}" \
    --scattering-eval-chunk-size "${SCATTERING_EVAL_CHUNK_SIZE}" \
    --lambda-measurement "${LAMBDA_MEASUREMENT}" \
    --lambda-pde "${LAMBDA_PDE}" \
    --lambda-bc "${LAMBDA_BC}" \
    --lambda-i-negative "${LAMBDA_I_NEGATIVE}" \
    --execute-training \
    > "${log_path}" 2>&1

  echo "[summary] ${summary_path}"
  "${PYTHON}" - <<PY
import json
from pathlib import Path
p = Path(r"${summary_path}")
data = json.loads(p.read_text(encoding="utf-8"))
ev = data.get("evaluation", {})
temp = ev.get("temperature_reconstruction", {})
meas = ev.get("measurement_fit", {})
print("  case:", data.get("case_name"))
print("  detector:", data.get("detector_preset"))
print("  measurement_count:", data.get("measurement_count"))
print("  lambda_measurement:", data.get("loss_weights", {}).get("lambda_measurement"))
print("  T_RMSE_K:", temp.get("rmse_k"))
print("  T_relative_L2:", temp.get("relative_l2"))
print("  measurement_relative_L2:", meas.get("relative_l2"))
print("  training_seconds:", data.get("training_seconds"))
PY
}

echo "[stage-a] TH_B isotropic scattering"
ensure_forward_run \
  "TH_B_IsotropicScattering" \
  "formal_scatter_iso_v1" \
  "formal_scatter_iso_v1" \
  "docs/logs/scatter_engineering15_ccd2581114_thb_forward.log"
generate_detector_dataset \
  "TH_B_IsotropicScattering" \
  "formal_scatter_iso_v1" \
  "thb"
run_inverse_case \
  "TH_B_IsotropicScattering" \
  "joint_scatter_iso_grid12_ccd30_i4x64_forwardpinn" \
  "joint_scatter_iso_grid12_i4x64_engineering15_ccd2581114_lmea20_noise00" \
  "thb"

echo "[stage-b] TH_C forward scattering"
ensure_forward_run \
  "TH_C_ForwardScattering" \
  "formal_scatter_forward3dc_v1" \
  "formal_scatter_forward3dc_v1" \
  "docs/logs/scatter_engineering15_ccd2581114_thc_forward.log"
generate_detector_dataset \
  "TH_C_ForwardScattering" \
  "formal_scatter_forward3dc_v1" \
  "thc"
run_inverse_case \
  "TH_C_ForwardScattering" \
  "joint_scatter_forward3dc_grid12_ccd30_i4x64_forwardpinn" \
  "joint_scatter_forward3dc_grid12_i4x64_engineering15_ccd2581114_lmea20_noise00" \
  "thc"

echo "[done] engineering15 CCD(2,5,8,11,14) scattering seed000 noise00 completed."
echo "[done] finished=$(date '+%Y-%m-%d %H:%M:%S')"
