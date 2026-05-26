# Codex Handoff: Chapter5_MultiCCD_PINN

This file is a compact handoff note for starting a new Codex session without loading the full prior conversation.

## Workspace

- Project root: current repository directory named `Chapter5_MultiCCD_PINN`.
- Local absolute path: use the current working directory from Codex or shell. The parent folders contain Chinese characters, so avoid manually retyping the path when possible.
- Current shell: PowerShell on Windows.
- Preferred language for user-facing discussion: Chinese.
- Important rule: the working tree is dirty and contains many unrelated historical changes. Do not revert files unless the user explicitly asks.

## Current Research Thread

The active Chapter 5 work is focused on PINN-based radiative transfer inverse reconstruction.

The current stable pure-absorption inverse setting is:

- Case: `TH_A_PureAbsorption`
- Inverse quality preset: `joint_v67_formal_grid12_ccd30_i4x64`
- Detector baseline before z-face additions: `GI_HIGH_INFO_12DET_30x30_FOV120_BOUNDARY`
- Measurement reference: `REF_PURE_ABS_UNIT_CUBE_RAY_INTEGRAL`
- Ib representation: structured grid
- Ib grid: `12x12x12`
- I-network architecture selected from sweep: `4x64`
- Noise for current z-face tests: `0.0`

The main current hypothesis is that previous reconstruction errors concentrate near the top/bottom z-boundaries. Adding z=0 and z=1 face detector points should improve observability and reduce boundary temperature reconstruction error.

## Key Conclusions So Far

### I-network MLP capacity sweep

Three-seed experiments were completed for `4x64`, `6x64`, `8x64`, and `6x96`.

Fixed factors:

- Pure absorption
- CCD `12DET 30x30`
- Independent ray-integral reference data
- Ib grid `12x12x12`
- v67 inverse training settings

Mean results:

| I-network | T RMSE mean | T Rel-L2 | Ib Rel-L2 | Measurement Rel-L2 | Mean train time |
| --- | ---: | ---: | ---: | ---: | ---: |
| `4x64` | `17.7594 K` | `0.010745` | `0.087620` | `0.026712` | `205.7 s` |
| `6x64` | `20.3860 K` | `0.012334` | `0.105079` | `0.028717` | `241.0 s` |
| `8x64` | `20.3225 K` | `0.012296` | `0.106974` | `0.029082` | `259.7 s` |
| `6x96` | `19.2849 K` | `0.011668` | `0.106419` | `0.026530` | `240.4 s` |

Conclusion: `4x64` is currently the best and most stable I-network size. Larger I-networks improve neither temperature nor Ib reconstruction, even when measurement fit is comparable.

Primary report files:

- `Reports/Chapter5_Inverse/i_network_sweep_pure_absorption_grid12_ccd30_summary.md`
- `Reports/Chapter5_Inverse/i_network_sweep_pure_absorption_grid12_ccd30_summary.csv`
- `Reports/Chapter5_Inverse/i_network_sweep_pure_absorption_grid12_ccd30_seed_rows.csv`

### Z-center local test

A local single-seed test was completed for adding one z-face detector point on each of z=0 and z=1 at `(x,y)=(0.5,0.5)`.

Preset:

- `GI_HIGH_INFO_14DET_30x30_FOV120_ZCENTER_BOUNDARY`
- 14 detectors
- `30x30` directions per detector
- 12600 rays

Result path:

- `Results/Chapter5_Inverse_ZFaceSweep/TH_A_PureAbsorption/joint_v67_i4x64_grid12_ccd30_zcenter_noise00_localtest/seed_000/joint_inverse_summary.json`

Seed 0 result:

| Metric | Baseline 12CCD 30x30, `4x64` seed0 | Z_CENTER seed0 |
| --- | ---: | ---: |
| Temperature RMSE | `18.8673 K` | `8.5848 K` |
| Temperature Rel-L2 | `0.011415` | `0.005194` |
| Ib Rel-L2 | `0.088896` | `0.039930` |
| Measurement Rel-L2 | `0.026443` | `0.031210` |
| z-boundary temperature MAE | about `39.126 K` | `11.192 K` |
| z-interior temperature MAE | about `7.038 K` | `4.839 K` |

Conclusion: the z-center addition strongly improves temperature and Ib reconstruction, especially on z=0/1 boundary layers. Measurement fit becomes slightly worse, but this is acceptable because the inverse target improves substantially.

## Recent Code Changes

### Detector presets

File:

- `Current/Configs/detector_presets.py`

Added z-face observability presets:

- `GI_HIGH_INFO_14DET_30x30_FOV120_ZCENTER_BOUNDARY`
- `GI_HIGH_INFO_16DET_30x30_FOV120_ZDIAG0208_BOUNDARY`
- `GI_HIGH_INFO_18DET_30x30_FOV120_ZDIAG020508_BOUNDARY`

Detector counts:

| Preset | Added z-face diagonal coordinates | Total detectors | Rays |
| --- | --- | ---: | ---: |
| `ZCENTER` | `0.5` on z=0 and z=1 | 14 | 12600 |
| `ZDIAG0208` | `0.2, 0.8` on z=0 and z=1 | 16 | 14400 |
| `ZDIAG020508` | `0.2, 0.5, 0.8` on z=0 and z=1 | 18 | 16200 |

### Cloud batch script

File:

- `docs/commands/run_joint_inverse_zface_sweep_pure_absorption.sh`

Purpose:

- Generate ray tables.
- Generate independent ray-integral reference datasets.
- Run z-face detector sweep for seeds `0,1,2`.
- Build summary tables and figures after completion.

### Summary script

File:

- `Current/Evaluation/build_joint_inverse_zface_sweep_summary.py`

Outputs:

- `Reports/Chapter5_Inverse/zface_sweep_pure_absorption_grid12_i4x64_summary.csv`
- `Reports/Chapter5_Inverse/zface_sweep_pure_absorption_grid12_i4x64_seed_rows.csv`
- `Reports/Chapter5_Inverse/zface_sweep_pure_absorption_grid12_i4x64_summary.md`

Extra metrics included:

- Global temperature RMSE / Rel-L2
- Global Ib Rel-L2
- Measurement Rel-L2
- z=0/1 boundary-layer temperature MAE/RMSE/max error
- z-interior temperature MAE/RMSE
- center-x/y z-boundary error

### Figure script

File:

- `Current/Evaluation/build_joint_inverse_zface_figures.py`

Purpose:

- Read the z-face seed-row CSV and the baseline 12CCD I-network seed-row CSV.
- Recompute z-layer/boundary metrics for the baseline from existing reconstruction arrays.
- Draw metric overview, seed-level variability, and z-layer temperature-error profile figures.
- Emit a manifest that records available z-face seed rows and whether the expected 9 rows are complete.

Default cloud output directory:

- `docs/figures/chapter5_inverse_zface/`

Local smoke-test output generated from the current one-seed z-center local test:

- `docs/figures/chapter5_inverse_zface_localtest/`

## CUDA Environment Note

The base Python environment may not detect CUDA.

The local CUDA-capable environment is:

- Conda env: `radiative-transport-pinns`
- Python: `D:\anaconda3\envs\radiative-transport-pinns\python.exe`
- PyTorch: `2.5.1+cu121`
- GPU detected locally: `NVIDIA GeForce RTX 4060 Ti`

CUDA check:

```powershell
conda run -n radiative-transport-pinns python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no cuda')"
```

## Recommended Next Step

Upload the modified files or the project folder to the cloud server and run the full z-face sweep.

Minimum files to upload if the cloud project is already otherwise up to date:

- `Current/Configs/detector_presets.py`
- `Current/Evaluation/build_joint_inverse_zface_sweep_summary.py`
- `Current/Evaluation/build_joint_inverse_zface_figures.py`
- `docs/commands/run_joint_inverse_zface_sweep_pure_absorption.sh`

Safer upload scope:

- `Current/`
- `docs/commands/`

Cloud command:

```bash
cd ~/Chapter5_MultiCCD_PINN
mkdir -p docs/logs Reports/Chapter5_Inverse

python -m py_compile \
  Current/Configs/detector_presets.py \
  Current/Evaluation/build_joint_inverse_zface_sweep_summary.py \
  Current/Evaluation/build_joint_inverse_zface_figures.py \
  Current/Evaluation/generate_ccd_synthetic_dataset.py \
  Current/Evaluation/generate_forward_reference_dataset.py \
  Current/Training/train_3d_thermal_inverse_joint.py

sed -i 's/\r$//' docs/commands/run_joint_inverse_zface_sweep_pure_absorption.sh

nohup bash docs/commands/run_joint_inverse_zface_sweep_pure_absorption.sh \
  > docs/logs/run_joint_inverse_zface_sweep_pure_absorption.master.log 2>&1 &

echo $!
tail -f docs/logs/run_joint_inverse_zface_sweep_pure_absorption.master.log
```

Progress check:

```bash
ps -ef | grep "train_3d_thermal_inverse_joint" | grep -v grep
nvidia-smi
tail -n 80 docs/logs/run_joint_inverse_zface_sweep_pure_absorption.master.log
ls -lh docs/logs/*zdiag* docs/logs/*zcenter* 2>/dev/null | tail -n 20
```

Completion check:

```bash
find Results/Chapter5_Inverse_ZFaceSweep/TH_A_PureAbsorption -name joint_inverse_summary.json | wc -l
ls -lh Reports/Chapter5_Inverse/zface_sweep_pure_absorption_grid12_i4x64_summary.md
ls -lh docs/figures/chapter5_inverse_zface/zface_sweep_*.png
```

Expected number of completed summaries for the full z-face sweep:

- 3 detector strategies times 3 seeds = 9 `joint_inverse_summary.json` files.

## Suggested Prompt For A New Codex Session

Use this prompt when starting a new session:

```text
Please read docs/CODEX_HANDOFF.md and continue the current Chapter5_MultiCCD_PINN work. Preserve the existing code state and do not revert unrelated changes. The current focus is the z-face CCD three-seed cloud experiment, result aggregation, and figure generation.
```

If the new session should only draw figures:

```text
Please read docs/CODEX_HANDOFF.md and only work on figures/tables from existing Results and Reports. Do not modify training code.
```
