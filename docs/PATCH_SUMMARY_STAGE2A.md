# Patch Summary Stage 2A

## Goal

Add an independent forward-reference benchmark branch for Chapter 5
observation-layer validation, while keeping raw-vs-reference and
active-vs-reference semantics separate.

## Added

- `Current/Configs/reference_benchmarks.py`
- `Current/Utils/path_length_geometry.py`
- `Current/Solvers/Reference/pure_absorption_reference.py`
- `Current/Evaluation/generate_forward_reference_dataset.py`
- `Current/Evaluation/compare_pinn_vs_reference.py`
- `Current/Evaluation/check_stage2a_artifacts.py`
- `tests/test_reference_path_length_geometry.py`
- `tests/test_forward_reference_smoke.py`
- `tests/test_pinn_vs_reference_comparison_smoke.py`
- `docs/STAGE2A_FORWARD_REFERENCE_REPORT.md`

## Updated

- `Current/Evaluation/generate_ccd_synthetic_dataset.py`
  - adds explicit `--reuse-ray-table`
  - records ray-table reuse and reference-ready metadata
- `Current/Utils/io_formats.py`
  - adds `load_ray_table_npz(...)`
- `README.md`
- `docs/IMPLEMENTATION_NOTES.md`
- `docs/FILE_LINEAGE.md`
- `Current/CODE_LINEAGE.md`

## Executed Artifacts

- independent forward references for:
  - `GI_LOW_INFO_4CAM_16x16`
  - `GI_MID_INFO_8CAM_24x24`
- separate comparison summaries for:
  - raw vs reference
  - active vs reference

## Main Reading

- active contracted exports remain the better working dataset behavior
- raw forward predictions still show material mismatch to the independent
  pure-absorption reference
- current datasets should remain first-pass only
