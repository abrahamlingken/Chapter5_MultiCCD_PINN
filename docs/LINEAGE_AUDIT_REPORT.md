# Lineage Audit Report

Audit date: 2026-04-23  
Verification boundary: current public `Chapter4_Implementation_Archive/` plus
the actual local filesystem under `Chapter5_MultiCCD_PINN/`.

| target_path | claimed_lineage | verified_source | status | action_taken | notes |
| --- | --- | --- | --- | --- | --- |
| `README.md` | local Chapter 5 scaffold document | `N/A` | `VERIFIED` | updated wording | Added explicit runtime-authority and compatibility-layer wording. |
| `docs/FILE_LINEAGE.md` | local Chapter 5 lineage table | `N/A` | `PARTIAL` | corrected and expanded | The previous file existed, but it omitted `project tree.txt` and did not distinguish runtime authority vs compatibility support sharply enough. |
| `project tree.txt` | no prior recorded claim | `N/A` | `INCORRECT` | added to `docs/FILE_LINEAGE.md` as local artifact | Present in the filesystem before the audit; treated as a local inventory artifact because no source claim was recorded. |
| `Archive_Compat_Code/__init__.py` | copied from `Chapter4_Implementation_Archive/Archive_Compat_Code/__init__.py` | exact path exists in source archive | `VERIFIED` | documented as verified copied file | Local copy differs from source only by an appended lineage footer. |
| `Archive_Compat_Code/ImportFile.py` | copied from `Chapter4_Implementation_Archive/Archive_Compat_Code/ImportFile.py` | exact path exists in source archive | `VERIFIED` | documented as verified copied file | Local copy differs from source only by an appended lineage footer. |
| `Archive_Compat_Code/ModelClassTorch2.py` | copied from `Chapter4_Implementation_Archive/Archive_Compat_Code/ModelClassTorch2.py` | exact path exists in source archive | `VERIFIED` | documented as compatibility-only support layer | Local copy differs from source only by an appended lineage footer. |
| `Current/Models/ModelClassTorch2.py` | copied from `Chapter4_Implementation_Archive/Current/Models/ModelClassTorch2.py` | exact path exists in source archive | `VERIFIED` | clarified runtime authority | Verified copied public shim. Local copy differs from source only by an appended lineage footer. |
| `Current/EquationModels/_baseline_RadTrans3D_Complex.py` | copied from `Chapter4_Implementation_Archive/Current/EquationModels/RadTrans3D_Complex.py` | exact path exists in source archive | `VERIFIED` | no code change required | Verified baseline copy stored under an explicit `_baseline_` filename. |
| `Current/EquationModels/RadTrans3D_Complex.py` | local compatibility shim | `_baseline_RadTrans3D_Complex.py` inside Chapter 5 | `VERIFIED` | created new compatibility shim | Marked as `MANUAL_COMPAT_LAYER`; not claimed as a copied Chapter 4 source file. |
| `Current/EquationModels/RadTrans3D_ThermalSingleBand.py` | derived from `_baseline_RadTrans3D_Complex.py` | local baseline file exists | `VERIFIED` | no lineage downgrade needed | Working Chapter 5 file with explicit TODOs. |
| `Current/Training/_baseline_train_3d_multicase.py` | copied from `Chapter4_Implementation_Archive/Current/Training/train_3d_multicase.py` | exact path exists in source archive | `VERIFIED` | documented as retained baseline/reference file | Local copy differs from source only by an appended lineage footer. |
| `Current/Training/train_3d_thermal_forward.py` | derived from `_baseline_train_3d_multicase.py` | local baseline file exists | `VERIFIED` | normalized active imports | Active code now imports via `Current.*` and keeps only project-root fallback for direct script execution. |
| `Current/Utils/infer_intensity_points.py` | derived from `generate_chapter4_thesis_figures.py::infer_intensity_points` | source function found in current public source archive | `VERIFIED` | no lineage downgrade needed | Verified against the named function definition. |
| `Current/Evaluation/reference_generate_chapter4_thesis_figures.py` | copied from Chapter 4 current evaluation script | exact path exists in source archive | `VERIFIED` | added compatibility support via local shim | Importability inside Chapter 5 now relies on the local `RadTrans3D_Complex.py` shim. |
| `Current/Evaluation/reference_validate_3d_pure_absorption.py` | copied from Chapter 4 current evaluation script | exact path exists in source archive | `VERIFIED` | added compatibility support via local shim | Importability inside Chapter 5 now relies on the local `RadTrans3D_Complex.py` shim. |
| `Current/Evaluation/reference_validate_pinn_vs_fmc_fixed.py` | copied from Chapter 4 current evaluation script | exact path exists in source archive | `VERIFIED` | no code change required | Importable as retained reference script. |
| `Current/Evaluation/generate_ccd_synthetic_dataset.py` | local Chapter 5 scaffold file | `N/A` | `VERIFIED` | normalized active imports | Remains a local new file; no source claim made. |
| `Current/Evaluation/validate_thermal_forward_smoke.py` | local Chapter 5 scaffold file | `N/A` | `VERIFIED` | normalized active imports | Remains a local new file; no source claim made. |
| `docs/reference/README_from_Chapter4.md` | copied from `Chapter4_Implementation_Archive/README.md` | exact path exists in source archive | `VERIFIED` | documented as verified copied file | Local copy differs from source only by an appended lineage footer. |
| `docs/reference/ARCHITECTURE_from_Chapter4.md` | copied from `Chapter4_Implementation_Archive/ARCHITECTURE.md` | exact path exists in source archive | `VERIFIED` | documented as verified copied file | Local copy differs from source only by an appended lineage footer. |
| `docs/reference/FIGURE_LINEAGE_AUDIT_from_Chapter4.md` | copied from `Chapter4_Implementation_Archive/FIGURE_LINEAGE_AUDIT.md` | exact path exists in source archive | `VERIFIED` | documented as verified copied file | Local copy differs from source only by an appended lineage footer. |
| `docs/reference/Current_README_from_Chapter4.md` | copied from `Chapter4_Implementation_Archive/Current/README.md` | exact path exists in source archive | `VERIFIED` | documented as verified copied file | Local copy differs from source only by an appended lineage footer. |
| `docs/reference/CODE_LINEAGE_from_Chapter4.md` | copied from `Chapter4_Implementation_Archive/Current/CODE_LINEAGE.md` | exact path exists in source archive | `VERIFIED` | documented as verified copied file | Local copy differs from source only by an appended lineage footer. |
| `docs/IMPORT_AUDIT_REPORT.md` | new audit output | `N/A` | `VERIFIED` | created | Local audit artifact. |
| `docs/LINEAGE_AUDIT_REPORT.md` | new audit output | `N/A` | `VERIFIED` | created | Local audit artifact. |
| `docs/PATCH_SUMMARY.md` | new audit output | `N/A` | `VERIFIED` | created | Local audit artifact. |
| `docs/logs/*.log` | generated audit outputs | audit command outputs | `VERIFIED` | created | File existence, import smoke, `py_compile`, and `pytest` logs are now saved under `docs/logs/`. |

## Overall Conclusion

- The three high-risk compatibility files under `Archive_Compat_Code/` are
  verifiable from the current public source archive.
- No file that lacks public-source evidence is still described as a verified
  copied Chapter 4 source file.
- The only new compatibility file introduced in this audit is
  `Current/EquationModels/RadTrans3D_Complex.py`, and it is explicitly labeled
  as a local compatibility shim rather than a copied scientific implementation.
