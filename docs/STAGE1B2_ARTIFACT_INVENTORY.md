<!-- New file for: Chapter5_MultiCCD_PINN Stage 1B.2 final closure -->
# Stage 1B.2 Artifact Inventory

Audit date: 2026-04-24

This inventory records the concrete evidence chain used for the Stage 1B.2
final-closure review. `validation_smoke` remains the init-model wiring/smoke
comparison. `validation_tiny_trained` is the trained-model comparison that
reuses the same query/reference basis where possible.

## Validation Smoke

| path | exists? | role | status | notes |
| --- | --- | --- | --- | --- |
| `Artifacts/Chapter5_Forward/validation_smoke/validation_summary.json` | yes | init-model validation summary | complete | Records the directional reference problem plus the minimal init-model comparison. |
| `Artifacts/Chapter5_Forward/validation_smoke/query_points.npy` | yes | directional query set | complete | Deterministic 16-point query set used as the baseline comparison grid. |
| `Artifacts/Chapter5_Forward/validation_smoke/reference_I.npy` | yes | analytic directional reference | complete | Constant-medium pure-absorption reference intensities for the smoke query set. |
| `Artifacts/Chapter5_Forward/validation_smoke/model_I.npy` | yes | init-model prediction | complete | Generated from `Results/Chapter5_Forward/TH_A/smoke/model_init.pt`. |
| `Artifacts/Chapter5_Forward/validation_smoke/comparison_summary.json` | yes | init-model comparison metrics | complete | Current schema includes artifact path/type plus `max_abs_diff`, `mean_abs_diff`, and `relative_l2`. |
| `Artifacts/Chapter5_Forward/validation_smoke/model_comparison_status.json` | yes | init-model comparison status | complete | Confirms comparison attempted/completed with no blocker. |

## Tiny-Train Model Source

| path | exists? | role | status | notes |
| --- | --- | --- | --- | --- |
| `Results/Chapter5_Forward_TinyTrain/TH_A/smoke/model_final.pt` | yes | trained full-module checkpoint | complete | Primary tiny-trained artifact used for Stage 1B.2 final closure. |
| `Results/Chapter5_Forward_TinyTrain/TH_A/smoke/model_state_dict.pt` | yes | trained state_dict checkpoint | complete | Sidecar export for reviewer-friendly loading. |
| `Results/Chapter5_Forward_TinyTrain/TH_A/smoke/training_info.json` | yes | tiny-train runtime metadata | complete | Records `run_mode=execute_training`, live loss-scaling controls, and `model_latest=model_final.pt`. |
| `Results/Chapter5_Forward_TinyTrain/TH_A/smoke/artifact_manifest.json` | yes | tiny-train artifact manifest | complete | Declares `model_final.pt`, `model_state_dict.pt`, and associated sidecars. |

## Validation Tiny Trained

| path | exists? | role | status | notes |
| --- | --- | --- | --- | --- |
| `Artifacts/Chapter5_Forward/validation_tiny_trained/validation_summary.json` | yes | trained-model validation summary | complete | Records that query points and reference intensities were explicitly reused from `validation_smoke`. |
| `Artifacts/Chapter5_Forward/validation_tiny_trained/query_points.npy` | yes | trained-model query set | complete | Byte-for-byte match with `validation_smoke/query_points.npy`. |
| `Artifacts/Chapter5_Forward/validation_tiny_trained/reference_I.npy` | yes | trained-model analytic reference | complete | Byte-for-byte match with `validation_smoke/reference_I.npy`. |
| `Artifacts/Chapter5_Forward/validation_tiny_trained/model_I.npy` | yes | trained-model prediction | complete | Generated from `Results/Chapter5_Forward_TinyTrain/TH_A/smoke/model_final.pt`. |
| `Artifacts/Chapter5_Forward/validation_tiny_trained/comparison_summary.json` | yes | trained-model comparison metrics | complete | Reports `full_module` loading, 16 query points, and the recomputable directional-difference metrics. |
| `Artifacts/Chapter5_Forward/validation_tiny_trained/model_comparison_status.json` | yes | trained-model comparison status | complete | Confirms comparison attempted/completed with no blocker. |

## Logs

| path | exists? | role | status | notes |
| --- | --- | --- | --- | --- |
| `docs/logs/stage1b2_validation.log` | yes | Stage 1B.2 reference-only validation log | complete | Earlier reference-target generation log retained for audit continuity. |
| `docs/logs/stage1b2_model_compare.log` | yes | Stage 1B.2 init-model comparison log | complete | Refreshed under the current comparison/status schema. |
| `docs/logs/stage1b2_tiny_train.log` | yes | safe tiny-training log | complete | Captures the 1-step Adam + 1-step L-BFGS tiny training run. |
| `docs/logs/stage1b2_tiny_train_compare.log` | yes | trained-model comparison generation log | complete | Captures the explicit reuse of smoke query/reference plus trained-model inference. |
| `docs/logs/stage1b2_final_pycompile.log` | yes | final closure syntax check | complete | Lists each compiled file explicitly. |
| `docs/logs/stage1b2_final_import_smoke.log` | yes | final closure import smoke | complete | Confirms target Stage 1B.2 modules import cleanly. |
| `docs/logs/stage1b2_final_pytest.log` | yes | final closure pytest smoke | complete | `14 passed`. |
| `docs/logs/stage1b2_final_artifact_check.log` | yes | final closure metric-recompute log | complete | Independently recomputes the tiny-trained metrics and confirms smoke/tiny query/reference equality. |

