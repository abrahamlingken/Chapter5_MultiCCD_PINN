<!-- New file for: Chapter5_MultiCCD_PINN Stage 1B.2 final closure -->
# Stage 1B.2 Tiny-Train Comparison Check

## Scope

This check verifies that the saved tiny-trained directional comparison metrics
can be recomputed directly from the saved artifacts:

- `Artifacts/Chapter5_Forward/validation_tiny_trained/query_points.npy`
- `Artifacts/Chapter5_Forward/validation_tiny_trained/reference_I.npy`
- `Artifacts/Chapter5_Forward/validation_tiny_trained/model_I.npy`
- `Artifacts/Chapter5_Forward/validation_tiny_trained/comparison_summary.json`

## Metric Definitions

Given

- `I_pred = model_I`
- `I_ref = reference_I`
- `diff = I_pred - I_ref`

the saved metrics are defined as:

- `max_abs_diff = max(abs(diff))`
- `mean_abs_diff = mean(abs(diff))`
- `relative_l2 = ||diff||_2 / ||I_ref||_2`

The `relative_l2` denominator is well-defined here because the saved reference
array has nonzero norm.

## Recompute Result

The independent recompute log is:

- `docs/logs/stage1b2_final_artifact_check.log`

That log confirms all three metrics match the saved summary within
`1.0e-12` tolerance.

## Numerical Snapshot

From the saved tiny-trained artifacts:

- `max_abs_diff = 1.8568450133600718`
- `mean_abs_diff = 0.7705114551774276`
- `relative_l2 = 1.079071728722907`

## Cross-Run Consistency

The same recompute log also confirms:

- `validation_tiny_trained/query_points.npy` exactly matches
  `validation_smoke/query_points.npy`
- `validation_tiny_trained/reference_I.npy` exactly matches
  `validation_smoke/reference_I.npy`

This means the init-model and trained-model comparisons are being evaluated on
the same directional query set and the same reference target.

## Interpretation Boundary

This check only establishes that the tiny-trained comparison summary is
arithmetically consistent with the saved artifacts. It does not upgrade the
tiny-trained result into a thesis-grade accuracy claim.

