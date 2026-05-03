# Stage 2A.F Figure Guide

Figure manifest:

- [stage2a_f_figure_manifest.json](</C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Chapter5_MultiCCD_PINN\Artifacts\Forward_Mismatch_Diagnosis\TH_A_PureAbsorption\stage2a_f_figure_manifest.json>)

Figure directory:

- [Artifacts/Forward_Mismatch_Diagnosis/TH_A_PureAbsorption/figures](</C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Chapter5_MultiCCD_PINN\Artifacts\Forward_Mismatch_Diagnosis\TH_A_PureAbsorption\figures>)

Docs copy directory:

- [docs/figures/stage2a_f](</C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Chapter5_MultiCCD_PINN\docs\figures\stage2a_f>)

## Figure list

1. `stage2a_f_metric_overview`
- File:
  [PNG](</C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Chapter5_MultiCCD_PINN\Artifacts\Forward_Mismatch_Diagnosis\TH_A_PureAbsorption\figures\stage2a_f_metric_overview.png>)
- Purpose:
  Compare LOW / MID / HIGH raw-vs-ref and active-vs-ref mismatch at a glance.
- Caption suggestion:
  Raw-vs-reference and active-vs-reference mismatch overview under the analytic independent pure-absorption benchmark.

2. `stage2a_f_geometry_audit_overview`
- File:
  [PNG](</C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Chapter5_MultiCCD_PINN\Artifacts\Forward_Mismatch_Diagnosis\TH_A_PureAbsorption\figures\stage2a_f_geometry_audit_overview.png>)
- Purpose:
  Show that outgoing condition and path-length consistency are not the main blocker.
- Caption suggestion:
  Geometry audit summary across GI low / mid / high observation rays.

3. `stage2a_f_scale_diagnostics`
- Files:
  [PNG](</C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Chapter5_MultiCCD_PINN\Artifacts\Forward_Mismatch_Diagnosis\TH_A_PureAbsorption\figures\stage2a_f_scale_diagnostics.png>)
  [PDF](</C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Chapter5_MultiCCD_PINN\Artifacts\Forward_Mismatch_Diagnosis\TH_A_PureAbsorption\figures\stage2a_f_scale_diagnostics.pdf>)
- Purpose:
  Show the raw-vs-reference affine fit and the raw-vs-path-length effective attenuation fit.
- Caption suggestion:
  Scale-diagnostic fits indicate offset-like mismatch and effective-attenuation drift in raw PINN outputs.

4. `stage2a_f_clustering_highlights`
- File:
  [PNG](</C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Chapter5_MultiCCD_PINN\Artifacts\Forward_Mismatch_Diagnosis\TH_A_PureAbsorption\figures\stage2a_f_clustering_highlights.png>)
- Purpose:
  Highlight surface-wise and near-tangent clustering behavior.
- Caption suggestion:
  Raw forward mismatch clusters by surface and, in GI high, slightly worsens on near-tangent rays.

5. `stage2a_f_microbenchmark_and_checkpoint`
- File:
  [PNG](</C:\Users\abrahamlingken\Desktop\硕士论文\热辐射\RadiativeTransportPinns\Chapter5_MultiCCD_PINN\Artifacts\Forward_Mismatch_Diagnosis\TH_A_PureAbsorption\figures\stage2a_f_microbenchmark_and_checkpoint.png>)
- Purpose:
  Show the tiny unit-cube microbenchmark and checkpoint reproducibility audit.
- Caption suggestion:
  Microbenchmark and checkpoint audit confirm that the mismatch is reproducible and not a saved-artifact accident.

## Interpretation boundary

These figures are reviewer-facing diagnostics only.

They do **not** mean:

- thesis-grade exact measurement
- inverse readiness
- scattering readiness
- production-ready bridge or final Chapter 6 fidelity

They support only:

- restricted forward mismatch diagnosis
- same-ray-set benchmark interpretation
- deciding what forward-side audit should happen next
