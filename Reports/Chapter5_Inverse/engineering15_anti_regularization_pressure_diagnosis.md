# Engineering 15CCD Anti-Regularization Pressure Diagnosis

## Conclusion

The current `measurement MSE` plateau is not caused by a clean/noisy data swap, a
missing measurement gradient, or an incorrectly implemented MSE. The dominant
reason is the inductive bias of the standard continuous Swish MLP used for
`I(x,y,z,theta,phi)`: it learns the smooth low-frequency detector-intensity
mapping and filters out the independent Gao-style random ray noise.

The PDE residual then strengthens this filtering by selecting the physically
consistent smooth solution. However, the noise is already difficult for the
standard MLP to learn even when PDE, boundary, and nonnegative penalties are all
removed.

## Key Evidence

### Full inverse pressure experiments

Fixed setting: Engineering 15CCD, Gao multiplicative 80% noise, `noise_seed=123`.

| experiment | weights mea/pde/bc/neg | I net | alpha | RMSE noisy | noise floor | T RMSE K | interpretation |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| full physics grid | 20/0.25/0.5/0.05 | 4x64 | 0.0144 | 0.08190 | 0.08258 | 11.44 | learns clean physical field |
| full physics Ib-MLP | 20/0.25/0.5/0.05 | 4x64 | 0.0121 | 0.08201 | 0.08258 | 13.57 | changing only Ib does not absorb noise |
| no physics | 20/0/0/0 | 4x64 | 0.0266 | 0.08148 | 0.08258 | 76.82 | measurement-only still barely learns noise |
| no physics, larger I net | 20/0/0/0 | 8x128 | 0.0601 | 0.08006 | 0.08258 | 76.82 | capacity helps slightly, still far from memorization |
| PDE only | 20/0.25/0/0 | 4x64 | 0.0135 | 0.08193 | 0.08258 | 11.12 | PDE alone restores clean physical solution |
| BC only | 20/0/0.5/0 | 4x64 | 0.0220 | 0.08167 | 0.08258 | 76.82 | boundary is not the main blocker |
| full physics, extreme measurement weight | 10000/0.25/0.5/0.05 | 4x64 | 0.0187 | 0.08182 | 0.08258 | 43.28 | merely increasing weight does not force noise memorization |

Here `alpha = <Ipred-Iclean, Imea-Iclean> / <Imea-Iclean, Imea-Iclean>`.
Noise memorization would require `alpha -> 1` and `RMSE noisy << noise floor`.

### Pure measurement memorization probe

This probe removes PDE, boundary, Ib, and temperature reconstruction. It only
fits `I(x,y,z,theta,phi) -> Imea`.

| model | params | alpha | RMSE noisy | noise floor | interpretation |
| --- | ---: | ---: | ---: | ---: | --- |
| direct per-ray lookup | 13500 | 1.0000 | 0 | 0.08258 | noise is exactly representable by unconstrained per-ray DOF |
| standard MLP 4x64 | 12929 | 0.0095 | 0.08276 | 0.08258 | learns smooth clean trend, not random noise |
| standard MLP 8x128 | 116481 | 0.0162 | 0.08197 | 0.08258 | much larger ordinary MLP still filters noise |
| subset 1024, MLP 4x64 | 12929 | 0.0043 | 0.09057 | 0.08258 | random subset does not create noise learning on all rays |

This control experiment shows that the same data and the same MSE are not enough
for the standard continuous MLP to memorize the injected ray-level noise.
Therefore the observed plateau is not a data or loss bug in the original model.

## Mechanism

The Gao noise in this experiment is independent ray-level multiplicative noise.
Across the CCD image it behaves like a high-frequency, non-smooth function of
the 5D coordinate `(x,y,z,theta,phi)`. The current inverse model uses a standard
fully connected Swish MLP for `I`. Such networks have a well-known spectral
bias: during practical optimization they fit low-frequency smooth components
first and have difficulty representing arbitrary high-frequency labels at many
nearby points.

The clean forward-PINN detector intensity is smooth in the 5D coordinate. The
random noise is not. Thus minimizing measurement MSE with a standard MLP yields
approximately:

`Ipred ≈ E[Imea | coordinate smoothness] ≈ Iclean`

and the remaining MSE is close to:

`mean((Iclean - Imea)^2)`, the empirical noise floor.

PDE and boundary losses are not required for this filtering effect, but the PDE
loss reinforces it because the radiative-transfer residual links the boundary
intensity field to a smooth, physically meaningful `Ib` field. The `pde_only`
experiment shows this clearly: alpha returns to 0.0135 and temperature RMSE
returns to 11.12 K.

## Implications

1. Increasing `lambda_measurement` alone is not a reliable way to make this
   PINN learn independent random ray noise. Even `lambda_measurement=10000`
   leaves alpha at only 0.0187.

2. Replacing only the structured `Ib` grid with an `Ib` MLP does not target the
   bottleneck. The measurement data enter through `I(x,s)`, and the noise is a
   high-frequency residual in the detector-coordinate mapping.

3. To intentionally make the model overfit measurement noise, the experiment
   should modify the observation-side degrees of freedom, not only the source
   field. A lookup-like observation residual is the clearest stress tool.

4. For the thesis, the current model's weak sensitivity to zero-mean random
   measurement noise is explainable as a combination of physical regularization
   and neural-network spectral bias. It should not be described as the model
   physically extracting correct information from extremely noisy rays; rather,
   it is suppressing noise through smoothness and PDE consistency.

## Generated Files

- `docs/commands/run_joint_inverse_engineering15_all15_anti_regularization_pressure_local.ps1`
- `Current/Evaluation/build_engineering15_anti_regularization_pressure_summary.py`
- `Current/Evaluation/run_engineering15_measurement_memorization_probe.py`
- `Reports/Chapter5_Inverse/engineering15_all15_anti_regularization_pressure_seed000_summary.md`
- `Reports/Chapter5_Inverse/engineering15_all15_anti_regularization_pressure_seed000_rows.csv`
