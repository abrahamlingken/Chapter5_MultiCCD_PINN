# Engineering 15CCD All15 Gao Loss Curves: 0, 20, 50, 100

Generated: 2026-05-25

## Source Runs

- Results root: `Results/Chapter5_Inverse_Engineering15_All15_GaoNoise0to50`
- Case: `TH_A_PureAbsorption`
- Detector preset: `GI_ENGINEERING15_ALL15_30x30_FOV120_BOUNDARY`
- Noise model: `gao_multiplicative`
- Noise labels: 0%, 20%, 50%, 100%
- Seeds used per noise label: 0, 1, 2

## Plotting Method

Each figure corresponds to one Gao noise label. The curves are the per-iteration mean over three seeds. The plotted sub-loss curves are weighted contributions to the training objective, so they are directly comparable with `loss_total`:

- Total loss: `loss_total`
- Measurement: `lambda_measurement * loss_measurement`
- PDE residual: `lambda_pde * loss_pde`
- Boundary: `lambda_bc * loss_bc`
- I negative: `lambda_i_negative * loss_i_negative`

The vertical dotted line marks the Adam to L-BFGS transition at iteration 1200. Each figure contains a full-process panel and a late-stage zoom panel. The y-axis uses a symmetric log scale so zero-valued loss terms remain visible.

## Generated Figures

| Noise label | PNG | PDF | SVG | Mean CSV | Iterations |
| ---: | --- | --- | --- | --- | ---: |
| 0% | `docs/figures/engineering15_all15_gao_loss_curves/engineering15_all15_gao_noise00_loss_curves.png` | `docs/figures/engineering15_all15_gao_loss_curves/engineering15_all15_gao_noise00_loss_curves.pdf` | `docs/figures/engineering15_all15_gao_loss_curves/engineering15_all15_gao_noise00_loss_curves.svg` | `docs/figures/engineering15_all15_gao_loss_curves/engineering15_all15_gao_noise00_loss_curves_mean.csv` | 5312 |
| 20% | `docs/figures/engineering15_all15_gao_loss_curves/engineering15_all15_gao_noise20_loss_curves.png` | `docs/figures/engineering15_all15_gao_loss_curves/engineering15_all15_gao_noise20_loss_curves.pdf` | `docs/figures/engineering15_all15_gao_loss_curves/engineering15_all15_gao_noise20_loss_curves.svg` | `docs/figures/engineering15_all15_gao_loss_curves/engineering15_all15_gao_noise20_loss_curves_mean.csv` | 5297 |
| 50% | `docs/figures/engineering15_all15_gao_loss_curves/engineering15_all15_gao_noise50_loss_curves.png` | `docs/figures/engineering15_all15_gao_loss_curves/engineering15_all15_gao_noise50_loss_curves.pdf` | `docs/figures/engineering15_all15_gao_loss_curves/engineering15_all15_gao_noise50_loss_curves.svg` | `docs/figures/engineering15_all15_gao_loss_curves/engineering15_all15_gao_noise50_loss_curves_mean.csv` | 5310 |
| 100% | `docs/figures/engineering15_all15_gao_loss_curves/engineering15_all15_gao_noise100_loss_curves.png` | `docs/figures/engineering15_all15_gao_loss_curves/engineering15_all15_gao_noise100_loss_curves.pdf` | `docs/figures/engineering15_all15_gao_loss_curves/engineering15_all15_gao_noise100_loss_curves.svg` | `docs/figures/engineering15_all15_gao_loss_curves/engineering15_all15_gao_noise100_loss_curves_mean.csv` | 5326 |

## Reproduction Command

```powershell
D:\anaconda3\envs\radiative-transport-pinns\python.exe -m Current.Evaluation.build_engineering15_all15_gao_loss_curves --noises 0 20 50 100 --seeds 0 1 2
```

Manifest:

`docs/figures/engineering15_all15_gao_loss_curves/engineering15_all15_gao_loss_curves_manifest.json`
