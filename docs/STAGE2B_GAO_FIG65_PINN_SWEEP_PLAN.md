# Stage 2B Gao Fig. 6-5 Full PINN Sweep Plan

This note records how Gao Baohai's doctoral-thesis Fig. 6-5 CCD combinations
are mapped into the Chapter 5 boundary-detector PINN inverse workflow.

## Source Thesis Combinations

Fig. 6-5 compares six CCD camera combinations at different measurement-error
levels:

| Thesis curve | Project detector preset | Detector count | Rays at 40x40 |
|---|---|---:|---:|
| `CCD(1)(2)(3)` | `GAO_FIG65_CCD123_40x40_FOV120_BOUNDARY` | 3 | 4800 |
| `CCD(2)(5)` | `GAO_FIG65_CCD25_40x40_FOV120_BOUNDARY` | 2 | 3200 |
| `CCD(1)(3)(4)(6)` | `GAO_FIG65_CCD1346_40x40_FOV120_BOUNDARY` | 4 | 6400 |
| `CCD(2)(5)(8)(11)` | `GAO_FIG65_CCD25811_40x40_FOV120_BOUNDARY` | 4 | 6400 |
| `CCD(1)(3)(4)(6)(7)(9)(10)(12)` | `GAO_FIG65_CCD1346791012_40x40_FOV120_BOUNDARY` | 8 | 12800 |
| `Twelve CCDs` | `GAO_FIG65_CCDALL12_40x40_FOV120_BOUNDARY` | 12 | 19200 |

The project mapping preserves the Fig. 6-2 numbering logic by grouping
CCD(1)(2)(3), CCD(4)(5)(6), CCD(7)(8)(9), and CCD(10)(11)(12) on the four
side faces. The side-center combination is therefore CCD(2)(5)(8)(11), and
Gao's selected 8-CCD combination is CCD(1)(3)(4)(6)(7)(9)(10)(12).

## Noise Levels

To reduce the full PINN sweep cost, the initial reproduction uses three noise
levels:

| Noise label | Noise level |
|---|---:|
| `noise00` | 0% |
| `noise01` | 1% |
| `noise02` | 2% |

These levels are enough to reproduce the key Fig. 6-5 trend while avoiding the
extra 0.5% and 1.5% points.

## Run Command

Use the sequential cloud/local script:

```bash
bash docs/commands/run_joint_inverse_gao_fig65_noise012.sh
```

The script performs:

1. ray-table-only generation for each Gao Fig. 6-5 preset;
2. exact pure-absorption reference generation on each ray table;
3. full joint inverse PINN training for the 6 presets at 0%, 1%, and 2% noise.

## Expected Local Time

Measured local reference-generation timing:

| Dataset prep case | Rays | Time |
|---|---:|---:|
| `CCD(2)(5)`, 40x40 | 3200 | about 4.7 s |

Existing local CUDA full inverse timings in this project:

| Prior run | Rays | Time |
|---|---:|---:|
| `12DET_20x20` | 4800 | 260.8 s |
| `12DET_30x30` | 10800 | 260.7 s |
| `12DET_40x40` | 19200 | 261.7 s |
| `12DET_50x50` | 30000 | 380.0 s |
| `8DET_20x20` | 3200 | 328.4 s |
| `4DET_20x20` | 1600 | 313.5 s |

Estimated total for the 18 full PINN trainings:

- optimistic: about 18 x 4.4 min = 79 min;
- conservative: about 18 x 5.5 min = 99 min;
- with reference preparation and file I/O: about 1.5-2.0 hours locally with CUDA.

If CUDA is unavailable and the run falls back to CPU, this sweep should not be
run locally; it should be sent to the cloud GPU server.
