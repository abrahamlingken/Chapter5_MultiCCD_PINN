"""Stage 2A.R plotting smoke tests."""

from __future__ import annotations

import csv
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Current.Evaluation.plot_stage2a_r_forward_reference import (  # noqa: E402
    generate_stage2a_r_figures,
)
from Current.Utils.io_formats import save_json  # noqa: E402
from Current.Utils.paths import ensure_dir, get_artifacts_dir  # noqa: E402


def _write_per_ray_csv(csv_path: Path) -> None:
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "index",
                "camera_id",
                "pixel_id",
                "ray_id",
                "surface_id",
                "rb_x",
                "rb_y",
                "rb_z",
                "dir_x",
                "dir_y",
                "dir_z",
                "theta",
                "phi",
                "path_length",
                "I_ref",
                "I_pred",
                "I_raw",
                "I_active",
                "signed_diff",
                "abs_diff",
                "comparison_kind",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "index": 0,
                "camera_id": 0,
                "pixel_id": 0,
                "ray_id": 0,
                "surface_id": 1,
                "rb_x": 1.0,
                "rb_y": 0.5,
                "rb_z": 0.5,
                "dir_x": 1.0,
                "dir_y": 0.0,
                "dir_z": 0.0,
                "theta": 1.57079632679,
                "phi": 0.0,
                "path_length": 0.5,
                "I_ref": 0.8,
                "I_pred": 0.75,
                "I_raw": 0.75,
                "I_active": 0.72,
                "signed_diff": -0.05,
                "abs_diff": 0.05,
                "comparison_kind": "raw_vs_ref",
            }
        )


def test_generate_stage2a_r_figures_writes_manifest() -> None:
    case_name = "UNITTEST_STAGE2A_R"
    case_root = get_artifacts_dir() / "Forward_Reference" / case_name
    shutil.rmtree(case_root, ignore_errors=True)
    try:
        reference_dir = ensure_dir(
            case_root / "GI_LOW_INFO_4CAM_16x16" / "REF_PURE_ABS_UNIT_CUBE_CONSTANT"
        )
        _write_per_ray_csv(reference_dir / "per_ray_comparison_raw_vs_ref.csv")
        _write_per_ray_csv(reference_dir / "per_ray_comparison_active_vs_ref.csv")
        save_json(
            {
                "stage_label": "Stage 2A.R",
                "case_name": case_name,
                "presets": ["GI_LOW_INFO_4CAM_16x16"],
                "preset_rows": [
                    {
                        "preset_name": "GI_LOW_INFO_4CAM_16x16",
                        "references": [
                            {
                                "reference_name": "REF_PURE_ABS_UNIT_CUBE_CONSTANT",
                                "raw_vs_ref": {
                                    "mean_abs_diff": 0.05,
                                    "relative_l2": 0.1,
                                    "by_camera_summary": [
                                        {"camera_id": 0, "mean_abs_diff": 0.05}
                                    ],
                                },
                                "active_vs_ref": {
                                    "mean_abs_diff": 0.04,
                                    "relative_l2": 0.08,
                                    "by_camera_summary": [
                                        {"camera_id": 0, "mean_abs_diff": 0.04}
                                    ],
                                },
                            }
                        ],
                        "reference_crosscheck": {
                            "preset_name": "GI_LOW_INFO_4CAM_16x16",
                            "mean_abs_diff": 1.0e-6,
                            "max_abs_diff": 1.0e-5,
                        },
                    }
                ],
            },
            case_root / "stage2a_r_review_summary.json",
        )
        manifest = generate_stage2a_r_figures(
            case_name=case_name,
            presets=["GI_LOW_INFO_4CAM_16x16"],
        )
        manifest_path = ROOT / manifest["figure_manifest_path"]
        assert manifest_path.exists()
    finally:
        shutil.rmtree(case_root, ignore_errors=True)
