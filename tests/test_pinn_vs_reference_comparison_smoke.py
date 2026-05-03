"""Stage 2A PINN-vs-reference comparison smoke tests."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Current.Evaluation.compare_pinn_vs_reference import compare_dataset_vs_reference  # noqa: E402
from Current.Utils.io_formats import STAGE1C_OBSERVATION_FIELDS, save_json, save_ray_table_npz  # noqa: E402


def test_compare_pinn_vs_reference_emits_both_summaries() -> None:
    tmp_root = ROOT / ".pytest_tmp_stage2a_compare"
    shutil.rmtree(tmp_root, ignore_errors=True)
    tmp_root.mkdir(parents=True, exist_ok=True)
    try:
        dataset_dir = tmp_root / "dataset"
        reference_dir = tmp_root / "reference"
        dataset_dir.mkdir(parents=True, exist_ok=True)
        reference_dir.mkdir(parents=True, exist_ok=True)

        ray_kwargs = dict(
            required_fields=STAGE1C_OBSERVATION_FIELDS,
            camera_id=np.array([0, 0], dtype=np.int64),
            pixel_id=np.array([0, 1], dtype=np.int64),
            ray_id=np.array([0, 1], dtype=np.int64),
            rb_x=np.array([1.0, 1.0], dtype=np.float64),
            rb_y=np.array([0.5, 0.25], dtype=np.float64),
            rb_z=np.array([0.5, 0.5], dtype=np.float64),
            theta=np.array([0.5 * np.pi, 0.5 * np.pi], dtype=np.float64),
            phi=np.array([0.0, 0.0], dtype=np.float64),
            dir_x=np.array([1.0, 1.0], dtype=np.float64),
            dir_y=np.array([0.0, 0.0], dtype=np.float64),
            dir_z=np.array([0.0, 0.0], dtype=np.float64),
            wavelength_nm=np.array([560.0, 560.0], dtype=np.float64),
            preset_name=np.array(["GI_LOW_INFO_4CAM_16x16", "GI_LOW_INFO_4CAM_16x16"]),
            case_name=np.array(["TH_A_PureAbsorption", "TH_A_PureAbsorption"]),
            surface_id=np.array([1, 1], dtype=np.int64),
        )
        save_ray_table_npz(dataset_dir / "ray_table.npz", **ray_kwargs)
        save_ray_table_npz(reference_dir / "ray_table.npz", **ray_kwargs)

        np.save(dataset_dir / "I_exa.npy", np.array([0.8, 0.7], dtype=np.float64))
        np.save(dataset_dir / "I_exa_raw.npy", np.array([0.9, 0.8], dtype=np.float64))
        np.save(reference_dir / "I_ref.npy", np.array([1.0, 0.75], dtype=np.float64))
        np.save(reference_dir / "path_length.npy", np.array([0.6, 0.75], dtype=np.float64))

        save_json(
            {
                "dataset_dir": "tmp/dataset",
                "case_name": "TH_A_PureAbsorption",
                "preset_name": "GI_LOW_INFO_4CAM_16x16",
                "active_array_role": "contracted",
                "source_intensity_array": "contracted",
                "radiance_mode": "normalized",
            },
            dataset_dir / "metadata.json",
        )
        save_json(
            {
                "reference_dir": "tmp/reference",
                "reference_name": "REF_PURE_ABS_UNIT_CUBE_CONSTANT",
                "reference_type": "analytic",
                "path_length_path": "tmp/reference/path_length.npy",
            },
            reference_dir / "reference_metadata.json",
        )

        result = compare_dataset_vs_reference(
            SimpleNamespace(
                dataset_dir=str(dataset_dir),
                reference_dir=str(reference_dir),
                outdir=str(reference_dir),
            )
        )
        assert result["raw_vs_ref"]["comparison_kind"] == "raw_vs_ref"
        assert result["active_vs_ref"]["comparison_kind"] == "active_vs_ref"
        assert "rmse" in result["raw_vs_ref"]
        assert "path_length_binned_summary" in result["active_vs_ref"]
        assert "by_camera_summary" in result["active_vs_ref"]
        assert (reference_dir / "comparison_summary_raw_vs_ref.json").exists()
        assert (reference_dir / "comparison_summary_active_vs_ref.json").exists()
        assert (reference_dir / "per_ray_comparison_raw_vs_ref.csv").exists()
        assert (reference_dir / "per_ray_comparison_active_vs_ref.csv").exists()
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
