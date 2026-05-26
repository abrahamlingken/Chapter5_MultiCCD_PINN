"""Stage 2A forward-reference dataset smoke tests."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Current.Configs.reference_benchmarks import get_reference_benchmark  # noqa: E402
from Current.Evaluation.generate_forward_reference_dataset import (  # noqa: E402
    generate_reference_dataset,
)
from Current.Utils.io_formats import (  # noqa: E402
    STAGE1C_OBSERVATION_FIELDS,
    load_json,
    save_ray_table_npz,
)


def test_reference_benchmark_configs_load() -> None:
    config = get_reference_benchmark("REF_PURE_ABS_UNIT_CUBE_CONSTANT")
    assert config.reference_type == "analytic"
    assert config.case_name == "TH_A_PureAbsorption"
    ray_integral = get_reference_benchmark("REF_PURE_ABS_UNIT_CUBE_RAY_INTEGRAL")
    assert ray_integral.reference_type == "ray_integral"


def test_generate_forward_reference_dataset_writes_outputs() -> None:
    tmp_root = ROOT / ".pytest_tmp_stage2a_reference"
    shutil.rmtree(tmp_root, ignore_errors=True)
    tmp_root.mkdir(parents=True, exist_ok=True)
    try:
        ray_table_path = tmp_root / "input_ray_table.npz"
        save_ray_table_npz(
            ray_table_path,
            required_fields=STAGE1C_OBSERVATION_FIELDS,
            camera_id=np.array([0], dtype=np.int64),
            pixel_id=np.array([0], dtype=np.int64),
            ray_id=np.array([0], dtype=np.int64),
            rb_x=np.array([1.0], dtype=np.float64),
            rb_y=np.array([0.5], dtype=np.float64),
            rb_z=np.array([0.5], dtype=np.float64),
            theta=np.array([0.5 * np.pi], dtype=np.float64),
            phi=np.array([0.0], dtype=np.float64),
            dir_x=np.array([1.0], dtype=np.float64),
            dir_y=np.array([0.0], dtype=np.float64),
            dir_z=np.array([0.0], dtype=np.float64),
            wavelength_nm=np.array([560.0], dtype=np.float64),
            preset_name=np.array(["GI_LOW_INFO_4CAM_16x16"]),
            case_name=np.array(["TH_A_PureAbsorption"]),
        )
        outdir = tmp_root / "reference_out"
        for reference_name, expected_type in (
            ("REF_PURE_ABS_UNIT_CUBE_CONSTANT", "analytic"),
            ("REF_PURE_ABS_UNIT_CUBE_RAY_INTEGRAL", "ray_integral"),
        ):
            outdir = tmp_root / f"reference_out_{expected_type}"
            summary = generate_reference_dataset(
                SimpleNamespace(
                    reference_name=reference_name,
                    case="TH_A_PureAbsorption",
                    observation_backend="camera_pinhole",
                    camera_preset="GI_LOW_INFO_4CAM_16x16",
                    detector_preset="GI_LOW_INFO_4DET_20x20_FOV120",
                    source_dataset_dir=None,
                    ray_table_path=str(ray_table_path),
                    radiance_mode="normalized",
                    num_steps=64,
                    allow_direction_mismatch=False,
                    direction_mismatch_atol=1.0e-8,
                    outdir=str(outdir),
                )
            )
            metadata = load_json(outdir / "reference_metadata.json")
            assert summary["reference_type"] == expected_type
            assert (outdir / "I_ref.npy").exists()
            assert (outdir / "path_length.npy").exists()
            assert (outdir / "reference_metadata.json").exists()
            assert (outdir / "reference_summary.json").exists()
            assert metadata["direction_source"] == "dir_xyz"
            assert metadata["direction_consistency"]["direction_consistency_passed"] is True
            assert metadata["path_length_path"].endswith("path_length.npy")
            assert metadata["temperature_max_k"] > metadata["temperature_min_k"]
            assert metadata["reference_radiance_max"] >= metadata["reference_radiance_min"]
            assert metadata["source_term_mean"] > 0.0
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
