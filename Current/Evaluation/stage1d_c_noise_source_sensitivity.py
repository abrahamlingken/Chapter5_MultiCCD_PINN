"""Run Stage 1D.C noise-source sensitivity experiments."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

try:
    from Current.Evaluation.generate_ccd_synthetic_dataset import (  # noqa: E402
        DEFAULT_MODEL_RUN,
        generate_dataset,
    )
    from Current.Observation.value_contracts import (  # noqa: E402
        compute_array_stats,
        compute_pairwise_change_stats,
    )
    from Current.Utils.io_formats import load_json, save_json  # noqa: E402
    from Current.Utils.paths import ensure_dir, get_artifacts_dir  # noqa: E402
except ModuleNotFoundError:
    project_root_str = str(PROJECT_ROOT)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)
    from Current.Evaluation.generate_ccd_synthetic_dataset import (  # noqa: E402
        DEFAULT_MODEL_RUN,
        generate_dataset,
    )
    from Current.Observation.value_contracts import (  # noqa: E402
        compute_array_stats,
        compute_pairwise_change_stats,
    )
    from Current.Utils.io_formats import load_json, save_json  # noqa: E402
    from Current.Utils.paths import ensure_dir, get_artifacts_dir  # noqa: E402


DEFAULT_BASE_DATASET_DIR = (
    PROJECT_ROOT
    / "Artifacts"
    / "CCD_Synthetic"
    / "TH_A_PureAbsorption"
    / "GI_LOW_INFO_4CAM_16x16"
)
DEFAULT_NOISE_FROM_CONTRACTED_DIR = (
    PROJECT_ROOT
    / "Artifacts"
    / "CCD_Synthetic"
    / "TH_A_PureAbsorption"
    / "GI_LOW_INFO_4CAM_16x16_noise01_from_contracted"
)
DEFAULT_NOISE_FROM_RAW_DIR = (
    PROJECT_ROOT
    / "Artifacts"
    / "CCD_Synthetic"
    / "TH_A_PureAbsorption"
    / "GI_LOW_INFO_4CAM_16x16_noise01_from_raw"
)


def _path_relative_to_project(path_like) -> str:
    path = Path(path_like).resolve()
    try:
        return path.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _load_arrays(dataset_dir: Path) -> dict[str, np.ndarray]:
    arrays = {
        "active": np.load(dataset_dir / "I_exa.npy"),
        "raw": np.load(dataset_dir / "I_exa_raw.npy"),
    }
    contracted_path = dataset_dir / "I_exa_contracted.npy"
    if contracted_path.exists():
        arrays["contracted"] = np.load(contracted_path)
    noise_path = dataset_dir / "I_mea_firstpass.npy"
    if noise_path.exists():
        arrays["noise"] = np.load(noise_path)
    return arrays


def _stats_fields(stats: dict[str, float | int]) -> dict[str, object]:
    return {
        "min": stats["min"],
        "max": stats["max"],
        "mean": stats["mean"],
        "negative_prediction_count": stats["negative_prediction_count"],
        "negative_prediction_fraction": stats["negative_prediction_fraction"],
        "count_above_1": stats["count_above_1"],
        "fraction_above_1": stats["fraction_above_1"],
    }


def _comparison_fields(stats: dict[str, object] | None) -> dict[str, object]:
    if stats is None:
        return {
            "mean_abs_diff_vs_source": None,
            "max_abs_diff_vs_source": None,
            "relative_l2_vs_source": None,
            "fraction_changed": None,
            "number_of_changed_points": None,
        }
    return {
        "mean_abs_diff_vs_source": stats["mean_abs_diff"],
        "max_abs_diff_vs_source": stats["max_abs_diff"],
        "relative_l2_vs_source": stats["relative_l2"],
        "fraction_changed": stats["fraction_changed"],
        "number_of_changed_points": stats["number_of_changed_points"],
    }


def _base_row(
    *,
    object_name: str,
    dataset_dir: Path,
    metadata: dict[str, object],
    value_role: str,
    source_array_role: str,
    noise_level: float | None,
    values,
    comparison: dict[str, object] | None = None,
) -> dict[str, object]:
    stats = compute_array_stats(values)
    row = {
        "object_name": object_name,
        "dataset_dir": _path_relative_to_project(dataset_dir),
        "preset_name": metadata["preset_name"],
        "value_role": value_role,
        "source_array_role": source_array_role,
        "contract_mode": metadata["contract_mode"],
        "noise_level": noise_level,
        "number_of_rays": metadata["number_of_rays"],
        "number_of_cameras": metadata["number_of_cameras"],
        "resolution": metadata["resolution"],
    }
    row.update(_stats_fields(stats))
    row.update(_comparison_fields(comparison))
    return row


def _write_csv(rows: list[dict[str, object]], out_path: Path) -> Path:
    fieldnames = [
        "object_name",
        "dataset_dir",
        "preset_name",
        "value_role",
        "source_array_role",
        "contract_mode",
        "noise_level",
        "number_of_rays",
        "number_of_cameras",
        "resolution",
        "min",
        "max",
        "mean",
        "negative_prediction_count",
        "negative_prediction_fraction",
        "count_above_1",
        "fraction_above_1",
        "mean_abs_diff_vs_source",
        "max_abs_diff_vs_source",
        "relative_l2_vs_source",
        "fraction_changed",
        "number_of_changed_points",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            csv_row = dict(row)
            if isinstance(csv_row.get("resolution"), list):
                csv_row["resolution"] = "x".join(str(v) for v in csv_row["resolution"])
            writer.writerow(csv_row)
    return out_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the Stage 1D.C raw-source vs contracted-source noise sensitivity study."
    )
    parser.add_argument("--camera-preset", default="GI_LOW_INFO_4CAM_16x16")
    parser.add_argument("--case", default="TH_A_PureAbsorption")
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_RUN))
    parser.add_argument(
        "--model-load-preference",
        choices=("state_dict", "full_module"),
        default="state_dict",
    )
    parser.add_argument(
        "--contract-mode",
        choices=("raw", "report_only", "clip_01_firstpass"),
        default="clip_01_firstpass",
    )
    parser.add_argument(
        "--source-intensity-array",
        choices=("auto", "raw", "contracted"),
        default="auto",
    )
    parser.add_argument("--noise-level", type=float, default=0.01)
    parser.add_argument("--noise-seed", type=int, default=321)
    parser.add_argument("--base-dataset-dir", default=str(DEFAULT_BASE_DATASET_DIR))
    parser.add_argument(
        "--contracted-noise-dir", default=str(DEFAULT_NOISE_FROM_CONTRACTED_DIR)
    )
    parser.add_argument("--raw-noise-dir", default=str(DEFAULT_NOISE_FROM_RAW_DIR))
    parser.add_argument(
        "--outdir",
        default=str(
            get_artifacts_dir()
            / "CCD_Synthetic"
            / "stage1d_c_noise_source_sensitivity"
        ),
    )
    return parser


def _generate_dataset_namespace(
    *,
    preset_name: str,
    case_name: str,
    model_path: str,
    model_load_preference: str,
    contract_mode: str,
    source_intensity_array: str,
    outdir: str,
    allow_noise: bool,
    noise_level: float,
    noise_seed: int,
    noise_source_array: str = "auto",
) -> argparse.Namespace:
    return argparse.Namespace(
        camera_preset=preset_name,
        case=case_name,
        model_path=model_path,
        model_load_preference=model_load_preference,
        output_mode="normalized_firstpass",
        contract_mode=contract_mode,
        source_intensity_array=source_intensity_array,
        noise_source_array=noise_source_array,
        outdir=outdir,
        allow_firstpass_noise=allow_noise,
        noise_level=float(noise_level),
        sigma_percent=None,
        noise_seed=int(noise_seed),
    )


def run_noise_source_sensitivity(args: argparse.Namespace) -> dict[str, object]:
    base_dir = ensure_dir(Path(args.base_dataset_dir))
    contracted_dir = ensure_dir(Path(args.contracted_noise_dir))
    raw_dir = ensure_dir(Path(args.raw_noise_dir))
    outdir = ensure_dir(Path(args.outdir))

    generate_dataset(
        _generate_dataset_namespace(
            preset_name=args.camera_preset,
            case_name=args.case,
            model_path=args.model_path,
            model_load_preference=args.model_load_preference,
            contract_mode=args.contract_mode,
            source_intensity_array=args.source_intensity_array,
            outdir=str(base_dir),
            allow_noise=False,
            noise_level=args.noise_level,
            noise_seed=args.noise_seed,
        )
    )
    generate_dataset(
        _generate_dataset_namespace(
            preset_name=args.camera_preset,
            case_name=args.case,
            model_path=args.model_path,
            model_load_preference=args.model_load_preference,
            contract_mode=args.contract_mode,
            source_intensity_array=args.source_intensity_array,
            outdir=str(contracted_dir),
            allow_noise=True,
            noise_level=args.noise_level,
            noise_seed=args.noise_seed,
            noise_source_array="contracted",
        )
    )
    generate_dataset(
        _generate_dataset_namespace(
            preset_name=args.camera_preset,
            case_name=args.case,
            model_path=args.model_path,
            model_load_preference=args.model_load_preference,
            contract_mode=args.contract_mode,
            source_intensity_array=args.source_intensity_array,
            outdir=str(raw_dir),
            allow_noise=True,
            noise_level=args.noise_level,
            noise_seed=args.noise_seed,
            noise_source_array="raw",
        )
    )

    base_metadata = load_json(base_dir / "metadata.json")
    base_arrays = _load_arrays(base_dir)
    contracted_noise_metadata = load_json(contracted_dir / "metadata.json")
    contracted_noise_arrays = _load_arrays(contracted_dir)
    raw_noise_metadata = load_json(raw_dir / "metadata.json")
    raw_noise_arrays = _load_arrays(raw_dir)

    preset_label = str(base_metadata["preset_name"])

    raw_source_stats = compute_array_stats(base_arrays["raw"])
    contracted_source_stats = compute_array_stats(base_arrays["contracted"])
    noise_from_raw_comparison = compute_pairwise_change_stats(
        raw_noise_arrays["noise"],
        base_arrays["raw"],
    )
    noise_from_contracted_comparison = compute_pairwise_change_stats(
        contracted_noise_arrays["noise"],
        base_arrays["contracted"],
    )
    noise_raw_vs_contracted_comparison = compute_pairwise_change_stats(
        raw_noise_arrays["noise"],
        contracted_noise_arrays["noise"],
    )

    rows = [
        _base_row(
            object_name=f"{preset_label} raw source baseline",
            dataset_dir=base_dir,
            metadata=base_metadata,
            value_role="raw_source",
            source_array_role="raw",
            noise_level=None,
            values=base_arrays["raw"],
        ),
        _base_row(
            object_name=f"{preset_label} contracted source baseline",
            dataset_dir=base_dir,
            metadata=base_metadata,
            value_role="contracted_source",
            source_array_role="contracted",
            noise_level=None,
            values=base_arrays["contracted"],
        ),
        _base_row(
            object_name=f"{preset_label} noise01 from raw",
            dataset_dir=raw_dir,
            metadata=raw_noise_metadata,
            value_role="noise_from_raw",
            source_array_role="raw",
            noise_level=float(args.noise_level),
            values=raw_noise_arrays["noise"],
            comparison=noise_from_raw_comparison,
        ),
        _base_row(
            object_name=f"{preset_label} noise01 from contracted",
            dataset_dir=contracted_dir,
            metadata=contracted_noise_metadata,
            value_role="noise_from_contracted",
            source_array_role="contracted",
            noise_level=float(args.noise_level),
            values=contracted_noise_arrays["noise"],
            comparison=noise_from_contracted_comparison,
        ),
    ]

    contracted_reduces_above_one = bool(
        compute_array_stats(contracted_noise_arrays["noise"])["count_above_1"]
        < compute_array_stats(raw_noise_arrays["noise"])["count_above_1"]
    )
    contracted_increases_bias = bool(
        noise_from_contracted_comparison["mean_abs_diff"]
        > noise_from_raw_comparison["mean_abs_diff"]
    )
    recommended_noise_source_role = (
        "contracted"
        if contracted_reduces_above_one and not contracted_increases_bias
        else "raw"
    )
    if contracted_reduces_above_one and contracted_increases_bias:
        # Bias increase is usually tiny in this setting; prefer bounded source if
        # it lowers overshoot materially.
        contracted_mean_abs = float(noise_from_contracted_comparison["mean_abs_diff"])
        raw_mean_abs = float(noise_from_raw_comparison["mean_abs_diff"])
        if contracted_mean_abs <= raw_mean_abs * 1.05:
            recommended_noise_source_role = "contracted"

    payload = {
        "evaluation_kind": "stage1d_c_noise_source_sensitivity",
        "case_name": args.case,
        "camera_preset": args.camera_preset,
        "noise_level": float(args.noise_level),
        "noise_seed": int(args.noise_seed),
        "base_dataset_dir": _path_relative_to_project(base_dir),
        "contracted_noise_dir": _path_relative_to_project(contracted_dir),
        "raw_noise_dir": _path_relative_to_project(raw_dir),
        "rows": rows,
        "comparisons": {
            "raw_source_stats": raw_source_stats,
            "contracted_source_stats": contracted_source_stats,
            "noise_from_raw_vs_source": noise_from_raw_comparison,
            "noise_from_contracted_vs_source": noise_from_contracted_comparison,
            "noise_from_raw_vs_noise_from_contracted": noise_raw_vs_contracted_comparison,
            "contracted_source_reduces_above_1_after_noise": contracted_reduces_above_one,
            "contracted_source_increases_mean_abs_diff_vs_source": contracted_increases_bias,
            "delta_count_above_1_raw_minus_contracted": int(
                compute_array_stats(raw_noise_arrays["noise"])["count_above_1"]
                - compute_array_stats(contracted_noise_arrays["noise"])["count_above_1"]
            ),
            "delta_fraction_above_1_raw_minus_contracted": float(
                compute_array_stats(raw_noise_arrays["noise"])["fraction_above_1"]
                - compute_array_stats(contracted_noise_arrays["noise"])["fraction_above_1"]
            ),
            "delta_mean_abs_diff_vs_source_contracted_minus_raw": float(
                noise_from_contracted_comparison["mean_abs_diff"]
                - noise_from_raw_comparison["mean_abs_diff"]
            ),
            "delta_relative_l2_vs_source_contracted_minus_raw": (
                None
                if noise_from_contracted_comparison["relative_l2"] is None
                or noise_from_raw_comparison["relative_l2"] is None
                else float(
                    noise_from_contracted_comparison["relative_l2"]
                    - noise_from_raw_comparison["relative_l2"]
                )
            ),
        },
        "default_recommended_noise_source_role": recommended_noise_source_role,
        "notes": [
            "The only intended sensitivity variable is the declared source array used to generate I_mea_firstpass.",
            "Both noise branches reuse the same preset, source model, contract mode, noise level, and noise seed.",
            "This remains a first-pass perturbation study, not thesis-grade CCD measurement emulation.",
        ],
    }
    json_path = save_json(payload, outdir / "noise_source_sensitivity_summary.json")
    csv_path = _write_csv(rows, outdir / "noise_source_sensitivity_summary.csv")
    return {
        "payload": payload,
        "json_path": str(json_path),
        "csv_path": str(csv_path),
    }


def main() -> int:
    args = build_parser().parse_args()
    result = run_noise_source_sensitivity(args)
    print(json.dumps(result["payload"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
