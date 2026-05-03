# New file for: Chapter5_MultiCCD_PINN Stage 1C.B
"""Run a restricted Stage 1C.B first-pass information sweep.

This script takes the MATLAB package's "more positions x more directions ->
different information content" idea and maps it into the current Chapter 5
observation layer. It does not run a thesis-grade sensitivity study; it only
generates a compact first-pass sweep across the low/mid/high observation tiers.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

try:
    from Current.Configs.camera_presets import CAMERA_PRESETS, get_camera_preset  # noqa: E402
    from Current.Evaluation.generate_ccd_synthetic_dataset import (  # noqa: E402
        DEFAULT_MODEL_RUN,
        SUPPORTED_PRESETS,
        generate_dataset,
    )
    from Current.Utils.io_formats import save_json  # noqa: E402
    from Current.Utils.paths import ensure_dir, get_artifacts_dir  # noqa: E402
except ModuleNotFoundError:
    project_root_str = str(PROJECT_ROOT)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)
    from Current.Configs.camera_presets import CAMERA_PRESETS, get_camera_preset  # noqa: E402
    from Current.Evaluation.generate_ccd_synthetic_dataset import (  # noqa: E402
        DEFAULT_MODEL_RUN,
        SUPPORTED_PRESETS,
        generate_dataset,
    )
    from Current.Utils.io_formats import save_json  # noqa: E402
    from Current.Utils.paths import ensure_dir, get_artifacts_dir  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for the Stage 1C.B sweep."""
    parser = argparse.ArgumentParser(
        description=(
            "Run a restricted Stage 1C.B first-pass information sweep across "
            "low / mid / high observation presets."
        )
    )
    parser.add_argument(
        "--presets",
        nargs="*",
        default=list(SUPPORTED_PRESETS),
        help="Preset names to include in the restricted sweep.",
    )
    parser.add_argument(
        "--case",
        default="TH_A_PureAbsorption",
        help="Thermal case name. Stage 1C.B currently supports TH_A only.",
    )
    parser.add_argument(
        "--model-path",
        default=str(DEFAULT_MODEL_RUN),
        help="Path to a model checkpoint or a Stage 1B/1B.2 run directory.",
    )
    parser.add_argument(
        "--model-load-preference",
        choices=("state_dict", "full_module"),
        default="state_dict",
        help="Preferred checkpoint style when a run directory provides both.",
    )
    parser.add_argument(
        "--output-root",
        default=None,
        help="Dataset root directory. Defaults to Artifacts/CCD_Synthetic.",
    )
    parser.add_argument(
        "--sweep-outdir",
        default=None,
        help="Sweep-summary directory. Defaults to Artifacts/CCD_Synthetic/stage1c_b_sweep.",
    )
    parser.add_argument(
        "--allow-firstpass-noise",
        action="store_true",
        help="Opt-in first-pass noise for all sweep members.",
    )
    parser.add_argument(
        "--noise-level",
        type=float,
        default=0.01,
        help="Noise level used only when --allow-firstpass-noise is enabled.",
    )
    parser.add_argument(
        "--noise-seed",
        type=int,
        default=123,
        help="Base RNG seed used only when --allow-firstpass-noise is enabled.",
    )
    return parser


def _write_csv(rows: list[dict[str, object]], out_path: Path) -> Path:
    """Write a flat sweep summary CSV."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "preset_name",
        "information_tier",
        "dataset_dir",
        "number_of_cameras",
        "resolution",
        "number_of_rays",
        "whether_noise_was_applied",
        "I_exa_min",
        "I_exa_max",
        "I_exa_mean",
        "negative_prediction_count",
        "negative_prediction_fraction",
        "count_above_1",
        "fraction_above_1",
        "source_model_artifact",
        "source_model_artifact_type",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "preset_name": row["preset_name"],
                    "information_tier": row["information_tier"],
                    "dataset_dir": row["dataset_dir"],
                    "number_of_cameras": row["number_of_cameras"],
                    "resolution": "x".join(str(v) for v in row["resolution"]),
                    "number_of_rays": row["number_of_rays"],
                    "whether_noise_was_applied": row["whether_noise_was_applied"],
                    "I_exa_min": row["I_exa_min"],
                    "I_exa_max": row["I_exa_max"],
                    "I_exa_mean": row["I_exa_mean"],
                    "negative_prediction_count": row["negative_prediction_count"],
                    "negative_prediction_fraction": row["negative_prediction_fraction"],
                    "count_above_1": row["count_above_1"],
                    "fraction_above_1": row["fraction_above_1"],
                    "source_model_artifact": row["source_model_artifact"],
                    "source_model_artifact_type": row["source_model_artifact_type"],
                }
            )
    return out_path


def run_sweep(args: argparse.Namespace) -> dict[str, object]:
    """Run the restricted Stage 1C.B sweep and write summary artifacts."""
    output_root = (
        Path(args.output_root)
        if args.output_root is not None
        else get_artifacts_dir() / "CCD_Synthetic"
    )
    output_root = ensure_dir(output_root)
    sweep_outdir = (
        Path(args.sweep_outdir)
        if args.sweep_outdir is not None
        else output_root / "stage1c_b_sweep"
    )
    sweep_outdir = ensure_dir(sweep_outdir)

    rows: list[dict[str, object]] = []
    for index, preset_name in enumerate(args.presets):
        preset = get_camera_preset(preset_name)
        dataset_args = argparse.Namespace(
            camera_preset=preset_name,
            case=args.case,
            model_path=args.model_path,
            model_load_preference=args.model_load_preference,
            outdir=str(output_root / args.case / preset_name),
            allow_firstpass_noise=bool(args.allow_firstpass_noise),
            noise_level=float(args.noise_level),
            sigma_percent=None,
            noise_seed=int(args.noise_seed + index),
        )
        result = generate_dataset(dataset_args)
        summary = dict(result["dataset_summary"])
        summary["stage_scope"] = preset.stage_scope
        rows.append(summary)

    payload = {
        "sweep_kind": "stage1c_b_restricted_firstpass_information_sweep",
        "case_name": args.case,
        "included_presets": list(args.presets),
        "known_camera_presets": sorted(CAMERA_PRESETS),
        "noise_enabled": bool(args.allow_firstpass_noise),
        "noise_level": float(args.noise_level) if args.allow_firstpass_noise else None,
        "rows": rows,
        "notes": [
            "This sweep is inspired by the MATLAB package's information ladder.",
            "It is a restricted Stage 1C.B first-pass study, not a thesis-grade sensitivity conclusion.",
            "The organization remains matrix-inspired and row-major rather than an explicit full response matrix.",
        ],
    }
    json_path = save_json(payload, sweep_outdir / "sweep_summary.json")
    csv_path = _write_csv(rows, sweep_outdir / "sweep_summary.csv")
    return {
        "payload": payload,
        "json_path": str(json_path),
        "csv_path": str(csv_path),
    }


def main() -> int:
    """CLI entry point."""
    args = build_parser().parse_args()
    result = run_sweep(args)
    print(json.dumps(result["payload"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
