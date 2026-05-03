"""Consistency checks for Stage 2A.G loss-weight sweep artifacts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

try:
    from Current.Utils.io_formats import load_json  # noqa: E402
except ModuleNotFoundError:
    project_root_str = str(PROJECT_ROOT)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)
    from Current.Utils.io_formats import load_json  # noqa: E402


def _path_relative_to_project(path_like) -> str:
    path = Path(path_like).resolve()
    try:
        return path.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _check_relative_path(path_value: str, *, scope: str) -> None:
    if Path(path_value).is_absolute():
        raise AssertionError(f"{scope} must remain relative: {path_value}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Check Stage 2A.G loss-weight sweep artifacts.")
    parser.add_argument(
        "--artifact-root",
        default=str(
            PROJECT_ROOT
            / "Artifacts"
            / "Forward_Mismatch_Diagnosis"
            / "TH_A_PureAbsorption"
            / "stage2a_g_loss_weight_sweep"
        ),
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    artifact_root = Path(args.artifact_root)
    summary_path = artifact_root / "stage2a_g_loss_weight_sweep_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing summary: {summary_path}")
    summary = load_json(summary_path)
    recommended_strategy = summary.get("recommended_strategy")
    if recommended_strategy is None:
        raise AssertionError("recommended_strategy must be present.")
    seen = set()
    for row in summary["strategies"]:
        for key in ("model_run_dir", "dataset_dir", "comparison_dir"):
            _check_relative_path(str(row[key]), scope=f"summary[{row['strategy_name']}].{key}")
            if not (PROJECT_ROOT / str(row[key])).exists():
                raise FileNotFoundError(f"Referenced path does not exist: {row[key]}")
        comparison_dir = PROJECT_ROOT / str(row["comparison_dir"])
        raw_summary = load_json(comparison_dir / "comparison_summary_raw_vs_ref.json")
        active_summary = load_json(comparison_dir / "comparison_summary_active_vs_ref.json")
        if raw_summary["comparison_kind"] != "raw_vs_ref":
            raise AssertionError("raw comparison kind mismatch.")
        if active_summary["comparison_kind"] != "active_vs_ref":
            raise AssertionError("active comparison kind mismatch.")
        if int(raw_summary["number_of_rays"]) != int(active_summary["number_of_rays"]):
            raise AssertionError("raw/active ray counts must match.")
        seen.add(str(row["strategy_name"]))

    if recommended_strategy not in seen:
        raise AssertionError("recommended_strategy must reference an existing strategy.")

    figure_manifest_path = summary.get("figure_manifest_path")
    if figure_manifest_path is None:
        raise AssertionError("figure_manifest_path must be present.")
    _check_relative_path(str(figure_manifest_path), scope="figure_manifest_path")
    manifest = load_json(PROJECT_ROOT / str(figure_manifest_path))
    for entry in manifest["figures"]:
        figure_path = str(entry["figure_path"])
        _check_relative_path(figure_path, scope=f"figure_manifest[{entry['figure_name']}]")
        if not (PROJECT_ROOT / figure_path).exists():
            raise FileNotFoundError(f"Missing figure: {figure_path}")

    print(f"checked_stage2a_g_summary={_path_relative_to_project(summary_path)}")
    print("stage2a_g_consistency_check = PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
