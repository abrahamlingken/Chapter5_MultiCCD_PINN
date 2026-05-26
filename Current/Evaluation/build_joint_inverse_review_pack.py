"""Build a lightweight Markdown review pack for a joint inverse run."""

from __future__ import annotations

import argparse
from pathlib import Path

from Current.Utils.io_formats import load_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a lightweight Markdown review pack from a joint inverse summary."
    )
    parser.add_argument("--run-dir", required=True)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    summary_path = run_dir / "joint_inverse_summary.json"
    if not summary_path.exists():
        summary_path = run_dir / "joint_inverse_reconstruction_eval.json"
    summary = load_json(summary_path)
    evaluation = summary["evaluation"]

    lines = [
        "# Joint Inverse Review Pack",
        "",
        f"- Run dir: `{run_dir}`",
        f"- Case: `{summary.get('case_name', 'unknown')}`",
        f"- Quality: `{summary.get('quality_name', summary.get('quality_preset', {}).get('name', 'unknown'))}`",
        "",
        "## Measurement Fit",
        f"- mean_abs_diff: `{evaluation['measurement_fit']['mean_abs_diff']:.6g}`",
        f"- relative_l2: `{evaluation['measurement_fit']['relative_l2']}`",
        f"- mean_relative_error: `{evaluation['measurement_fit']['mean_relative_error']}`",
        "",
        "## Ib Reconstruction",
        f"- mean_abs_diff: `{evaluation['ib_reconstruction']['mean_abs_diff']:.6g}`",
        f"- relative_l2: `{evaluation['ib_reconstruction']['relative_l2']}`",
        "",
        "## Temperature Reconstruction",
        f"- mean_abs_diff_k: `{evaluation['temperature_reconstruction']['mean_abs_diff_k']:.6g}`",
        f"- relative_l2: `{evaluation['temperature_reconstruction']['relative_l2']}`",
        f"- mean_relative_error: `{evaluation['temperature_reconstruction']['mean_relative_error']}`",
        f"- max_relative_error: `{evaluation['temperature_reconstruction']['max_relative_error']}`",
        "",
    ]
    out_path = run_dir / "joint_inverse_review_pack.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(str(out_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
