from __future__ import annotations

import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Current.Evaluation.evaluate_chapter4_casea_boundary_directional import (
    evaluate_chapter4_casea_boundary_directional,
)


def test_chapter4_casea_boundary_directional_eval_smoke() -> None:
    outdir = PROJECT_ROOT / ".pytest_tmp_chapter4_boundary_smoke"
    if outdir.exists():
        shutil.rmtree(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    try:
        summary = evaluate_chapter4_casea_boundary_directional(
            outdir=outdir,
            surface_points_per_face=4,
            directions_per_point=2,
            quadrature_order=32,
            sampling_seed=123,
            model_batch_size=64,
            exact_chunk_size=32,
        )

        assert summary["audit_name"] == "chapter4_casea_boundary_directional"
        assert summary["overall"]["count"] == 48
        assert len(summary["by_surface"]) == 6
        assert len(summary["by_sdotn"]) >= 1
        assert "micro_ray" in summary
        assert (outdir / "chapter4_casea_boundary_directional_summary.json").exists()
        assert (outdir / "chapter4_casea_boundary_directional_metric_table.csv").exists()
    finally:
        if outdir.exists():
            shutil.rmtree(outdir)
