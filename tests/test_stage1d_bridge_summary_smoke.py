"""Stage 1D.B bridge-summary smoke test."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BRIDGE_SUMMARY = (
    ROOT
    / "Artifacts"
    / "CCD_Synthetic"
    / "TH_A_PureAbsorption"
    / "GI_BRIDGE_PILOT_2CAM_8x8_scientific"
    / "dataset_summary.json"
)


def test_stage1d_bridge_summary_contains_risk_fields() -> None:
    summary = json.loads(BRIDGE_SUMMARY.read_text("utf-8"))
    assert summary["source_intensity_array"] == "scientific_bridge"
    assert summary["scientific_bridge_source_array"] == "raw"
    assert "bridge_active_scale_ratio_mean" in summary
    assert "bridge_active_scale_ratio_max" in summary
    assert "bridge_active_extreme_amplification_present" in summary
    assert summary["bridge_active_scale_ratio_mean"] is not None
