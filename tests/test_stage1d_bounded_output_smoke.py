"""Stage 1D.A bounded-output smoke tests."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Current.Observation.value_contracts import (  # noqa: E402
    SUPPORTED_CONTRACT_MODES,
    apply_value_contract,
)


def test_stage1d_contract_modes_are_available() -> None:
    assert "raw" in SUPPORTED_CONTRACT_MODES
    assert "report_only" in SUPPORTED_CONTRACT_MODES
    assert "clip_01_firstpass" in SUPPORTED_CONTRACT_MODES


def test_stage1d_raw_vs_contracted_logic() -> None:
    values = [-0.2, 0.2, 0.8, 1.4]
    report_only = apply_value_contract(values, contract_mode="report_only")
    clipped = apply_value_contract(values, contract_mode="clip_01_firstpass")

    assert report_only["whether_contracted_array_was_generated"] is False
    assert clipped["whether_contracted_array_was_generated"] is True
    assert clipped["raw_count_outside_contract"] == 2
    assert clipped["count_outside_contract_after_processing"] == 0
