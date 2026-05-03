from __future__ import annotations

from argparse import Namespace
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Current.Evaluation.stage2a_f_forward_mismatch_diagnosis import run_stage2a_f_diagnosis


def test_stage2a_f_forward_mismatch_diagnosis_smoke():
    summary = run_stage2a_f_diagnosis(
        Namespace(
            case="TH_A_PureAbsorption",
            presets=["GI_LOW_INFO_4CAM_16x16"],
            reference_name="REF_PURE_ABS_UNIT_CUBE_CONSTANT",
            make_figures=False,
        )
    )
    assert summary["restricted_phase"] is True
    for key in (
        "geometry_audit_summary_path",
        "scale_audit_summary_path",
        "clustering_summary_path",
        "microbenchmark_summary_path",
        "checkpoint_comparison_summary_path",
        "structured_diagnosis_path",
    ):
        value = summary[key]
        assert value is not None
        assert not Path(str(value)).is_absolute()
