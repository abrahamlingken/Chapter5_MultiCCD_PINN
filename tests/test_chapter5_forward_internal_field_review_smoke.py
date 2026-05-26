import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Current.Evaluation.build_chapter5_forward_internal_field_review import (
    build_internal_field_review,
)


def test_build_chapter5_forward_internal_field_review_smoke():
    summary = build_internal_field_review(
        "formal_fixbc2_v6",
        line_points=21,
        slice_resolution=15,
        g_chunk_points=16,
        pinn_batch=512,
        copy_to_docs=False,
    )
    assert summary["selected_run_name"] == "formal_fixbc2_v6"
    assert "g_centerline" in summary["metrics"]
    assert "g_midplane" in summary["metrics"]
    assert "directional_intensity" in summary["metrics"]

    review_dir = (
        PROJECT_ROOT
        / "Artifacts"
        / "Forward_Formal_Validation"
        / "TH_A_PureAbsorption"
        / "formal_fixbc2_v6"
        / "chapter5_forward_internal_field_review"
    )
    assert (review_dir / "chapter5_forward_internal_field_review_summary.json").exists()
    assert (review_dir / "figures" / "chapter5_forward_g_centerline.png").exists()
    assert (review_dir / "figures" / "chapter5_forward_i_midplane_axial_x.png").exists()
