import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Current.Evaluation.build_chapter5_forward_review_pack import build_review_pack


def test_build_chapter5_forward_review_pack_smoke():
    summary = build_review_pack("formal_fixbc2_v6", copy_to_docs=False)
    assert summary["selected_run_name"] == "formal_fixbc2_v6"
    assert len(summary["generated_figures"]) >= 4
    assert "GI_LOW_INFO_4CAM_16x16" in summary["representative_cameras"]

    artifact_dir = Path(summary["selected_run_artifact_dir"])
    review_dir = Path.cwd() / artifact_dir / "chapter5_forward_visual_review"
    assert (review_dir / "chapter5_forward_visual_review_summary.json").exists()
    assert (review_dir / "figures" / "chapter5_forward_representative_panels.png").exists()
