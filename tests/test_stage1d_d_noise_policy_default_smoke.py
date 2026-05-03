"""Stage 1D.D default noise-policy smoke test."""

from __future__ import annotations

from Current.Evaluation.generate_ccd_synthetic_dataset import build_parser


def test_stage1d_d_default_noise_source_role_is_contracted() -> None:
    parser = build_parser()
    args = parser.parse_args([])
    assert args.noise_source_array == "contracted"
