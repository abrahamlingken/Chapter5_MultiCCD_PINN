from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Current.Configs.forward_quality import get_forward_quality_preset


def test_formal_fixbc2_preset_loads_with_expected_fields():
    preset = get_forward_quality_preset("formal_fixbc2")
    assert preset.tier == "formal_candidate"
    assert preset.boundary_sampling_mode == "surface_sdotn_balanced"
    assert preset.output_layout == "formal_candidate"
    assert preset.residual_weighting.lambda_bc > 1.0
    assert preset.residual_weighting.lambda_bound > 0.0
    assert preset.residual_weighting.lambda_bc_lbfgs is not None
    assert preset.residual_weighting.lambda_bound_lbfgs is not None
    assert preset.residual_weighting.lambda_bound_lbfgs > preset.residual_weighting.lambda_bound_adam
    assert preset.n_coll >= 4096
    assert preset.n_boundary >= 4096
    assert preset.optimizer.residual_chunk_size <= 512
    assert preset.optimizer.adam_iters >= 300
    assert preset.optimizer.lbfgs_max_iter >= 300
    assert len(preset.validation_presets) == 3
