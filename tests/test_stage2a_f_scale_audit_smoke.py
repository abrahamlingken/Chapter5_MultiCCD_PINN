from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Current.Evaluation.stage2a_f_forward_mismatch_diagnosis import (
    fit_affine_model,
    fit_path_response_model,
    fit_zero_intercept_model,
)


def test_stage2a_f_scale_fit_helpers_smoke():
    ref = np.linspace(0.2, 0.9, 32)
    raw = 0.45 * ref + 0.5
    affine = fit_affine_model(ref, raw)
    assert abs(affine["a"] - 0.45) < 1.0e-10
    assert abs(affine["b"] - 0.5) < 1.0e-10

    scale_only = fit_zero_intercept_model(ref, raw)
    assert scale_only["a0"] > 1.0

    path_length = np.linspace(0.05, 1.2, 64)
    target = 0.52 * (1.0 - np.exp(-1.5 * path_length)) + 0.61
    path_fit = fit_path_response_model(path_length, target, kappa_grid=np.linspace(0.5, 2.5, 200))
    assert abs(path_fit["kappa_eff"] - 1.5) < 0.05
    assert abs(path_fit["A"] - 0.52) < 0.02
    assert abs(path_fit["B"] - 0.61) < 0.02
