from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Current.Evaluation.build_joint_inverse_zface_figures import _mean_std, _ordered_strategies


def test_mean_std_single_row_is_zero_std() -> None:
    mean, std = _mean_std([{"temperature_rmse_k": "8.5"}], "temperature_rmse_k")

    assert mean == 8.5
    assert std == 0.0


def test_ordered_strategies_places_baseline_first() -> None:
    grouped = {
        "Z_DIAG_0.2_0.8": [],
        "BASELINE_12CCD": [],
        "Z_CENTER_0.5": [],
    }

    assert _ordered_strategies(grouped) == [
        "BASELINE_12CCD",
        "Z_CENTER_0.5",
        "Z_DIAG_0.2_0.8",
    ]
