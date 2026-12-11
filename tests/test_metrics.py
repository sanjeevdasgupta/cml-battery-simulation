import numpy as np
import pandas as pd
import pytest

from batsim.evaluation.metrics import summarise


def _results(
    truth: list[float], estimate: list[float], half_width: float
) -> pd.DataFrame:
    n = len(truth)
    estimate_array = np.array(estimate)
    return pd.DataFrame(
        {
            "replication": range(n),
            "seed": range(n),
            "outcome": "mean_price",
            "horizon": "short_run",
            "true_effect": truth,
            "estimator": "example",
            "estimate": estimate,
            "std_error": half_width / 1.96,
            "ci_low": estimate_array - half_width,
            "ci_high": estimate_array + half_width,
            "runtime_s": 0.1,
            "extrapolated_share": float("nan"),
            "interference_bias": float("nan"),
        }
    )


def test_bias_rmse_and_coverage_on_known_numbers() -> None:
    # Errors are +1, -1, +3, +1: bias 1, RMSE sqrt(12 / 4).
    results = _results(
        truth=[10.0, 20.0, 30.0, 40.0],
        estimate=[11.0, 19.0, 33.0, 41.0],
        half_width=1.5,
    )
    row = summarise(results).iloc[0]
    assert row["bias"] == pytest.approx(1.0)
    assert row["rmse"] == pytest.approx(np.sqrt(3.0))
    assert row["error_sd"] == pytest.approx(np.std([1, -1, 3, 1], ddof=1))
    assert row["bias_mcse"] == pytest.approx(row["error_sd"] / 2.0)
    # The interval misses the truth only where the error is 3.
    assert row["coverage"] == pytest.approx(0.75)
    assert row["mean_ci_width"] == pytest.approx(3.0)
    assert row["relative_bias"] == pytest.approx(1.0 / 25.0)


def test_exact_estimator_has_zero_bias_and_full_coverage() -> None:
    results = _results([5.0, 6.0, 7.0], [5.0, 6.0, 7.0], half_width=0.0)
    row = summarise(results).iloc[0]
    assert row["bias"] == 0.0
    assert row["rmse"] == 0.0
    assert row["coverage"] == 1.0


def test_one_row_per_outcome_and_estimator() -> None:
    first = _results([1.0, 2.0], [1.0, 2.0], 0.5)
    second = first.assign(estimator="other")
    summary = summarise(pd.concat([first, second]))
    assert len(summary) == 2
    assert set(summary["estimator"]) == {"example", "other"}
