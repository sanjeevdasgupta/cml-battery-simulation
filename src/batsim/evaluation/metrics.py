"""Performance measures of the estimators across replications.

The measures and their Monte Carlo standard errors follow Morris,
White and Crowther (2019), Using simulation studies to evaluate
statistical methods, Statistics in Medicine 38(11), 2074-2102,
https://doi.org/10.1002/sim.8086. Because the true effect differs
between replications (each has its own weather), bias and error are
computed from the replication-specific errors, estimate minus truth.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

COVERAGE_TOLERANCE = 1e-9
"""Numerical slack when checking whether an interval contains the truth."""


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    """Summarise estimator performance per outcome, horizon and estimator.

    Parameters
    ----------
    results : pandas.DataFrame
        Output of ``run_monte_carlo``: one row per replication,
        outcome, horizon of the true effect and estimator.

    Returns
    -------
    pandas.DataFrame
        One row per outcome, horizon and estimator with the columns
        ``n_replications``, ``mean_true_effect``, ``mean_estimate``,
        ``bias``, ``bias_mcse``, ``relative_bias``, ``error_sd``,
        ``rmse``, ``coverage``, ``coverage_mcse``, ``mean_ci_width``,
        ``mean_runtime_s``, ``mean_extrapolated_share`` and
        ``mean_interference_bias``.
    """
    rows = []
    for (outcome, horizon, estimator), group in results.groupby(
        ["outcome", "horizon", "estimator"], sort=False
    ):
        rows.append(
            {
                "outcome": outcome,
                "horizon": horizon,
                "estimator": estimator,
                **_measures(group),
            }
        )
    return pd.DataFrame(rows)


def _measures(group: pd.DataFrame) -> dict[str, float]:
    """Compute the performance measures for one outcome and estimator."""
    n = len(group)
    truth = group["true_effect"].to_numpy()
    estimate = group["estimate"].to_numpy()
    error = estimate - truth
    error_sd = float(error.std(ddof=1)) if n > 1 else float("nan")
    covered = (group["ci_low"].to_numpy() <= truth + COVERAGE_TOLERANCE) & (
        truth - COVERAGE_TOLERANCE <= group["ci_high"].to_numpy()
    )
    coverage = float(covered.mean())
    mean_truth = float(truth.mean())
    bias = float(error.mean())
    return {
        "n_replications": float(n),
        "mean_true_effect": mean_truth,
        "mean_estimate": float(estimate.mean()),
        "bias": bias,
        "bias_mcse": error_sd / np.sqrt(n),
        "relative_bias": bias / mean_truth if mean_truth else float("nan"),
        "error_sd": error_sd,
        "rmse": float(np.sqrt(np.mean(error**2))),
        "coverage": coverage,
        "coverage_mcse": float(np.sqrt(coverage * (1 - coverage) / n)),
        "mean_ci_width": float(
            (group["ci_high"] - group["ci_low"]).to_numpy().mean()
        ),
        "mean_runtime_s": float(group["runtime_s"].to_numpy().mean()),
        "mean_extrapolated_share": float(
            group["extrapolated_share"].to_numpy().mean()
        ),
        "mean_interference_bias": float(
            group["interference_bias"].to_numpy().mean()
        ),
    }
