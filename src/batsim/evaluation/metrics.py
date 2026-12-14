"""Performance measures of the estimators across replications.

The measures and their Monte Carlo standard errors follow Morris,
White and Crowther (2019), Using simulation studies to evaluate
statistical methods, Statistics in Medicine 38(11), 2074-2102,
https://doi.org/10.1002/sim.8086. Because the true effect differs
between replications (each has its own weather), bias and error are
computed from the replication-specific errors, estimate minus truth.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

COVERAGE_TOLERANCE = 1e-9
"""Numerical slack when checking whether an interval contains the truth."""

SIDE_TOLERANCE = 1e-9
"""Relative slack below which an estimate counts as equal to the truth,
so that exact estimators (E4) are neither above nor below it."""


DEFAULT_GROUPS = ("outcome", "horizon", "estimator")
"""Columns the main study's results are summarised by."""


def summarise(
    results: pd.DataFrame, by: Sequence[str] = DEFAULT_GROUPS
) -> pd.DataFrame:
    """Summarise estimator performance for each group of results.

    Parameters
    ----------
    results : pandas.DataFrame
        One row per replication and estimate, with the columns
        ``true_effect``, ``estimate``, ``ci_low``, ``ci_high`` and
        ``runtime_s``, and optionally ``extrapolated_share`` and
        ``carryover_bias``.
    by : sequence of str
        Columns that define a group, by default outcome, horizon of
        the true effect and estimator.

    Returns
    -------
    pandas.DataFrame
        One row per group with the ``by`` columns and
        ``n_replications``, ``mean_true_effect``, ``mean_estimate``,
        ``bias``, ``bias_mcse``, ``relative_bias``, ``error_sd``,
        ``rmse``, ``share_above_truth``, ``share_below_truth`` (shares
        of replications whose estimate is above or below the true
        effect, which show whether an estimator errs in one
        direction), ``coverage``, ``coverage_mcse``, ``mean_ci_width``,
        ``mean_runtime_s``, ``mean_extrapolated_share`` and
        ``mean_carryover_bias`` (not a number where the column is
        absent).
    """
    rows = []
    for keys, group in results.groupby(list(by), sort=False):
        rows.append({**dict(zip(by, keys, strict=True)), **_measures(group)})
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
    slack = SIDE_TOLERANCE * np.maximum(1.0, np.abs(truth))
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
        "share_above_truth": float((error > slack).mean()),
        "share_below_truth": float((error < -slack).mean()),
        "coverage": coverage,
        "coverage_mcse": float(np.sqrt(coverage * (1 - coverage) / n)),
        "mean_ci_width": float(
            (group["ci_high"] - group["ci_low"]).to_numpy().mean()
        ),
        "mean_runtime_s": float(group["runtime_s"].to_numpy().mean()),
        "mean_extrapolated_share": _optional_mean(group, "extrapolated_share"),
        "mean_carryover_bias": _optional_mean(group, "carryover_bias"),
    }


def _optional_mean(group: pd.DataFrame, column: str) -> float:
    """Mean of a column, or not a number if the results lack it."""
    if column not in group:
        return float("nan")
    return float(group[column].to_numpy().mean())
