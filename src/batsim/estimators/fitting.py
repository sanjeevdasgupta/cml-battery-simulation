"""Bounded least squares that is robust to poorly scaled designs.

Designs that mix indicator columns (0 or 1) with columns in megawatts
can be badly conditioned. Each column is therefore scaled to unit
length before solving, which leaves the solution unchanged; positive
scaling keeps the bounds (zero or infinite) as they are. If the
solver's singular value decomposition still fails, the problem is
solved again with a negligible ridge penalty.
"""

from __future__ import annotations

import numpy as np
from scipy import optimize

from batsim.types import FloatArray

RIDGE = 1e-8
"""Ridge penalty, relative to unit-length columns, used only when the
unpenalised problem cannot be solved."""


def bounded_least_squares(
    design: FloatArray,
    target: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
) -> FloatArray:
    """Minimise ``|design @ x - target|`` with ``lower <= x <= upper``.

    Parameters
    ----------
    design : numpy.ndarray of float
        Design matrix, one row per observation.
    target : numpy.ndarray of float
        Observations.
    lower, upper : numpy.ndarray of float
        Bounds of each coefficient; only 0 and infinite bounds are
        used, which column scaling leaves unchanged.

    Returns
    -------
    numpy.ndarray of float
        Coefficients of the original, unscaled columns.
    """
    norms = np.linalg.norm(design, axis=0)
    norms[norms == 0] = 1.0
    scaled = design / norms
    try:
        result = optimize.lsq_linear(
            scaled, target, bounds=(lower, upper), method="bvls"
        )
    except np.linalg.LinAlgError:
        n_columns = scaled.shape[1]
        penalised = np.vstack([scaled, np.sqrt(RIDGE) * np.eye(n_columns)])
        result = optimize.lsq_linear(
            penalised,
            np.concatenate([target, np.zeros(n_columns)]),
            bounds=(lower, upper),
            method="bvls",
        )
    coefficients: FloatArray = result.x / norms
    return coefficients


MIN_SEGMENT_SHARE = 0.01
"""Smallest share of observations each spline segment must contain."""
MIN_SEGMENT_WIDTH_SHARE = 0.01
"""Smallest width of a segment, and smallest distance observations must
lie beyond the outermost knots to count, as a share of the data range."""


def spline_knots(values: FloatArray, n_knots: int) -> FloatArray:
    """Return knots at quantiles, with enough observations around each.

    Knots start at evenly spaced quantiles of ``values``. Data with many
    tied values (for example thermal output at its must-run level)
    would otherwise give segments without observations, or with
    observations only a rounding error away from a knot, whose slopes
    are not determined. A knot is therefore kept only if it lies at
    least ``MIN_SEGMENT_WIDTH_SHARE`` of the data range beyond the
    previous kept knot and at least ``MIN_SEGMENT_SHARE`` of the
    observations lie between the two; the first knot needs as many
    observations clearly below it, and the last as many clearly above.

    Parameters
    ----------
    values : numpy.ndarray of float
        Observations of the spline's input.
    n_knots : int
        Number of knots to start from.

    Returns
    -------
    numpy.ndarray of float
        Knots in rising order; empty if the data cannot support any.
    """
    ordered = np.sort(np.asarray(values, dtype=np.float64))
    minimum = max(1, int(np.ceil(MIN_SEGMENT_SHARE * len(ordered))))
    gap = MIN_SEGMENT_WIDTH_SHARE * float(ordered[-1] - ordered[0])
    candidates = np.quantile(ordered, np.linspace(0, 1, n_knots + 2)[1:-1])
    kept: list[float] = []
    for knot in candidates:
        if kept:
            enough = knot - kept[-1] >= gap and (
                np.searchsorted(ordered, knot)
                - np.searchsorted(ordered, kept[-1], side="right")
                >= minimum
            )
        else:
            enough = np.searchsorted(ordered, knot - gap) >= minimum
        if enough:
            kept.append(float(knot))
    while kept and (
        len(ordered) - np.searchsorted(ordered, kept[-1] + gap, side="right")
        < minimum
    ):
        kept.pop()
    return np.array(kept)


def segment_columns(x: FloatArray, knots: FloatArray) -> FloatArray:
    """Return how far ``x`` runs through each segment between knots.

    A function that is linear in each segment, with slope ``b_j`` in
    segment ``j``, is ``columns @ b`` plus a constant. The first and
    last segments extend without limit, so the function continues
    linearly beyond the outermost knots. Without knots there is one
    segment, ``x`` itself.

    Parameters
    ----------
    x : numpy.ndarray of float
        Input values.
    knots : numpy.ndarray of float
        Knots in rising order.

    Returns
    -------
    numpy.ndarray of float
        One column per segment, ``len(knots) + 1`` in all.
    """
    if len(knots) == 0:
        return np.asarray(x, dtype=np.float64)[:, None]
    columns = [np.minimum(x - knots[0], 0.0)]
    columns += [
        np.clip(x - start, 0.0, stop - start)
        for start, stop in zip(knots[:-1], knots[1:], strict=True)
    ]
    columns.append(np.maximum(x - knots[-1], 0.0))
    segments: FloatArray = np.column_stack(columns)
    return segments
