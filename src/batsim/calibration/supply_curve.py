r"""Empirical price curve of thermal net load.

Hourly prices are related to thermal net load, the demand left for
thermal plants once wind, solar, net imports and batteries are
accounted for. Hirth (2026) defines it as load minus wind and solar
generation minus battery dispatch; net imports are also subtracted
here because South Australia is interconnected with Victoria.
Following Hirth, the price is modelled as a monotone function of
thermal net load plus day fixed effects, which absorb fuel prices and
season:

.. math:: p_t = f(R_t) + \alpha_{d(t)} + \varepsilon_t

Three forms of :math:`f` are fitted: a cubic, :math:`a R^3`; a signed
quadratic, :math:`a\,\mathrm{sgn}(R)\,R^2`; and a continuous
piecewise-linear function with breakpoints at the deciles of
:math:`R` and non-negative slopes. The fits are compared with observed
prices on the statistics Hirth reports: mean, minimum, maximum, mean
daily spread and share of negative-price hours.

Identification follows Sánchez Canales et al. (2025): while the supply
curve is stable, variation in residual load is treated as demand
shifts that trace it out. They let the curve change between regimes
defined by fuel prices and available capacity; here the day fixed
effects play that role. Their fitted curves are also piecewise linear
and non-decreasing.

References
----------
Hirth, L. (2026). The overlooked price feedback: Why simulations
overstate distribution grid peaks from home batteries under real-time
pricing. arXiv:2609.35111, Sections 3.3 and 4.4.
https://arxiv.org/abs/2609.35111

Sánchez Canales, J., Xu, A. L., Fusar Bassini, C., Kaack, L. H. and
Hirth, L. (2025). An empirical estimate of the electricity supply
curve from market outcomes. arXiv:2511.23068.
https://arxiv.org/abs/2511.23068
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

from batsim.types import FloatArray

MW_PER_GW = 1000.0
CUBIC = "cubic"
QUADRATIC = "quadratic"
PIECEWISE_LINEAR = "piecewise_linear"
CURVE_FORMS = (PIECEWISE_LINEAR, CUBIC, QUADRATIC)


@dataclass(frozen=True)
class PriceCurveFit:
    """A fitted price curve and its day effects.

    Attributes
    ----------
    form : str
        ``"cubic"``, ``"quadratic"`` or ``"piecewise_linear"``.
    coefficients : FloatArray
        For the cubic and quadratic, one coefficient (AUD/MWh per
        GW^3 or GW^2). For the piecewise-linear form, the slope of
        each segment (AUD/MWh per GW).
    breakpoints_gw : FloatArray
        Segment boundaries of the piecewise-linear form (GW), from the
        minimum to the maximum of thermal net load; empty otherwise.
    fitted : pandas.Series
        Fitted price including day effects (AUD/MWh).
    residuals : pandas.Series
        Observed minus fitted price (AUD/MWh).
    day_effects : pandas.Series
        Day fixed effects (AUD/MWh), indexed by day.
    """

    form: str
    coefficients: FloatArray
    breakpoints_gw: FloatArray
    fitted: pd.Series
    residuals: pd.Series
    day_effects: pd.Series

    @property
    def r_squared(self) -> float:
        """Share of the price variance explained, including day effects."""
        observed = self.fitted + self.residuals
        total = ((observed - observed.mean()) ** 2).sum()
        return float(1.0 - (self.residuals**2).sum() / total)

    def curve(self, load_mw: FloatArray) -> FloatArray:
        """Evaluate the curve without day effects (AUD/MWh).

        The piecewise-linear form is flat outside the fitted range.

        Parameters
        ----------
        load_mw : FloatArray
            Thermal net load (MW).
        """
        load_gw = np.asarray(load_mw, dtype=float) / MW_PER_GW
        basis = _basis(self.form, load_gw, self.breakpoints_gw)
        return np.asarray(basis @ self.coefficients, dtype=float)


def thermal_net_load(hourly: pd.DataFrame) -> pd.Series:
    """Return demand left for thermal plants (MW).

    Demand minus available wind and solar, minus net imports, minus
    battery net discharge. Available rather than dispatched wind and
    solar is used because curtailment itself responds to the price.

    Parameters
    ----------
    hourly : pandas.DataFrame
        Hourly inputs with ``demand_mw``, ``wind_available_mw``,
        ``solar_available_mw``, ``net_interchange_mw`` (positive for
        exports), ``battery_charge_mw`` and ``battery_discharge_mw``.
    """
    return (
        hourly["demand_mw"]
        - hourly["wind_available_mw"]
        - hourly["solar_available_mw"]
        + hourly["net_interchange_mw"]
        - hourly["battery_discharge_mw"]
        + hourly["battery_charge_mw"]
    ).rename("thermal_net_load_mw")


def fit_price_curve(
    price: pd.Series, load_mw: pd.Series, form: str, segments: int = 10
) -> PriceCurveFit:
    """Fit a price curve of thermal net load with day fixed effects.

    The day effects are removed by subtracting daily means, and the
    curve is fitted by least squares on the demeaned data. Slopes of
    the piecewise-linear form are constrained to be non-negative.

    Parameters
    ----------
    price : pandas.Series
        Hourly price (AUD/MWh), indexed by hour start.
    load_mw : pandas.Series
        Thermal net load (MW), same index.
    form : str
        ``"cubic"``, ``"quadratic"`` or ``"piecewise_linear"``.
    segments : int, default 10
        Number of piecewise-linear segments, with breakpoints at
        quantiles of thermal net load.

    Returns
    -------
    PriceCurveFit
    """
    if not price.index.equals(load_mw.index):
        raise ValueError("price and load must share an index")
    load_gw = load_mw.to_numpy() / MW_PER_GW
    breakpoints = (
        np.quantile(load_gw, np.linspace(0.0, 1.0, segments + 1))
        if form == PIECEWISE_LINEAR
        else np.empty(0, dtype=float)
    )
    basis = pd.DataFrame(_basis(form, load_gw, breakpoints), index=price.index)
    day = pd.Series(
        pd.DatetimeIndex(price.index).floor("D"), index=price.index
    )
    demeaned_basis = basis - basis.groupby(day).transform("mean")
    demeaned_price = price - price.groupby(day).transform("mean")
    lower = 0.0 if form == PIECEWISE_LINEAR else -np.inf
    solution = lsq_linear(
        demeaned_basis.to_numpy(),
        demeaned_price.to_numpy(),
        bounds=(lower, np.inf),
    )
    coefficients = np.asarray(solution.x, dtype=float)
    curve = pd.Series(basis.to_numpy() @ coefficients, index=price.index)
    day_effects = (price - curve).groupby(day).mean()
    fitted = curve + day.map(day_effects)
    return PriceCurveFit(
        form=form,
        coefficients=coefficients,
        breakpoints_gw=breakpoints,
        fitted=fitted.rename("fitted_price"),
        residuals=(price - fitted).rename("residual"),
        day_effects=day_effects.rename("day_effect"),
    )


def price_statistics(price: pd.Series) -> pd.Series:
    """Summarise an hourly price series as in Hirth (2026).

    Parameters
    ----------
    price : pandas.Series
        Hourly price (AUD/MWh), indexed by hour start.

    Returns
    -------
    pandas.Series
        Mean, minimum and maximum price, mean daily spread (daily
        maximum minus minimum), all in AUD/MWh, and the share of
        hours with a negative price.
    """
    daily = price.groupby(pd.DatetimeIndex(price.index).floor("D"))
    return pd.Series(
        {
            "mean": price.mean(),
            "min": price.min(),
            "max": price.max(),
            "mean_daily_spread": (daily.max() - daily.min()).mean(),
            "negative_share": (price < 0).mean(),
        }
    )


def _basis(
    form: str, load_gw: np.ndarray, breakpoints: np.ndarray
) -> np.ndarray:
    """Return the regressors of the price curve, one column each."""
    if form == CUBIC:
        return np.asarray(load_gw**3, dtype=float)[:, None]
    if form == QUADRATIC:
        signed = np.sign(load_gw) * load_gw**2
        return np.asarray(signed, dtype=float)[:, None]
    if form == PIECEWISE_LINEAR:
        # Column j is the part of the load that falls in segment j.
        lower, upper = breakpoints[:-1], breakpoints[1:]
        parts = np.clip(load_gw[:, None] - lower, 0.0, upper - lower)
        return np.asarray(parts, dtype=float)
    raise ValueError(f"unknown price curve form: {form}")
