"""Profit-maximising schedule of one battery for a known price path.

The battery chooses how much to charge and discharge in each hour to
maximise arbitrage profit, given prices it takes as fixed. The problem
is a mixed-integer linear program:

- the state of charge changes by charging times the one-way efficiency
  minus discharging divided by it, and stays within its limits;
- in each hour the battery either charges or discharges, never both
  (a binary variable per hour). Without this, a model with hourly
  steps could profit from charging and discharging at once at very
  negative prices, which only wastes energy through conversion losses;
- discharging costs a linear degradation cost plus a quadratic term,
  approximated by straight segments of increasing slope;
- the battery ends the period at least as full as it started.

A negligible cost that grows with the hour index decides between
equally profitable schedules, so the optimal schedule is unique.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence

import highspy
import numpy as np
from scipy import sparse

from batsim.agents.battery import Battery
from batsim.config import BatteryOptimiserConfig
from batsim.types import BoolArray, FloatArray, IntArray


@dataclasses.dataclass(frozen=True)
class BatterySchedule:
    """Optimal operation of one battery over a period.

    Attributes
    ----------
    charge_mw : numpy.ndarray of float
        Charging power in each hour, MW.
    discharge_mw : numpy.ndarray of float
        Discharging power in each hour, MW.
    soc_mwh : numpy.ndarray of float
        State of charge at the start of each hour and at the end of
        the last hour (one entry more than the number of hours), MWh.
    hourly_profit_aud : numpy.ndarray of float
        Energy and reserve revenue minus degradation cost in each
        hour, AUD. Excludes the tie-breaking cost.
    raise_mw, lower_mw : numpy.ndarray of float
        Capacity reserved to raise and to lower output in each hour,
        MW; zero when reserves are not modelled.
    """

    charge_mw: FloatArray
    discharge_mw: FloatArray
    soc_mwh: FloatArray
    hourly_profit_aud: FloatArray
    raise_mw: FloatArray
    lower_mw: FloatArray

    @property
    def profit_aud(self) -> float:
        """Profit over the period, AUD."""
        return float(self.hourly_profit_aud.sum())

    def first_hours(self, n_hours: int) -> BatterySchedule:
        """Return the schedule of the first ``n_hours`` hours."""
        return BatterySchedule(
            charge_mw=self.charge_mw[:n_hours],
            discharge_mw=self.discharge_mw[:n_hours],
            soc_mwh=self.soc_mwh[: n_hours + 1],
            hourly_profit_aud=self.hourly_profit_aud[:n_hours],
            raise_mw=self.raise_mw[:n_hours],
            lower_mw=self.lower_mw[:n_hours],
        )

    @property
    def net_discharge_mw(self) -> FloatArray:
        """Discharging minus charging in each hour, MW."""
        net: FloatArray = self.discharge_mw - self.charge_mw
        return net


def concatenated(schedules: Sequence[BatterySchedule]) -> BatterySchedule:
    """Join consecutive schedules of one battery into one.

    Parameters
    ----------
    schedules : sequence of BatterySchedule
        Schedules of consecutive periods, each starting at the state
        of charge the previous one ended at.

    Returns
    -------
    BatterySchedule
    """
    return BatterySchedule(
        charge_mw=np.concatenate([s.charge_mw for s in schedules]),
        discharge_mw=np.concatenate([s.discharge_mw for s in schedules]),
        soc_mwh=np.concatenate(
            [s.soc_mwh[:-1] for s in schedules] + [schedules[-1].soc_mwh[-1:]]
        ),
        hourly_profit_aud=np.concatenate(
            [s.hourly_profit_aud for s in schedules]
        ),
        raise_mw=np.concatenate([s.raise_mw for s in schedules]),
        lower_mw=np.concatenate([s.lower_mw for s in schedules]),
    )


@dataclasses.dataclass(frozen=True)
class _Columns:
    """Positions of each variable group in the column vector."""

    n_hours: int
    n_segments: int

    @property
    def charge(self) -> slice:
        return slice(0, self.n_hours)

    @property
    def discharge(self) -> slice:
        start = self.n_hours
        return slice(start, start + self.n_hours * self.n_segments)

    @property
    def is_charging(self) -> slice:
        start = self.n_hours * (1 + self.n_segments)
        return slice(start, start + self.n_hours)

    @property
    def soc(self) -> slice:
        start = self.n_hours * (2 + self.n_segments)
        return slice(start, start + self.n_hours + 1)

    @property
    def total(self) -> int:
        return self.n_hours * (2 + self.n_segments) + self.n_hours + 1


def optimise_schedule(
    battery: Battery,
    prices_aud_per_mwh: FloatArray,
    settings: BatteryOptimiserConfig,
    solver_options: Mapping[str, bool | int | float | str] | None = None,
    initial_soc_mwh: float | None = None,
    available: BoolArray | None = None,
) -> BatterySchedule:
    """Find the profit-maximising schedule for known hourly prices.

    Parameters
    ----------
    battery : Battery
        Physical and cost parameters of the battery.
    prices_aud_per_mwh : numpy.ndarray of float
        Energy price in each hour, AUD/MWh.
    settings : BatteryOptimiserConfig
        Segments, tie-breaking cost and optimality gap.
    solver_options : mapping, optional
        Additional HiGHS options, for example to check that the result
        does not depend on how the solver proceeds.
    initial_soc_mwh : float, optional
        State of charge at the start, MWh; by default the battery's
        initial share of its energy capacity. Either way the battery
        must end at least as full as that initial share.
    available : numpy.ndarray of bool, optional
        Hours in which the battery may operate; by default all.

    Returns
    -------
    BatterySchedule
        Optimal charging, discharging and state of charge.

    Raises
    ------
    RuntimeError
        If the solver does not report a proven optimum.
    """
    prices = np.asarray(prices_aud_per_mwh, dtype=np.float64)
    columns = _Columns(len(prices), settings.degradation_segments)
    model = _build_model(
        battery, prices, settings, columns, initial_soc_mwh, available
    )
    solver = highspy.Highs()
    solver.setOptionValue("output_flag", False)
    solver.setOptionValue("mip_rel_gap", settings.mip_relative_gap)
    for name, value in (solver_options or {}).items():
        solver.setOptionValue(name, value)
    solver.passModel(model)
    solver.run()
    if solver.getModelStatus() != highspy.HighsModelStatus.kOptimal:
        status = solver.modelStatusToString(solver.getModelStatus())
        raise RuntimeError(f"battery optimisation failed: {status}")
    values = np.array(solver.getSolution().col_value)
    return _schedule_from_solution(battery, prices, settings, columns, values)


def segment_marginal_costs(battery: Battery, n_segments: int) -> FloatArray:
    """Marginal degradation cost of each discharge segment, AUD/MWh.

    The quadratic term 0.5 * q * d**2 has marginal cost q * d. Each
    segment is priced at the marginal cost at its midpoint, which makes
    the approximation exact at zero and at full power.
    """
    segment_mw = battery.power_mw / n_segments
    midpoints_mw = (np.arange(n_segments) + 0.5) * segment_mw
    return np.asarray(
        battery.degradation_cost_aud_per_mwh
        + battery.quadratic_degradation_aud_per_mw2h * midpoints_mw,
        dtype=np.float64,
    )


def _build_model(
    battery: Battery,
    prices: FloatArray,
    settings: BatteryOptimiserConfig,
    columns: _Columns,
    initial_soc_mwh: float | None,
    available: BoolArray | None,
) -> highspy.HighsLp:
    """Assemble the mixed-integer program in HiGHS form."""
    n_hours, n_segments = columns.n_hours, columns.n_segments
    efficiency = battery.one_way_efficiency
    power = battery.power_mw
    hours = np.arange(n_hours)
    tie_break = settings.tie_break_aud_per_mwh * hours

    # Objective (maximised): revenue minus degradation and tie-break.
    cost = np.zeros(columns.total)
    cost[columns.charge] = -prices - tie_break
    segment_costs = segment_marginal_costs(battery, n_segments)
    cost[columns.discharge] = (
        prices[:, np.newaxis]
        - segment_costs[np.newaxis, :]
        - tie_break[:, np.newaxis]
    ).ravel()

    # Bounds.
    lower = np.zeros(columns.total)
    upper = np.zeros(columns.total)
    on = (
        np.ones(n_hours)
        if available is None
        else np.asarray(available, dtype=np.float64)
    )
    upper[columns.charge] = power * on
    upper[columns.discharge] = np.repeat(power / n_segments * on, n_segments)
    upper[columns.is_charging] = 1.0
    soc_min = battery.soc_min_share * battery.energy_mwh
    soc_max = battery.soc_max_share * battery.energy_mwh
    soc_end = battery.initial_soc_share * battery.energy_mwh
    soc_start = soc_end if initial_soc_mwh is None else initial_soc_mwh
    soc_lower = np.full(n_hours + 1, soc_min)
    soc_upper = np.full(n_hours + 1, soc_max)
    soc_lower[0] = soc_upper[0] = soc_start
    soc_lower[-1] = soc_end
    lower[columns.soc] = soc_lower
    upper[columns.soc] = soc_upper

    # Constraints, one block of n_hours rows each.
    charge_cols = np.arange(columns.charge.start, columns.charge.stop)
    discharge_cols = np.arange(
        columns.discharge.start, columns.discharge.stop
    ).reshape(n_hours, n_segments)
    binary_cols = np.arange(
        columns.is_charging.start, columns.is_charging.stop
    )
    soc_cols = np.arange(columns.soc.start, columns.soc.stop)
    rows, cols, coefficients = [], [], []

    def add(row_ids: IntArray, col_ids: IntArray, value: float) -> None:
        rows.append(row_ids)
        cols.append(col_ids)
        coefficients.append(np.full(len(row_ids), value))

    # State of charge: s[t+1] - s[t] - eff * c[t] + d[t] / eff = 0.
    balance = hours
    add(balance, soc_cols[1:], 1.0)
    add(balance, soc_cols[:-1], -1.0)
    add(balance, charge_cols, -efficiency)
    for segment in range(n_segments):
        add(balance, discharge_cols[:, segment], 1.0 / efficiency)
    # Charging only when the hour is a charging hour: c[t] - P * u[t] <= 0.
    charging_only = n_hours + hours
    add(charging_only, charge_cols, 1.0)
    add(charging_only, binary_cols, -power)
    # Discharging only otherwise: sum_k d[t, k] + P * u[t] <= P.
    discharging_only = 2 * n_hours + hours
    for segment in range(n_segments):
        add(discharging_only, discharge_cols[:, segment], 1.0)
    add(discharging_only, binary_cols, power)

    matrix = sparse.csc_matrix(
        (
            np.concatenate(coefficients),
            (np.concatenate(rows), np.concatenate(cols)),
        ),
        shape=(3 * n_hours, columns.total),
    )
    row_lower = np.concatenate(
        [np.zeros(n_hours), np.full(2 * n_hours, -highspy.kHighsInf)]
    )
    row_upper = np.concatenate(
        [np.zeros(n_hours), np.zeros(n_hours), np.full(n_hours, power)]
    )

    model = highspy.HighsLp()
    model.num_col_ = columns.total
    model.num_row_ = 3 * n_hours
    model.sense_ = highspy.ObjSense.kMaximize
    model.col_cost_ = cost
    model.col_lower_ = lower
    model.col_upper_ = upper
    model.row_lower_ = row_lower
    model.row_upper_ = row_upper
    model.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    model.a_matrix_.start_ = matrix.indptr
    model.a_matrix_.index_ = matrix.indices
    model.a_matrix_.value_ = matrix.data
    integrality = [highspy.HighsVarType.kContinuous] * columns.total
    for column in range(columns.is_charging.start, columns.is_charging.stop):
        integrality[column] = highspy.HighsVarType.kInteger
    model.integrality_ = integrality
    return model


def _schedule_from_solution(
    battery: Battery,
    prices: FloatArray,
    settings: BatteryOptimiserConfig,
    columns: _Columns,
    values: FloatArray,
) -> BatterySchedule:
    """Turn the solver's column values into a schedule.

    The solver meets bounds only up to its numerical tolerance, so a
    value can come out marginally negative (for example -1e-12 MW).
    Charging and discharge segments are therefore clipped to their
    bounds.
    """
    power = battery.power_mw
    segments = np.clip(
        values[columns.discharge].reshape(columns.n_hours, columns.n_segments),
        0.0,
        power / columns.n_segments,
    )
    charge = np.clip(values[columns.charge], 0.0, power)
    discharge = segments.sum(axis=1)
    degradation = segments @ segment_marginal_costs(
        battery, settings.degradation_segments
    )
    return BatterySchedule(
        charge_mw=charge,
        discharge_mw=discharge,
        soc_mwh=values[columns.soc],
        hourly_profit_aud=prices * (discharge - charge) - degradation,
        raise_mw=np.zeros_like(charge),
        lower_mw=np.zeros_like(charge),
    )
