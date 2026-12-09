"""Battery operation in competitive equilibrium with the market.

Every battery takes prices as given, but the prices are the ones the
batteries' combined operation produces. Following Hirth (2026), this
equilibrium is computed as a single linear program over the whole
period: dispatch the offers, bids and batteries that serve demand at
the lowest total cost. Its optimality conditions are those of every
battery maximising profit against the resulting prices, which are the
shadow prices of the hourly energy balance. Butters, Dorsey and
Gowrisankaran (2025) use the same equivalence between competitive
battery operation and cost minimisation.

Each hour, the energy balance requires that accepted offers, battery
discharging, surplus must-run output and unserved demand equal fixed
demand, accepted bids and battery charging. Unserved demand is valued
at the price cap. Each battery's state of charge evolves as in
:mod:`batsim.agents.optimiser`, with the same degradation cost and
tie-breaking cost. Unlike that model, a battery may charge and
discharge in the same hour, which only pays where it reduces spilled
surplus, such as at the price floor.

References
----------
Hirth, L. (2026). The overlooked price feedback. arXiv:2609.35111,
Section 3.3 and Appendix A4. https://arxiv.org/abs/2609.35111

Butters, R. A., Dorsey, J. and Gowrisankaran, G. (2025). Soaking up
the sun: Battery investment, renewable energy, and market equilibrium.
Econometrica 93(3), 891-927. https://doi.org/10.3982/ECTA20411
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import highspy
import numpy as np
from scipy import sparse

from batsim.agents.battery import Battery
from batsim.agents.optimiser import BatterySchedule, segment_marginal_costs
from batsim.config import BatteryOptimiserConfig
from batsim.market.offers import PriceSteps
from batsim.types import FloatArray, IntArray


@dataclasses.dataclass(frozen=True)
class EquilibriumPlan:
    """Battery schedules and prices in competitive equilibrium.

    Attributes
    ----------
    schedules : tuple of BatterySchedule
        One schedule per battery, in the order given.
    prices_aud_per_mwh : numpy.ndarray of float
        Shadow price of the energy balance in each hour, AUD/MWh.
    """

    schedules: tuple[BatterySchedule, ...]
    prices_aud_per_mwh: FloatArray


def equilibrium_schedules(
    batteries: Sequence[Battery],
    demand_mw: FloatArray,
    must_run_mw: float,
    offers: Sequence[PriceSteps],
    bids: Sequence[PriceSteps],
    price_floor_aud_per_mwh: float,
    price_cap_aud_per_mwh: FloatArray,
    settings: BatteryOptimiserConfig,
) -> EquilibriumPlan:
    """Find the batteries' operation in competitive equilibrium.

    Parameters
    ----------
    batteries : sequence of Battery
        The batteries.
    demand_mw : numpy.ndarray of float
        Fixed demand in each hour, MW.
    must_run_mw : float
        Output that runs regardless of price, MW.
    offers, bids : sequence of PriceSteps
        Offers and bids of all other participants, one stack per hour.
    price_floor_aud_per_mwh : float
        Market price floor, AUD/MWh.
    price_cap_aud_per_mwh : numpy.ndarray of float
        Market price cap in each hour, AUD/MWh.
    settings : BatteryOptimiserConfig
        Degradation segments and tie-breaking cost.

    Returns
    -------
    EquilibriumPlan

    Raises
    ------
    RuntimeError
        If the solver does not report an optimum.
    """
    n_hours = len(demand_mw)
    if not len(offers) == len(bids) == len(price_cap_aud_per_mwh) == n_hours:
        raise ValueError("one offer stack, bid stack and cap per hour")
    net_demand = np.asarray(demand_mw, dtype=np.float64) - must_run_mw
    market = _MarketColumns.build(offers, bids)
    n_segments = settings.degradation_segments
    battery_size = n_hours * (1 + n_segments) + n_hours + 1
    n_market = market.size + 2 * n_hours  # plus surplus and unserved
    n_columns = n_market + len(batteries) * battery_size

    cost = np.zeros(n_columns)
    lower = np.zeros(n_columns)
    upper = np.zeros(n_columns)
    balance_rows: list[IntArray] = []
    balance_columns: list[IntArray] = []
    balance_values: list[FloatArray] = []

    def add_to_balance(
        rows: IntArray, columns: IntArray, values: FloatArray
    ) -> None:
        balance_rows.append(rows)
        balance_columns.append(columns)
        balance_values.append(values)

    # Offers supply energy at their price; bids take it at their value.
    cost[: market.size] = market.prices
    upper[: market.size] = market.quantities
    add_to_balance(market.hours, np.arange(market.size), market.signs)
    hours = np.arange(n_hours)
    surplus = market.size + hours
    unserved = market.size + n_hours + hours
    cost[surplus] = price_floor_aud_per_mwh
    upper[surplus] = np.maximum(-net_demand, 0.0)
    cost[unserved] = np.asarray(price_cap_aud_per_mwh, dtype=np.float64)
    upper[unserved] = np.maximum(net_demand, 0.0)
    add_to_balance(hours, surplus, np.ones(n_hours))
    add_to_balance(hours, unserved, np.ones(n_hours))

    soc_rows: list[IntArray] = []
    soc_columns: list[IntArray] = []
    soc_values: list[FloatArray] = []
    tie_break = settings.tie_break_aud_per_mwh * hours
    for number, battery in enumerate(batteries):
        layout = _BatteryColumns(
            n_market + number * battery_size, n_hours, n_segments
        )
        efficiency = battery.one_way_efficiency
        energy = battery.energy_mwh
        segment_mw = battery.power_mw / n_segments
        # Charging takes energy from the market.
        cost[layout.charge] = tie_break
        upper[layout.charge] = battery.power_mw
        add_to_balance(hours, layout.charge, -np.ones(n_hours))
        # Discharging, split into degradation segments, supplies it.
        segment_cost = segment_marginal_costs(battery, n_segments)
        cost[layout.discharge] = (
            segment_cost[None, :] + tie_break[:, None]
        ).ravel()
        upper[layout.discharge] = segment_mw
        add_to_balance(
            np.repeat(hours, n_segments),
            layout.discharge,
            np.ones(n_hours * n_segments),
        )
        lower[layout.soc] = battery.soc_min_share * energy
        upper[layout.soc] = battery.soc_max_share * energy
        initial = battery.initial_soc_share * energy
        lower[layout.soc.start] = upper[layout.soc.start] = initial
        lower[layout.soc.stop - 1] = max(initial, lower[layout.soc.stop - 1])
        # soc[h + 1] - soc[h] - efficiency * charge + discharge / efficiency
        rows = number * n_hours + hours
        soc_rows += [rows, rows, rows, np.repeat(rows, n_segments)]
        soc_columns += [
            layout.soc_after,
            layout.soc_before,
            layout.charge,
            layout.discharge,
        ]
        soc_values += [
            np.ones(n_hours),
            -np.ones(n_hours),
            np.full(n_hours, -efficiency),
            np.full(n_hours * n_segments, 1.0 / efficiency),
        ]

    balance = sparse.coo_array(
        (
            np.concatenate(balance_values),
            (np.concatenate(balance_rows), np.concatenate(balance_columns)),
        ),
        shape=(n_hours, n_columns),
    )
    n_soc_rows = len(batteries) * n_hours
    state = sparse.coo_array(
        (
            np.concatenate(soc_values) if soc_values else np.empty(0),
            (
                np.concatenate(soc_rows) if soc_rows else np.empty(0, int),
                np.concatenate(soc_columns)
                if soc_columns
                else np.empty(0, int),
            ),
        ),
        shape=(n_soc_rows, n_columns),
    )
    matrix = sparse.vstack([balance, state]).tocsc()
    rhs = np.concatenate([np.maximum(net_demand, 0.0), np.zeros(n_soc_rows)])
    values, row_duals = _solve(cost, lower, upper, matrix, rhs)
    prices = row_duals[:n_hours]
    schedules = tuple(
        _schedule(
            battery,
            _BatteryColumns(
                n_market + number * battery_size, n_hours, n_segments
            ),
            values,
            prices,
            segment_marginal_costs(battery, n_segments),
        )
        for number, battery in enumerate(batteries)
    )
    return EquilibriumPlan(schedules=schedules, prices_aud_per_mwh=prices)


def _solve(
    cost: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    matrix: sparse.csc_array,
    rhs: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Minimise ``cost @ x`` subject to ``matrix @ x == rhs`` and bounds.

    Returns the solution and the dual value of each row, which for an
    energy balance row is the price of energy in that hour.
    """
    model = highspy.HighsLp()
    model.num_col_ = len(cost)
    model.num_row_ = len(rhs)
    model.sense_ = highspy.ObjSense.kMinimize
    model.col_cost_ = cost
    model.col_lower_ = lower
    model.col_upper_ = upper
    model.row_lower_ = rhs
    model.row_upper_ = rhs
    model.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    model.a_matrix_.start_ = matrix.indptr
    model.a_matrix_.index_ = matrix.indices
    model.a_matrix_.value_ = matrix.data
    solver = highspy.Highs()
    solver.setOptionValue("output_flag", False)
    solver.passModel(model)
    solver.run()
    if solver.getModelStatus() != highspy.HighsModelStatus.kOptimal:
        status = solver.modelStatusToString(solver.getModelStatus())
        raise RuntimeError(f"equilibrium problem failed: {status}")
    solution = solver.getSolution()
    return (
        np.asarray(solution.col_value, dtype=np.float64),
        np.asarray(solution.row_dual, dtype=np.float64),
    )


@dataclasses.dataclass(frozen=True)
class _MarketColumns:
    """All offer and bid steps of the period, one column each."""

    prices: FloatArray
    quantities: FloatArray
    hours: IntArray
    signs: FloatArray

    @property
    def size(self) -> int:
        return len(self.prices)

    @classmethod
    def build(
        cls, offers: Sequence[PriceSteps], bids: Sequence[PriceSteps]
    ) -> _MarketColumns:
        """Offers count +1 in the balance at cost; bids -1 at -value."""
        parts = []
        for hour, (offer, bid) in enumerate(zip(offers, bids, strict=True)):
            parts.append(
                (offer.prices_aud_per_mwh, offer.quantities_mw, hour, 1.0)
            )
            parts.append(
                (-bid.prices_aud_per_mwh, bid.quantities_mw, hour, -1.0)
            )
        return cls(
            prices=np.concatenate([p for p, _, _, _ in parts]),
            quantities=np.concatenate([q for _, q, _, _ in parts]),
            hours=np.concatenate(
                [np.full(len(p), h, dtype=np.intp) for p, _, h, _ in parts]
            ),
            signs=np.concatenate([np.full(len(p), s) for p, _, _, s in parts]),
        )


@dataclasses.dataclass(frozen=True)
class _BatteryColumns:
    """Positions of one battery's variables in the column vector."""

    start: int
    n_hours: int
    n_segments: int

    @property
    def charge(self) -> IntArray:
        return np.arange(self.start, self.start + self.n_hours)

    @property
    def discharge(self) -> IntArray:
        first = self.start + self.n_hours
        return np.arange(first, first + self.n_hours * self.n_segments)

    @property
    def soc(self) -> slice:
        first = self.start + self.n_hours * (1 + self.n_segments)
        return slice(first, first + self.n_hours + 1)

    @property
    def soc_before(self) -> IntArray:
        return np.arange(self.soc.start, self.soc.stop - 1)

    @property
    def soc_after(self) -> IntArray:
        return np.arange(self.soc.start + 1, self.soc.stop)


def _schedule(
    battery: Battery,
    layout: _BatteryColumns,
    values: FloatArray,
    prices: FloatArray,
    segment_cost: FloatArray,
) -> BatterySchedule:
    """Read one battery's schedule from the solution."""
    power = battery.power_mw
    segments = np.clip(
        values[layout.discharge].reshape(layout.n_hours, layout.n_segments),
        0.0,
        power / layout.n_segments,
    )
    charge = np.clip(values[layout.charge], 0.0, power)
    discharge = segments.sum(axis=1)
    degradation = float((segments @ segment_cost).sum())
    return BatterySchedule(
        charge_mw=charge,
        discharge_mw=discharge,
        soc_mwh=values[layout.soc],
        profit_aud=float(prices @ (discharge - charge)) - degradation,
    )
