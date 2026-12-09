"""Battery operation in competitive equilibrium with the market.

Every battery takes prices as given, but the prices are the ones the
batteries' combined operation produces. Following Hirth (2026), this
equilibrium is computed as a single linear program over the planning
horizon: dispatch the offers, bids and batteries that serve demand at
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

With reserves (scenario S3), each battery can also reserve capacity to
raise and to lower output, paid at given prices. Reserved capacity
needs headroom in power (discharging plus raise capacity, and charging
plus lower capacity, within the battery's power) and in energy (the
state of charge must sustain the reserve for ``backing_hours``). The
fleet's reserves are capped each hour. Regulation delivers energy:
a share of the raise (lower) capacity is discharged (charged), changes
the state of charge and enters the energy balance, so it is paid the
energy price. Energy and reserves are optimised together, as in NEM
dispatch.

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
from batsim.types import BoolArray, FloatArray, IntArray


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


@dataclasses.dataclass(frozen=True)
class ReserveMarket:
    """Reserve prices, limits and deployment the batteries face.

    Arrays have one entry per hour.

    Attributes
    ----------
    raise_price_aud_per_mw_h, lower_price_aud_per_mw_h : numpy.ndarray
        Price of capacity reserved to raise or to lower, AUD/MW/h.
    raise_limit_mw, lower_limit_mw : numpy.ndarray of float
        Most capacity the fleet can reserve in each direction, MW.
    raise_delivery_share, lower_delivery_share : numpy.ndarray of float
        Energy delivered (raise) or absorbed (lower) per MW reserved,
        MWh per MW over one hour.
    backing_hours : float
        Hours the state of charge must sustain the reserve, h.
    """

    raise_price_aud_per_mw_h: FloatArray
    lower_price_aud_per_mw_h: FloatArray
    raise_limit_mw: FloatArray
    lower_limit_mw: FloatArray
    raise_delivery_share: FloatArray
    lower_delivery_share: FloatArray
    backing_hours: float


def equilibrium_schedules(
    batteries: Sequence[Battery],
    demand_mw: FloatArray,
    must_run_mw: float,
    offers: Sequence[PriceSteps],
    bids: Sequence[PriceSteps],
    price_floor_aud_per_mwh: float,
    price_cap_aud_per_mwh: FloatArray,
    settings: BatteryOptimiserConfig,
    reserves: ReserveMarket | None = None,
    initial_soc_mwh: Sequence[float] | None = None,
    available: BoolArray | None = None,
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
    reserves : ReserveMarket, optional
        Reserve market the batteries can also sell to; without it,
        batteries trade energy only.
    initial_soc_mwh : sequence of float, optional
        Each battery's state of charge at the start, MWh; by default
        its initial share of its energy capacity. Either way each
        battery must end at least as full as that initial share.
    available : numpy.ndarray of bool, optional
        Hours in which the batteries may operate; by default all. In
        other hours they neither charge, discharge nor reserve.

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
    with_reserves = reserves is not None
    battery_size = _BatteryColumns(0, n_hours, n_segments, with_reserves).size
    n_market = market.size + 2 * n_hours  # plus surplus and unserved
    n_columns = n_market + len(batteries) * battery_size

    cost = np.zeros(n_columns)
    lower = np.zeros(n_columns)
    upper = np.zeros(n_columns)
    rows = _Rows()
    hours = np.arange(n_hours)

    # Energy balance, one row per hour: offers supply energy at their
    # price; bids take it at their value.
    cost[: market.size] = market.prices
    upper[: market.size] = market.quantities
    rows.add(market.hours, np.arange(market.size), market.signs)
    surplus = market.size + hours
    unserved = market.size + n_hours + hours
    cost[surplus] = price_floor_aud_per_mwh
    upper[surplus] = np.maximum(-net_demand, 0.0)
    cost[unserved] = np.asarray(price_cap_aud_per_mwh, dtype=np.float64)
    upper[unserved] = np.maximum(net_demand, 0.0)
    rows.add(hours, surplus, np.ones(n_hours))
    rows.add(hours, unserved, np.ones(n_hours))
    balance = np.maximum(net_demand, 0.0)
    rows.bound(balance, balance)

    tie_break = settings.tie_break_aud_per_mwh * hours
    on = (
        np.ones(n_hours)
        if available is None
        else np.asarray(available, dtype=np.float64)
    )
    layouts = [
        _BatteryColumns(
            n_market + number * battery_size,
            n_hours,
            n_segments,
            with_reserves,
        )
        for number in range(len(batteries))
    ]
    for number, (battery, layout) in enumerate(
        zip(batteries, layouts, strict=True)
    ):
        efficiency = battery.one_way_efficiency
        energy = battery.energy_mwh
        segment_mw = battery.power_mw / n_segments
        discharge_hours = np.repeat(hours, n_segments)
        # Charging takes energy from the market.
        cost[layout.charge] = tie_break
        upper[layout.charge] = battery.power_mw * on
        rows.add(hours, layout.charge, -np.ones(n_hours))
        # Discharging, split into degradation segments, supplies it.
        segment_cost = segment_marginal_costs(battery, n_segments)
        cost[layout.discharge] = (
            segment_cost[None, :] + tie_break[:, None]
        ).ravel()
        upper[layout.discharge] = np.repeat(segment_mw * on, n_segments)
        rows.add(
            discharge_hours, layout.discharge, np.ones(n_hours * n_segments)
        )
        if reserves is not None:
            # Regulation delivers (raise) or absorbs (lower) energy.
            rows.add(hours, layout.raise_, reserves.raise_delivery_share)
            rows.add(hours, layout.lower, -reserves.lower_delivery_share)
        soc_min = battery.soc_min_share * energy
        soc_max = battery.soc_max_share * energy
        lower[layout.soc] = soc_min
        upper[layout.soc] = soc_max
        end = battery.initial_soc_share * energy
        start = end if initial_soc_mwh is None else initial_soc_mwh[number]
        lower[layout.soc.start] = upper[layout.soc.start] = start
        lower[layout.soc.stop - 1] = max(end, lower[layout.soc.stop - 1])

        # soc[h + 1] - soc[h] - efficiency * charge + discharge / efficiency
        # (+ regulation delivered / efficiency - absorbed * efficiency) = 0
        soc_rows = rows.next_rows(n_hours)
        rows.add(soc_rows, layout.soc_after, np.ones(n_hours))
        rows.add(soc_rows, layout.soc_before, -np.ones(n_hours))
        rows.add(soc_rows, layout.charge, np.full(n_hours, -efficiency))
        rows.add(
            np.repeat(soc_rows, n_segments),
            layout.discharge,
            np.full(n_hours * n_segments, 1.0 / efficiency),
        )
        if reserves is None:
            rows.bound(np.zeros(n_hours), np.zeros(n_hours))
            continue
        rows.add(
            soc_rows, layout.raise_, reserves.raise_delivery_share / efficiency
        )
        rows.add(
            soc_rows, layout.lower, -reserves.lower_delivery_share * efficiency
        )
        rows.bound(np.zeros(n_hours), np.zeros(n_hours))

        cost[layout.raise_] = -reserves.raise_price_aud_per_mw_h + tie_break
        cost[layout.lower] = -reserves.lower_price_aud_per_mw_h + tie_break
        upper[layout.raise_] = battery.power_mw * on
        upper[layout.lower] = battery.power_mw * on
        unbounded = np.full(n_hours, -np.inf)
        power = np.full(n_hours, battery.power_mw)
        # Power headroom: discharging plus raise, charging plus lower.
        headroom = rows.next_rows(n_hours)
        rows.add(
            np.repeat(headroom, n_segments),
            layout.discharge,
            np.ones(n_hours * n_segments),
        )
        rows.add(headroom, layout.raise_, np.ones(n_hours))
        rows.bound(unbounded, power)
        headroom = rows.next_rows(n_hours)
        rows.add(headroom, layout.charge, np.ones(n_hours))
        rows.add(headroom, layout.lower, np.ones(n_hours))
        rows.bound(unbounded, power)
        # Energy headroom at the end of each hour.
        backing = reserves.backing_hours
        stored = rows.next_rows(n_hours)
        rows.add(stored, layout.soc_after, np.ones(n_hours))
        rows.add(stored, layout.raise_, np.full(n_hours, -backing))
        rows.bound(np.full(n_hours, soc_min), np.full(n_hours, np.inf))
        room = rows.next_rows(n_hours)
        rows.add(room, layout.soc_after, np.ones(n_hours))
        rows.add(room, layout.lower, np.full(n_hours, backing))
        rows.bound(unbounded, np.full(n_hours, soc_max))

    if reserves is not None and layouts:
        # The fleet's reserves are capped each hour.
        for limit, part in (
            (reserves.raise_limit_mw, "raise_"),
            (reserves.lower_limit_mw, "lower"),
        ):
            cap_rows = rows.next_rows(n_hours)
            for layout in layouts:
                rows.add(cap_rows, getattr(layout, part), np.ones(n_hours))
            rows.bound(np.full(n_hours, -np.inf), np.asarray(limit))

    values, row_duals = _solve(cost, lower, upper, *rows.build(n_columns))
    prices = row_duals[:n_hours]
    schedules = tuple(
        _schedule(
            battery,
            layout,
            values,
            prices,
            segment_marginal_costs(battery, n_segments),
            reserves,
        )
        for battery, layout in zip(batteries, layouts, strict=True)
    )
    return EquilibriumPlan(schedules=schedules, prices_aud_per_mwh=prices)


class _Rows:
    """Constraint rows collected as sparse entries with row bounds."""

    def __init__(self) -> None:
        self.rows: list[IntArray] = []
        self.columns: list[IntArray] = []
        self.values: list[FloatArray] = []
        self.lower: list[FloatArray] = []
        self.upper: list[FloatArray] = []

    @property
    def n_rows(self) -> int:
        return sum(len(bound) for bound in self.lower)

    def next_rows(self, count: int) -> IntArray:
        """Return the indices of the next ``count`` rows to be bounded."""
        return np.arange(self.n_rows, self.n_rows + count)

    def add(
        self, rows: IntArray, columns: IntArray, values: FloatArray
    ) -> None:
        self.rows.append(np.asarray(rows))
        self.columns.append(np.asarray(columns))
        self.values.append(np.asarray(values, dtype=np.float64))

    def bound(self, lower: FloatArray, upper: FloatArray) -> None:
        """Set the bounds of the next rows, in order."""
        self.lower.append(np.asarray(lower, dtype=np.float64))
        self.upper.append(np.asarray(upper, dtype=np.float64))

    def build(
        self, n_columns: int
    ) -> tuple[sparse.csc_array, FloatArray, FloatArray]:
        matrix = sparse.coo_array(
            (
                np.concatenate(self.values),
                (np.concatenate(self.rows), np.concatenate(self.columns)),
            ),
            shape=(self.n_rows, n_columns),
        ).tocsc()
        return matrix, np.concatenate(self.lower), np.concatenate(self.upper)


def _solve(
    cost: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    matrix: sparse.csc_array,
    row_lower: FloatArray,
    row_upper: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Minimise ``cost @ x`` subject to row and column bounds.

    Returns the solution and the dual value of each row, which for an
    energy balance row is the price of energy in that hour.
    """
    model = highspy.HighsLp()
    model.num_col_ = len(cost)
    model.num_row_ = len(row_lower)
    model.sense_ = highspy.ObjSense.kMinimize
    model.col_cost_ = cost
    model.col_lower_ = lower
    model.col_upper_ = upper
    model.row_lower_ = np.where(
        np.isinf(row_lower), -highspy.kHighsInf, row_lower
    )
    model.row_upper_ = np.where(
        np.isinf(row_upper), highspy.kHighsInf, row_upper
    )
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
    with_reserves: bool

    @property
    def size(self) -> int:
        reserve_columns = 2 * self.n_hours if self.with_reserves else 0
        return int(self.soc.stop) - self.start + reserve_columns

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

    @property
    def raise_(self) -> IntArray:
        return np.arange(self.soc.stop, self.soc.stop + self.n_hours)

    @property
    def lower(self) -> IntArray:
        first = self.soc.stop + self.n_hours
        return np.arange(first, first + self.n_hours)


def _schedule(
    battery: Battery,
    layout: _BatteryColumns,
    values: FloatArray,
    prices: FloatArray,
    segment_cost: FloatArray,
    reserves: ReserveMarket | None,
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
    profit = prices * (discharge - charge) - segments @ segment_cost
    raise_mw = np.zeros(layout.n_hours)
    lower_mw = np.zeros(layout.n_hours)
    if reserves is not None:
        raise_mw = np.clip(values[layout.raise_], 0.0, power)
        lower_mw = np.clip(values[layout.lower], 0.0, power)
        delivered = (
            reserves.raise_delivery_share * raise_mw
            - reserves.lower_delivery_share * lower_mw
        )
        profit = (
            profit
            + prices * delivered
            + reserves.raise_price_aud_per_mw_h * raise_mw
            + reserves.lower_price_aud_per_mw_h * lower_mw
        )
    return BatterySchedule(
        charge_mw=charge,
        discharge_mw=discharge,
        soc_mwh=values[layout.soc],
        hourly_profit_aud=profit,
        raise_mw=raise_mw,
        lower_mw=lower_mw,
    )
