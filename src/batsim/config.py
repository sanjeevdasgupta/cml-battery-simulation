"""Load the YAML configuration into frozen dataclasses.

All parameters of the simulation are set in ``config/*.yaml``. This
module turns such a file into immutable, typed objects, so no number
is hard-coded elsewhere. Unknown keys, missing keys, wrong types and
impossible values raise a ``ConfigError``.
"""

from __future__ import annotations

import dataclasses
import datetime
import typing
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import yaml

from batsim.calibration.supply_curve import CURVE_FORMS

COMPETITIVE_EQUILIBRIUM = "competitive_equilibrium"
PRICE_TAKING = "price_taking"
PLANNING_MODES = (COMPETITIVE_EQUILIBRIUM, PRICE_TAKING)


@dataclasses.dataclass(frozen=True)
class SimulationConfig:
    """Length and resampling of one simulated period.

    Attributes
    ----------
    n_days : int
        Number of consecutive simulated days. Each period starts on a
        random date within the data period.
    window_days : int
        Each simulated day is drawn from historical days at most this
        many days earlier or later in the year.
    """

    n_days: int
    window_days: int


@dataclasses.dataclass(frozen=True)
class PriceCapPeriod:
    """Market price cap that applies from a given date onwards.

    Attributes
    ----------
    valid_from : str
        First day on which the cap applies, ISO format (YYYY-MM-DD).
    price_cap_aud_per_mwh : float
        Market price cap, AUD/MWh.
    """

    valid_from: str
    price_cap_aud_per_mwh: float

    @property
    def valid_from_date(self) -> datetime.date:
        """First day on which the cap applies, as a date."""
        return datetime.date.fromisoformat(self.valid_from)


@dataclasses.dataclass(frozen=True)
class MarketConfig:
    """Price limits of the energy market.

    Attributes
    ----------
    price_floor_aud_per_mwh : float
        Market price floor, AUD/MWh.
    price_caps : tuple of PriceCapPeriod
        Market price caps in chronological order. Each applies until
        the next one starts.
    """

    price_floor_aud_per_mwh: float
    price_caps: tuple[PriceCapPeriod, ...]

    def price_cap_at(self, timestamp: datetime.datetime) -> float:
        """Return the market price cap that applies at ``timestamp``.

        Parameters
        ----------
        timestamp : datetime.datetime
            Point in time, NEM time.

        Returns
        -------
        float
            Market price cap, AUD/MWh.

        Raises
        ------
        ValueError
            If ``timestamp`` is earlier than the first cap period.
        """
        return float(self.price_cap_series(np.array([timestamp]))[0])

    def price_cap_series(
        self, timestamps: npt.NDArray[np.datetime64]
    ) -> npt.NDArray[np.float64]:
        """Return the market price cap for each timestamp.

        Parameters
        ----------
        timestamps : numpy.ndarray of datetime64
            Points in time, NEM time.

        Returns
        -------
        numpy.ndarray of float
            Market price cap for each timestamp, AUD/MWh.

        Raises
        ------
        ValueError
            If any timestamp is earlier than the first cap period.
        """
        starts = np.array(
            [period.valid_from for period in self.price_caps],
            dtype="datetime64[s]",
        )
        caps = np.array(
            [period.price_cap_aud_per_mwh for period in self.price_caps]
        )
        times = np.asarray(timestamps, dtype="datetime64[s]")
        index = np.searchsorted(starts, times, side="right") - 1
        if np.any(index < 0):
            raise ValueError(
                f"no price cap defined before {self.price_caps[0].valid_from}"
            )
        return caps[index]


@dataclasses.dataclass(frozen=True)
class ThermalSupplyConfig:
    """How the thermal offer stack is calibrated to market data.

    Attributes
    ----------
    curve_form : str
        Form of the price curve fitted to thermal net load:
        ``"piecewise_linear"``, ``"cubic"`` or ``"quadratic"``.
    curve_segments : int
        Number of piecewise-linear segments. The offer stack has a
        block for each segment above the must-run output, for every
        form.
    must_run_quantile : float
        Quantile of observed thermal output in the data period
        that is taken as must-run output.
    capacity_mw : float
        Total thermal generation capacity, MW.
    offer_steps : int
        Number of price steps each block is offered in.
    """

    curve_form: str
    curve_segments: int
    must_run_quantile: float
    capacity_mw: float
    offer_steps: int


@dataclasses.dataclass(frozen=True)
class PriceShockConfig:
    """Residual price shocks on thermal offers (scenario S1b).

    Attributes
    ----------
    enabled : bool
        Whether thermal offer prices are shifted by each hour's shock.
    scale : float
        Factor applied to the shocks.
    """

    enabled: bool
    scale: float


@dataclasses.dataclass(frozen=True)
class OutageConfig:
    """Unplanned outages of thermal units (scenario S1).

    Attributes
    ----------
    enabled : bool
        Whether thermal units have outages.
    full_outage_share : float
        Long-run share of time a unit is fully out of service.
    full_mean_repair_hours : float
        Mean duration of a full outage, h.
    partial_outage_share : float
        Long-run share of time a unit is partly out of service.
    partial_derating : float
        Share of a unit's capacity lost in a partial outage.
    partial_mean_repair_hours : float
        Mean duration of a partial outage, h.
    """

    enabled: bool
    full_outage_share: float
    full_mean_repair_hours: float
    partial_outage_share: float
    partial_derating: float
    partial_mean_repair_hours: float


@dataclasses.dataclass(frozen=True)
class SteepSupplyConfig:
    """A steeper thermal supply curve (scenario S5).

    Attributes
    ----------
    enabled : bool
        Whether the thermal offer stack is made steeper.
    slope_factor : float
        Factor applied to the stack's price slope around its price at
        the median observed thermal output.
    """

    enabled: bool
    slope_factor: float


@dataclasses.dataclass(frozen=True)
class OfferResponseConfig:
    """Thermal offers responding to forecast residual demand (scenario S2).

    Attributes
    ----------
    enabled : bool
        Whether the thermal offer stack shifts with forecast residual
        demand net of the batteries' planned operation.
    n_groups : int
        Number of equally sized groups of forecast residual demand.
    cheap_price_aud_per_mwh : float
        Offer price at or below which observed thermal capacity counts
        as offered to generate, AUD/MWh.
    max_iterations : int
        Most rounds of planning the batteries and updating the thermal
        offers in search of a fixed point.
    """

    enabled: bool
    n_groups: int
    cheap_price_aud_per_mwh: float
    max_iterations: int


@dataclasses.dataclass(frozen=True)
class ForecastErrorConfig:
    """Batteries planning on forecasts rather than actuals.

    Attributes
    ----------
    scale : float
        Factor applied to AEMO's real forecast errors of demand and
        wind and solar availability when batteries plan: 0 for perfect
        foresight (the base), 1 for the real forecasts (scenario S4).
    """

    scale: float


@dataclasses.dataclass(frozen=True)
class ReserveConfig:
    """Batteries selling reserve capacity (scenario S3).

    Attributes
    ----------
    enabled : bool
        Whether batteries can reserve capacity to raise and lower
        output, paid at the observed FCAS prices.
    backing_hours : float
        Hours the battery must be able to sustain the reserved
        capacity from its state of charge, h.
    raise_deployment_share, lower_deployment_share : float
        Energy delivered (raise) or absorbed (lower) per MW of
        regulation enabled, MWh per MW over one hour.
    degradation_cost_aud_per_mwh : float
        Cost of cycling per MWh discharged that replaces the base
        value when reserves are on, fitted with reserves modelled.
    """

    enabled: bool
    backing_hours: float
    raise_deployment_share: float
    lower_deployment_share: float
    degradation_cost_aud_per_mwh: float


@dataclasses.dataclass(frozen=True)
class InterconnectorConfig:
    """How the link to the neighbouring region is calibrated to data.

    Attributes
    ----------
    unconstrained_share : float
        Flows below this share of the limit in their direction count
        as unconstrained when estimating the price margins.
    limit_scale : float
        Factor applied to the estimated import and export limits.
    """

    unconstrained_share: float
    limit_scale: float


@dataclasses.dataclass(frozen=True)
class DataConfig:
    """Historical data used for calibration and as resampled inputs.

    Attributes
    ----------
    region : str
        NEM region that is simulated, for example ``"SA1"``.
    neighbour_region : str
        Region connected to it by interconnectors.
    period_start : str
        First day of the data period, ISO date, inclusive.
    period_end : str
        First day after the data period, ISO date, exclusive.
    offer_sample_months : tuple of str
        Months (``YYYY-MM``) for which offer data are downloaded for
        calibration.
    raw_folder, processed_folder : str
        Folders, relative to the project root, for downloaded and for
        processed data.
    registration_file : str
        AEMO's NEM Registration and Exemption List, relative to the
        project root.
    """

    region: str
    neighbour_region: str
    period_start: str
    period_end: str
    offer_sample_months: tuple[str, ...]
    raw_folder: str
    processed_folder: str
    registration_file: str


@dataclasses.dataclass(frozen=True)
class RenewableConfig:
    """How wind and solar offer curves are calibrated to their bids.

    Attributes
    ----------
    offer_steps : int
        Number of equal tranches each technology offers its available
        output in.
    """

    offer_steps: int


@dataclasses.dataclass(frozen=True)
class BatteryFleetConfig:
    """Which batteries are simulated and their shared parameters.

    The fleet is the region's batteries that dispatched in
    ``fleet_month``, grouped by storage duration (energy over power)
    into one aggregate battery per group.

    Attributes
    ----------
    fleet_month : str
        Month (``YYYY-MM``) whose operating batteries form the fleet.
    duration_bounds_hours : tuple of float
        Storage durations, h, that separate the groups, in increasing
        order.
    fleet_scale : float
        Factor applied to the power and energy of every group.
    round_trip_efficiency : float
        Share of charged energy that can be discharged, between 0
        and 1.
    soc_min_share, soc_max_share : float
        Lower and upper limits of the state of charge, as shares of
        energy capacity.
    initial_soc_share : float
        State of charge at the start of each optimisation period, as a
        share of energy capacity. Each battery must end the period at
        least this full.
    degradation_cost_aud_per_mwh : float
        Linear degradation cost per MWh discharged, AUD/MWh.
    quadratic_degradation_factor : float
        Size of the quadratic degradation term relative to the linear
        one (dimensionless).
    """

    fleet_month: str
    duration_bounds_hours: tuple[float, ...]
    fleet_scale: float
    round_trip_efficiency: float
    soc_min_share: float
    soc_max_share: float
    initial_soc_share: float
    degradation_cost_aud_per_mwh: float
    quadratic_degradation_factor: float


@dataclasses.dataclass(frozen=True)
class BatteryOptimiserConfig:
    """Settings of the batteries' planning problem.

    Attributes
    ----------
    planning : str
        ``"competitive_equilibrium"``: batteries take prices as given,
        but prices reflect the batteries' combined operation.
        ``"price_taking"``: each battery plans against the prices the
        market would clear at without any battery.
    degradation_segments : int
        Number of straight segments approximating the quadratic
        degradation term.
    tie_break_aud_per_mwh : float
        Tiny cost per MWh charged or discharged, multiplied by the
        hour index, that selects one schedule among equally
        profitable ones, AUD/MWh.
    mip_relative_gap : float
        Relative optimality gap at which the price-taking solver may
        stop; 0 requires a proven optimum.
    horizon_hours : int
        Hours each plan looks ahead.
    commit_hours : int
        Hours of each plan carried out before planning again.
    """

    planning: str
    degradation_segments: int
    tie_break_aud_per_mwh: float
    mip_relative_gap: float
    horizon_hours: int
    commit_hours: int


@dataclasses.dataclass(frozen=True)
class NaiveRegressionConfig:
    """Settings of the naive regression estimator (E1).

    Attributes
    ----------
    bootstrap_replications : int
        Number of moving-block bootstrap resamples.
    bootstrap_block_days : int
        Length of the resampled blocks of days.
    seed : int
        Seed of the bootstrap.
    """

    bootstrap_replications: int
    bootstrap_block_days: int
    seed: int


@dataclasses.dataclass(frozen=True)
class MLCounterfactualConfig:
    """Settings of the load-based machine-learning estimators (E2a, E2b).

    Attributes
    ----------
    n_estimators : int
        Number of gradient-boosted trees.
    learning_rate : float
        Shrinkage applied to each tree.
    num_leaves : int
        Most leaves per tree.
    min_child_samples : int
        Fewest hours in a leaf.
    bootstrap_replications : int
        Number of moving-block bootstrap resamples for the standard
        error.
    bootstrap_block_days : int
        Length of the resampled blocks, days.
    seed : int
        Seed of the trees and the bootstrap.
    spline_knots : int
        Number of interior knots of the spline variant's load term.
    regime_min_days : int
        Fewest days in a supply regime of the trees (E2a).
    spline_regime_min_days : int
        Fewest days in a supply regime of the spline (E2b).
    """

    n_estimators: int
    learning_rate: float
    num_leaves: int
    min_child_samples: int
    bootstrap_replications: int
    bootstrap_block_days: int
    seed: int
    spline_knots: int
    regime_min_days: int
    spline_regime_min_days: int


@dataclasses.dataclass(frozen=True)
class SupplyStackConfig:
    """Settings of the learned supply stack estimators (E3a, E3b).

    Attributes
    ----------
    knots : int
        Number of interior knots of the curtailment and import
        relations.
    window_days : int
        Days each day's thermal curve is fitted on.
    window_knots : int
        Number of interior knots of each day's thermal curve.
    shock : str
        ``"capacity"`` or ``"price"``: how thermal supply shocks are
        kept when clearing without batteries.
    bootstrap_replications : int
        Number of moving-block bootstrap resamples.
    bootstrap_block_days : int
        Length of the resampled blocks, days.
    seed : int
        Seed of the bootstrap.
    """

    knots: int
    window_days: int
    window_knots: int
    shock: str
    bootstrap_replications: int
    bootstrap_block_days: int
    seed: int


@dataclasses.dataclass(frozen=True)
class SwitchbackConfig:
    """Design of the switchback experiment (estimator E5).

    Attributes
    ----------
    block_hours : int
        Length of each block in which the whole fleet is on or off.
    burn_in_hours : int
        Hours at the start of each block left out of the estimate, so
        that the previous block's operation has worn off.
    on_probability : float
        Probability that a block has the fleet on.
    bootstrap_replications : int
        Number of resamples of blocks for the standard error.
    seed : int
        Seed of the resampling.
    """

    block_hours: int
    burn_in_hours: int
    on_probability: float
    bootstrap_replications: int
    seed: int


@dataclasses.dataclass(frozen=True)
class EstimatorsConfig:
    """Settings shared by or specific to the estimators.

    Attributes
    ----------
    naive_regression : NaiveRegressionConfig
        Settings of the naive regression.
    ml_counterfactual : MLCounterfactualConfig
        Settings of the machine-learning counterfactuals.
    supply_stack : SupplyStackConfig
        Settings of the learned supply stack.
    switchback : SwitchbackConfig
        Design of the switchback experiment.
    confidence_level : float
        Coverage of the reported confidence intervals, between 0
        and 1.
    """

    naive_regression: NaiveRegressionConfig
    ml_counterfactual: MLCounterfactualConfig
    supply_stack: SupplyStackConfig
    switchback: SwitchbackConfig
    confidence_level: float


@dataclasses.dataclass(frozen=True)
class CyclingCalibrationConfig:
    """How the batteries' cost of cycling is fitted to observed cycling.

    Attributes
    ----------
    observed_start, observed_end : str
        Period (ISO dates, end exclusive) over which the real fleet's
        cycling is measured.
    n_periods : int
        Number of simulated periods averaged for each trial cost.
    seed : int
        Seed of the simulated periods.
    tolerance_cycles_per_day : float
        The search stops once simulated and observed cycles per day
        differ by less than this.
    max_degradation_cost_aud_per_mwh : float
        Upper end of the cost searched, AUD/MWh.
    """

    observed_start: str
    observed_end: str
    n_periods: int
    seed: int
    tolerance_cycles_per_day: float
    max_degradation_cost_aud_per_mwh: float


@dataclasses.dataclass(frozen=True)
class MonteCarloConfig:
    """Replication settings.

    Attributes
    ----------
    n_replications : int
        Number of independent replications per setting.
    base_seed : int
        Seed from which all replication seeds are derived.
    """

    n_replications: int
    base_seed: int


@dataclasses.dataclass(frozen=True)
class SimConfig:
    """Complete configuration of one simulation setting.

    Attributes
    ----------
    simulation : SimulationConfig
        Time settings.
    market : MarketConfig
        Price limits.
    data : DataConfig
        Historical data used for calibration and as inputs.
    thermal_supply : ThermalSupplyConfig
        Calibration of the thermal offer stack.
    price_shocks : PriceShockConfig
        Residual price shocks on thermal offers.
    outages : OutageConfig
        Unplanned outages of thermal units.
    offer_response : OfferResponseConfig
        Thermal offers responding to forecast residual demand.
    steep_supply : SteepSupplyConfig
        A steeper thermal supply curve.
    forecast_errors : ForecastErrorConfig
        Forecasts the batteries plan on.
    reserves : ReserveConfig
        Batteries selling reserve capacity.
    interconnector : InterconnectorConfig
        Calibration of the link to the neighbouring region.
    renewables : RenewableConfig
        Wind and solar offer behaviour.
    battery_fleet : BatteryFleetConfig
        Battery fleet and its shared parameters.
    cycling_calibration : CyclingCalibrationConfig
        Fitting the cost of cycling to observed cycling.
    battery_optimiser : BatteryOptimiserConfig
        Settings of the battery's optimisation problem.
    estimators : EstimatorsConfig
        Settings of the estimators.
    monte_carlo : MonteCarloConfig
        Replication settings.
    """

    simulation: SimulationConfig
    market: MarketConfig
    data: DataConfig
    thermal_supply: ThermalSupplyConfig
    price_shocks: PriceShockConfig
    outages: OutageConfig
    offer_response: OfferResponseConfig
    steep_supply: SteepSupplyConfig
    forecast_errors: ForecastErrorConfig
    reserves: ReserveConfig
    interconnector: InterconnectorConfig
    renewables: RenewableConfig
    battery_fleet: BatteryFleetConfig
    cycling_calibration: CyclingCalibrationConfig
    battery_optimiser: BatteryOptimiserConfig
    estimators: EstimatorsConfig
    monte_carlo: MonteCarloConfig

    def __post_init__(self) -> None:
        """Reject values that would make the simulation meaningless."""
        _require(self.simulation.n_days > 0, "n_days must be positive")
        _require(
            0 <= self.simulation.window_days < 183,
            "window_days must be between 0 and 182",
        )
        caps = self.market.price_caps
        _require(len(caps) > 0, "at least one price cap is needed")
        for period in caps:
            _require(
                _is_iso_date(period.valid_from),
                f"price cap date {period.valid_from!r} is not ISO format",
            )
            _require(
                period.price_cap_aud_per_mwh
                > self.market.price_floor_aud_per_mwh,
                f"price cap from {period.valid_from} is below the floor",
            )
        starts = [period.valid_from_date for period in caps]
        _require(
            all(a < b for a, b in zip(starts, starts[1:], strict=False)),
            "price caps must be in strictly increasing date order",
        )
        _require(
            datetime.date.fromisoformat(self.data.period_start) >= starts[0],
            "the data period starts before the first price cap period",
        )
        _require(
            self.renewables.offer_steps >= 1,
            "renewables.offer_steps must be at least 1",
        )
        self._check_data()
        self._check_thermal_supply()
        _require(
            self.price_shocks.scale >= 0,
            "price_shocks.scale must be non-negative",
        )
        _require(
            self.offer_response.n_groups >= 2,
            "offer_response.n_groups must be at least 2",
        )
        _require(
            self.offer_response.max_iterations >= 1,
            "offer_response.max_iterations must be at least 1",
        )
        stack = self.estimators.supply_stack
        _require(
            stack.knots >= 1
            and stack.window_days >= 1
            and stack.window_knots >= 1
            and stack.shock in ("capacity", "price")
            and stack.bootstrap_replications >= 2
            and 1 <= stack.bootstrap_block_days <= self.simulation.n_days,
            "invalid estimators.supply_stack settings",
        )
        switchback = self.estimators.switchback
        _require(
            0 <= switchback.burn_in_hours < switchback.block_hours
            and 0 < switchback.on_probability < 1
            and switchback.bootstrap_replications >= 2,
            "switchback needs 0 <= burn_in_hours < block_hours, an "
            "on_probability strictly between 0 and 1 and at least two "
            "bootstrap_replications",
        )
        ml = self.estimators.ml_counterfactual
        _require(
            min(ml.n_estimators, ml.num_leaves, ml.min_child_samples) >= 1
            and ml.learning_rate > 0
            and ml.bootstrap_replications >= 2
            and 1 <= ml.bootstrap_block_days <= self.simulation.n_days
            and ml.spline_knots >= 1
            # A minimum longer than half the period gives one regime.
            and min(ml.regime_min_days, ml.spline_regime_min_days) >= 1,
            "invalid estimators.ml_counterfactual settings",
        )
        _require(
            self.steep_supply.slope_factor > 0,
            "steep_supply.slope_factor must be positive",
        )
        optimiser = self.battery_optimiser
        _require(
            1 <= optimiser.commit_hours <= optimiser.horizon_hours,
            "battery_optimiser needs 1 <= commit_hours <= horizon_hours",
        )
        reserves = self.reserves
        _require(
            reserves.backing_hours >= 0
            and reserves.raise_deployment_share >= 0
            and reserves.lower_deployment_share >= 0
            and reserves.degradation_cost_aud_per_mwh >= 0,
            "reserve settings must be non-negative",
        )
        _require(
            not reserves.enabled
            or self.battery_optimiser.planning == COMPETITIVE_EQUILIBRIUM,
            "reserves require competitive_equilibrium planning",
        )
        _require(
            self.forecast_errors.scale >= 0,
            "forecast_errors.scale must be non-negative",
        )
        outages = self.outages
        _require(
            0.0 <= outages.full_outage_share < 1.0
            and 0.0 <= outages.partial_outage_share < 1.0
            and 0.0 <= outages.partial_derating <= 1.0,
            "outage shares and derating must be between 0 and 1",
        )
        _require(
            outages.full_mean_repair_hours >= 1.0
            and outages.partial_mean_repair_hours >= 1.0,
            "mean repair times must be at least one hour",
        )
        _require(
            0.0 < self.interconnector.unconstrained_share < 1.0,
            "interconnector.unconstrained_share must be in (0, 1)",
        )
        _require(
            self.interconnector.limit_scale >= 0,
            "interconnector.limit_scale must be non-negative",
        )
        self._check_battery_fleet()
        cycling = self.cycling_calibration
        _require(
            _is_iso_date(cycling.observed_start)
            and _is_iso_date(cycling.observed_end)
            and cycling.observed_start < cycling.observed_end,
            "cycling_calibration needs ISO dates, start before end",
        )
        _require(cycling.n_periods >= 1, "n_periods must be at least 1")
        _require(
            cycling.tolerance_cycles_per_day > 0
            and cycling.max_degradation_cost_aud_per_mwh > 0,
            "cycling tolerance and maximum cost must be positive",
        )
        optimiser = self.battery_optimiser
        _require(
            optimiser.planning in PLANNING_MODES,
            f"battery_optimiser.planning must be one of {PLANNING_MODES}",
        )
        _require(
            optimiser.degradation_segments >= 1,
            "degradation_segments must be at least 1",
        )
        _require(
            optimiser.tie_break_aud_per_mwh >= 0,
            "tie_break_aud_per_mwh must be non-negative",
        )
        _require(
            optimiser.mip_relative_gap >= 0,
            "mip_relative_gap must be non-negative",
        )
        naive = self.estimators.naive_regression
        _require(
            naive.bootstrap_replications >= 2
            and 1 <= naive.bootstrap_block_days <= self.simulation.n_days,
            "invalid estimators.naive_regression settings",
        )
        _require(
            0.0 < self.estimators.confidence_level < 1.0,
            "confidence_level must be between 0 and 1",
        )

    def _check_data(self) -> None:
        """Reject an inconsistent data period."""
        data = self.data
        dates = (data.period_start, data.period_end)
        _require(
            all(_is_iso_date(value) for value in dates),
            "data period dates must be ISO dates",
        )
        start, end = (datetime.date.fromisoformat(d) for d in dates)
        _require(start < end, "need period_start < period_end")
        _require(
            (end - start).days >= self.simulation.n_days,
            "the data period is shorter than a simulated period",
        )
        for month in data.offer_sample_months:
            _require(
                _is_iso_date(f"{month}-01"),
                f"offer month {month!r} must be in YYYY-MM format",
            )
            _require(
                start <= datetime.date.fromisoformat(f"{month}-01") < end,
                f"offer month {month} lies outside the data period",
            )

    def _check_battery_fleet(self) -> None:
        """Reject an impossible battery fleet."""
        fleet = self.battery_fleet
        _require(
            _is_iso_date(f"{fleet.fleet_month}-01"),
            "battery_fleet.fleet_month must be in YYYY-MM format",
        )
        month = datetime.date.fromisoformat(f"{fleet.fleet_month}-01")
        _require(
            datetime.date.fromisoformat(self.data.period_start)
            <= month
            < datetime.date.fromisoformat(self.data.period_end),
            "battery_fleet.fleet_month lies outside the data period",
        )
        bounds = fleet.duration_bounds_hours
        _require(
            all(bound > 0 for bound in bounds)
            and all(a < b for a, b in zip(bounds, bounds[1:], strict=False)),
            "duration_bounds_hours must be positive and increasing",
        )
        _require(fleet.fleet_scale > 0, "fleet_scale must be positive")
        _require(
            0.0 < fleet.round_trip_efficiency <= 1.0,
            "round_trip_efficiency must be in (0, 1]",
        )
        _require(
            0.0 <= fleet.soc_min_share < fleet.soc_max_share <= 1.0,
            "need 0 <= soc_min_share < soc_max_share <= 1",
        )
        _require(
            fleet.soc_min_share
            <= fleet.initial_soc_share
            <= fleet.soc_max_share,
            "initial_soc_share outside the state of charge limits",
        )
        _require(
            fleet.degradation_cost_aud_per_mwh >= 0,
            "degradation_cost_aud_per_mwh must be non-negative",
        )
        _require(
            fleet.quadratic_degradation_factor >= 0,
            "quadratic_degradation_factor must be non-negative",
        )

    def _check_thermal_supply(self) -> None:
        """Reject an impossible thermal supply calibration."""
        supply = self.thermal_supply
        _require(
            supply.curve_form in CURVE_FORMS,
            f"thermal_supply.curve_form must be one of {CURVE_FORMS}",
        )
        _require(supply.curve_segments >= 1, "curve_segments must be >= 1")
        _require(
            0.0 <= supply.must_run_quantile < 1.0,
            "must_run_quantile must be in [0, 1)",
        )
        _require(supply.capacity_mw > 0, "thermal capacity_mw must be > 0")
        _require(supply.offer_steps >= 1, "offer_steps must be >= 1")


class ConfigError(ValueError):
    """Raised when a configuration file is invalid."""


def load_config(path: str | Path) -> SimConfig:
    """Load and validate a configuration file.

    Parameters
    ----------
    path : str or Path
        Path to a YAML file with the structure of ``config/base.yaml``.

    Returns
    -------
    SimConfig
        Frozen, validated configuration.

    Raises
    ------
    ConfigError
        If keys are missing or unknown, types are wrong, or values are
        out of range.
    """
    with Path(path).open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    config: SimConfig = _build(SimConfig, raw, "config")
    return config


def _is_iso_date(value: str) -> bool:
    """Return whether ``value`` is a date in ISO format."""
    try:
        datetime.date.fromisoformat(value)
    except ValueError:
        return False
    return True


def _require(condition: bool, message: str) -> None:
    """Raise ``ConfigError(message)`` unless ``condition`` holds."""
    if not condition:
        raise ConfigError(message)


def _build(cls: type[Any], raw: Any, path: str) -> Any:
    """Build dataclass ``cls`` from a parsed YAML mapping.

    ``path`` names the position in the file, for error messages.
    """
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: expected a mapping")
    hints = typing.get_type_hints(cls)
    names = {field.name for field in dataclasses.fields(cls)}
    unknown = set(raw) - names
    missing = names - set(raw)
    if unknown:
        raise ConfigError(f"{path}: unknown keys {sorted(unknown)}")
    if missing:
        raise ConfigError(f"{path}: missing keys {sorted(missing)}")
    values = {
        name: _convert(hints[name], raw[name], f"{path}.{name}")
        for name in names
    }
    return cls(**values)


def _convert(hint: Any, raw: Any, path: str) -> Any:
    """Convert one YAML value to its annotated type."""
    if isinstance(hint, type) and dataclasses.is_dataclass(hint):
        return _build(hint, raw, path)
    if typing.get_origin(hint) is tuple:
        item_type = typing.get_args(hint)[0]
        if not isinstance(raw, list):
            raise ConfigError(f"{path}: expected a list")
        return tuple(
            _convert(item_type, item, f"{path}[{index}]")
            for index, item in enumerate(raw)
        )
    if hint is float:
        if isinstance(raw, bool) or not isinstance(raw, int | float):
            raise ConfigError(f"{path}: expected a number")
        return float(raw)
    if hint is int:
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise ConfigError(f"{path}: expected an integer")
        return raw
    if hint is bool:
        if not isinstance(raw, bool):
            raise ConfigError(f"{path}: expected true or false")
        return raw
    if hint is str:
        if not isinstance(raw, str):
            raise ConfigError(f"{path}: expected a string")
        return raw
    raise ConfigError(f"{path}: unsupported type {hint!r}")
