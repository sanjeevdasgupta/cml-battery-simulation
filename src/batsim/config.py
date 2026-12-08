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


@dataclasses.dataclass(frozen=True)
class SimulationConfig:
    """Time settings of one simulated period.

    Attributes
    ----------
    n_hours : int
        Number of hourly time steps.
    start : str
        Start of the period in ISO format, NEM time (AEST, UTC+10).
    """

    n_hours: int
    start: str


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
        Quantile of observed thermal output in the calibration year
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
    calibration_end : str
        First day after the calibration year, ISO date. Data from here
        to ``period_end`` are used for validation.
    period_end : str
        First day after the data period, ISO date, exclusive.
    offer_sample_months : tuple of str
        Months (``YYYY-MM``) for which offer data are downloaded for
        calibration.
    offer_check_month : str
        Month (``YYYY-MM``) of offer data used to check the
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
    calibration_end: str
    period_end: str
    offer_sample_months: tuple[str, ...]
    offer_check_month: str
    raw_folder: str
    processed_folder: str
    registration_file: str


@dataclasses.dataclass(frozen=True)
class DemandProfile:
    """Parameters of synthetic hourly demand.

    Demand follows a daily cosine around its mean, plus normal noise.

    Attributes
    ----------
    mean_mw : float
        Average demand, MW.
    daily_amplitude_share : float
        Daily swing as a share of the mean, between 0 and 1.
    peak_hour : int
        Hour of the day (0 to 23) at which demand peaks.
    noise_sd_mw : float
        Standard deviation of hourly noise, MW.
    """

    mean_mw: float
    daily_amplitude_share: float
    peak_hour: int
    noise_sd_mw: float


@dataclasses.dataclass(frozen=True)
class WindProfile:
    """Parameters of synthetic hourly wind availability.

    The capacity factor follows a first-order autoregressive process
    around its mean, cut off at 0 and 1.

    Attributes
    ----------
    capacity_mw : float
        Installed wind capacity, MW.
    mean_capacity_factor : float
        Long-run mean capacity factor, between 0 and 1.
    persistence : float
        Autocorrelation of the capacity factor from one hour to the
        next, between 0 and 1 (excluding 1).
    noise_sd : float
        Standard deviation of the hourly shock to the capacity factor.
    """

    capacity_mw: float
    mean_capacity_factor: float
    persistence: float
    noise_sd: float


@dataclasses.dataclass(frozen=True)
class SolarProfile:
    """Parameters of synthetic hourly solar availability.

    Output follows a half-sine between sunrise and sunset, scaled by a
    random clearness factor drawn once per day.

    Attributes
    ----------
    capacity_mw : float
        Installed utility-scale solar capacity, MW.
    sunrise_hour, sunset_hour : float
        Hours of the day at which output starts and ends.
    min_daily_clearness : float
        Lowest daily clearness factor, between 0 and 1. Each day's
        factor is drawn uniformly between this value and 1.
    """

    capacity_mw: float
    sunrise_hour: float
    sunset_hour: float
    min_daily_clearness: float


@dataclasses.dataclass(frozen=True)
class SyntheticInputsConfig:
    """Parameters of the synthetic demand, wind and solar series.

    Attributes
    ----------
    demand : DemandProfile
        Synthetic demand.
    wind : WindProfile
        Synthetic wind availability.
    solar : SolarProfile
        Synthetic solar availability.
    """

    demand: DemandProfile
    wind: WindProfile
    solar: SolarProfile


@dataclasses.dataclass(frozen=True)
class RenewableConfig:
    """Offer behaviour of wind and solar generators.

    Attributes
    ----------
    floor_share : float
        Share of available output offered at the price floor, between
        0 and 1.
    offer_price_aud_per_mwh : float
        Offer price of the remaining available output, AUD/MWh.
    """

    floor_share: float
    offer_price_aud_per_mwh: float


@dataclasses.dataclass(frozen=True)
class BatteryConfig:
    """Physical and cost parameters of one battery.

    Attributes
    ----------
    name : str
        Identifier of the battery.
    power_mw : float
        Maximum charging and discharging power, MW.
    energy_mwh : float
        Energy capacity, MWh.
    round_trip_efficiency : float
        Share of charged energy that can be discharged, between 0
        and 1.
    soc_min_share, soc_max_share : float
        Lower and upper limits of the state of charge, as shares of
        ``energy_mwh``.
    initial_soc_share : float
        State of charge at the start of each optimisation period, as a
        share of ``energy_mwh``. The battery must end the period at
        least this full.
    degradation_cost_aud_per_mwh : float
        Linear degradation cost per MWh discharged, AUD/MWh.
    quadratic_degradation_factor : float
        Size of the quadratic degradation term relative to the linear
        one (dimensionless, see ``quadratic_degradation_aud_per_mw2h``).
    """

    name: str
    power_mw: float
    energy_mwh: float
    round_trip_efficiency: float
    soc_min_share: float
    soc_max_share: float
    initial_soc_share: float
    degradation_cost_aud_per_mwh: float
    quadratic_degradation_factor: float

    @property
    def one_way_efficiency(self) -> float:
        """Efficiency of charging, and of discharging, each (0 to 1)."""
        return float(self.round_trip_efficiency**0.5)

    @property
    def quadratic_degradation_aud_per_mw2h(self) -> float:
        """Coefficient ``q`` of the degradation term ``0.5 * q * d**2``.

        ``d`` is the discharge in MW over one hour. The term makes the
        battery's optimisation problem strictly convex, so that its
        optimal schedule is unique. At full discharge power the term
        equals ``quadratic_degradation_factor / 2`` times the linear
        degradation cost. Unit: AUD per MW squared per hour.
        """
        return (
            self.quadratic_degradation_factor
            * self.degradation_cost_aud_per_mwh
            / self.power_mw
        )


@dataclasses.dataclass(frozen=True)
class BatteryOptimiserConfig:
    """Settings of the battery's optimisation problem.

    Attributes
    ----------
    degradation_segments : int
        Number of straight segments approximating the quadratic
        degradation term.
    tie_break_aud_per_mwh : float
        Tiny cost per MWh charged or discharged, multiplied by the
        hour index, that selects one schedule among equally
        profitable ones, AUD/MWh.
    mip_relative_gap : float
        Relative optimality gap at which the solver may stop; 0
        requires a proven optimum.
    """

    degradation_segments: int
    tie_break_aud_per_mwh: float
    mip_relative_gap: float


@dataclasses.dataclass(frozen=True)
class NaiveRegressionConfig:
    """Settings of the naive regression estimator.

    Attributes
    ----------
    hac_max_lags : int
        Maximum lag, in hours, of the Newey-West standard errors.
    """

    hac_max_lags: int


@dataclasses.dataclass(frozen=True)
class EstimatorsConfig:
    """Settings shared by or specific to the estimators.

    Attributes
    ----------
    naive_regression : NaiveRegressionConfig
        Settings of the naive regression.
    confidence_level : float
        Coverage of the reported confidence intervals, between 0
        and 1.
    """

    naive_regression: NaiveRegressionConfig
    confidence_level: float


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
    synthetic_inputs : SyntheticInputsConfig
        Synthetic demand, wind and solar series.
    thermal_supply : ThermalSupplyConfig
        Calibration of the thermal offer stack.
    renewables : RenewableConfig
        Wind and solar offer behaviour.
    batteries : tuple of BatteryConfig
        Battery fleet.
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
    synthetic_inputs: SyntheticInputsConfig
    thermal_supply: ThermalSupplyConfig
    renewables: RenewableConfig
    batteries: tuple[BatteryConfig, ...]
    battery_optimiser: BatteryOptimiserConfig
    estimators: EstimatorsConfig
    monte_carlo: MonteCarloConfig

    def __post_init__(self) -> None:
        """Reject values that would make the simulation meaningless."""
        _require(self.simulation.n_hours > 0, "n_hours must be positive")
        _require(
            _is_iso_datetime(self.simulation.start),
            "simulation.start must be an ISO date and time",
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
            datetime.datetime.fromisoformat(self.simulation.start).date()
            >= starts[0],
            "simulation starts before the first price cap period",
        )
        _require(
            0.0 <= self.renewables.floor_share <= 1.0,
            "renewables.floor_share must be between 0 and 1",
        )
        self._check_data()
        self._check_synthetic_inputs()
        self._check_thermal_supply()
        for battery in self.batteries:
            _require(battery.power_mw > 0, f"{battery.name}: power <= 0")
            _require(battery.energy_mwh > 0, f"{battery.name}: energy <= 0")
            _require(
                0.0 < battery.round_trip_efficiency <= 1.0,
                f"{battery.name}: efficiency must be in (0, 1]",
            )
            _require(
                0.0 <= battery.soc_min_share < battery.soc_max_share <= 1.0,
                f"{battery.name}: need 0 <= soc_min < soc_max <= 1",
            )
            _require(
                battery.soc_min_share
                <= battery.initial_soc_share
                <= battery.soc_max_share,
                f"{battery.name}: initial state of charge outside limits",
            )
            _require(
                battery.quadratic_degradation_factor >= 0,
                f"{battery.name}: quadratic factor < 0",
            )
        optimiser = self.battery_optimiser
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
        _require(
            self.estimators.naive_regression.hac_max_lags >= 0,
            "hac_max_lags must be non-negative",
        )
        _require(
            0.0 < self.estimators.confidence_level < 1.0,
            "confidence_level must be between 0 and 1",
        )

    def _check_data(self) -> None:
        """Reject an inconsistent data period."""
        data = self.data
        dates = (data.period_start, data.calibration_end, data.period_end)
        _require(
            all(_is_iso_date(value) for value in dates),
            "data period dates must be ISO dates",
        )
        start, middle, end = (datetime.date.fromisoformat(d) for d in dates)
        _require(
            start < middle < end,
            "need period_start < calibration_end < period_end",
        )
        for month in (*data.offer_sample_months, data.offer_check_month):
            _require(
                _is_iso_date(f"{month}-01"),
                f"offer month {month!r} must be in YYYY-MM format",
            )
            _require(
                start <= datetime.date.fromisoformat(f"{month}-01") < end,
                f"offer month {month} lies outside the data period",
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

    def _check_synthetic_inputs(self) -> None:
        """Reject impossible synthetic input parameters."""
        demand = self.synthetic_inputs.demand
        wind = self.synthetic_inputs.wind
        solar = self.synthetic_inputs.solar
        _require(demand.mean_mw > 0, "demand.mean_mw must be positive")
        _require(
            0.0 <= demand.daily_amplitude_share < 1.0,
            "demand.daily_amplitude_share must be in [0, 1)",
        )
        _require(0 <= demand.peak_hour <= 23, "demand.peak_hour: 0 to 23")
        _require(demand.noise_sd_mw >= 0, "demand.noise_sd_mw < 0")
        _require(wind.capacity_mw >= 0, "wind.capacity_mw < 0")
        _require(
            0.0 <= wind.mean_capacity_factor <= 1.0,
            "wind.mean_capacity_factor must be in [0, 1]",
        )
        _require(
            0.0 <= wind.persistence < 1.0,
            "wind.persistence must be in [0, 1)",
        )
        _require(wind.noise_sd >= 0, "wind.noise_sd < 0")
        _require(solar.capacity_mw >= 0, "solar.capacity_mw < 0")
        _require(
            0.0 <= solar.sunrise_hour < solar.sunset_hour <= 24.0,
            "need 0 <= sunrise_hour < sunset_hour <= 24",
        )
        _require(
            0.0 <= solar.min_daily_clearness <= 1.0,
            "solar.min_daily_clearness must be in [0, 1]",
        )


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


def _is_iso_datetime(value: str) -> bool:
    """Return whether ``value`` is a date and time in ISO format."""
    try:
        datetime.datetime.fromisoformat(value)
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
    if hint is str:
        if not isinstance(raw, str):
            raise ConfigError(f"{path}: expected a string")
        return raw
    raise ConfigError(f"{path}: unsupported type {hint!r}")
