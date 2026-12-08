"""Load the YAML configuration into frozen dataclasses.

All parameters of the simulation are set in ``config/*.yaml``. This
module turns such a file into immutable, typed objects, so no number
is hard-coded elsewhere. Unknown keys, missing keys, wrong types and
impossible values raise a ``ConfigError``.
"""

from __future__ import annotations

import dataclasses
import typing
from pathlib import Path
from typing import Any

import yaml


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
class MarketConfig:
    """Price limits of the energy market.

    Attributes
    ----------
    price_cap_aud_per_mwh : float
        Market price cap, AUD/MWh.
    price_floor_aud_per_mwh : float
        Market price floor, AUD/MWh.
    """

    price_cap_aud_per_mwh: float
    price_floor_aud_per_mwh: float


@dataclasses.dataclass(frozen=True)
class ThermalBlock:
    """One aggregated block of thermal generation capacity.

    The marginal cost rises linearly with output, from
    ``base_cost_aud_per_mwh`` at zero output to
    ``base_cost_aud_per_mwh + slope_aud_per_mwh`` at full capacity.

    Attributes
    ----------
    name : str
        Identifier of the block.
    capacity_mw : float
        Maximum output, MW.
    base_cost_aud_per_mwh : float
        Marginal cost at zero output, AUD/MWh.
    slope_aud_per_mwh : float
        Increase in marginal cost from zero to full output, AUD/MWh.
    """

    name: str
    capacity_mw: float
    base_cost_aud_per_mwh: float
    slope_aud_per_mwh: float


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
    thermal_blocks : tuple of ThermalBlock
        Thermal generation fleet.
    renewables : RenewableConfig
        Wind and solar offer behaviour.
    batteries : tuple of BatteryConfig
        Battery fleet.
    monte_carlo : MonteCarloConfig
        Replication settings.
    """

    simulation: SimulationConfig
    market: MarketConfig
    thermal_blocks: tuple[ThermalBlock, ...]
    renewables: RenewableConfig
    batteries: tuple[BatteryConfig, ...]
    monte_carlo: MonteCarloConfig

    def __post_init__(self) -> None:
        """Reject values that would make the simulation meaningless."""
        _require(
            self.market.price_floor_aud_per_mwh
            < self.market.price_cap_aud_per_mwh,
            "price floor must be below price cap",
        )
        _require(self.simulation.n_hours > 0, "n_hours must be positive")
        _require(
            0.0 <= self.renewables.floor_share <= 1.0,
            "renewables.floor_share must be between 0 and 1",
        )
        for block in self.thermal_blocks:
            _require(block.capacity_mw > 0, f"{block.name}: capacity <= 0")
            _require(block.slope_aud_per_mwh >= 0, f"{block.name}: slope < 0")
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
                battery.quadratic_degradation_factor >= 0,
                f"{battery.name}: quadratic factor < 0",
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
