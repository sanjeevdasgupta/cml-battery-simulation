"""The study's scenarios as switches on the base configuration.

The base configuration (S0) has every scenario switched off. Each
other scenario switches on one feature, and S6 switches on all
features that make the market more realistic together:

- S1: unplanned thermal outages the analyst cannot see.
- S1b: residual shocks to thermal offer prices.
- S2: thermal offers responding to forecast residual demand.
- S3: batteries also selling reserves.
- S4: batteries planning on AEMO's real forecasts.
- S5: a steeper thermal supply curve (a stress test, not in S6).
- S6: S1, S1b, S2, S3 and S4 together.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

from batsim.config import SimConfig

REAL_FORECAST_SCALE = 1.0
"""Forecast error scale of scenario S4: AEMO's real forecast errors."""


def _outages(config: SimConfig) -> SimConfig:
    return dataclasses.replace(
        config, outages=dataclasses.replace(config.outages, enabled=True)
    )


def _price_shocks(config: SimConfig) -> SimConfig:
    return dataclasses.replace(
        config,
        price_shocks=dataclasses.replace(config.price_shocks, enabled=True),
    )


def _offer_response(config: SimConfig) -> SimConfig:
    return dataclasses.replace(
        config,
        offer_response=dataclasses.replace(
            config.offer_response, enabled=True
        ),
    )


def _reserves(config: SimConfig) -> SimConfig:
    return dataclasses.replace(
        config, reserves=dataclasses.replace(config.reserves, enabled=True)
    )


def _forecasts(config: SimConfig) -> SimConfig:
    return dataclasses.replace(
        config,
        forecast_errors=dataclasses.replace(
            config.forecast_errors, scale=REAL_FORECAST_SCALE
        ),
    )


def _steep_supply(config: SimConfig) -> SimConfig:
    return dataclasses.replace(
        config,
        steep_supply=dataclasses.replace(config.steep_supply, enabled=True),
    )


SWITCHES: dict[str, tuple[Callable[[SimConfig], SimConfig], ...]] = {
    "S0": (),
    "S1": (_outages,),
    "S1b": (_price_shocks,),
    "S2": (_offer_response,),
    "S3": (_reserves,),
    "S4": (_forecasts,),
    "S5": (_steep_supply,),
    "S6": (_outages, _price_shocks, _offer_response, _reserves, _forecasts),
}
"""Features each scenario switches on."""

SCENARIOS = tuple(SWITCHES)


def scenario_config(base: SimConfig, scenario: str) -> SimConfig:
    """Return the configuration of a scenario.

    Parameters
    ----------
    base : SimConfig
        Base configuration (S0), with every feature switched off.
    scenario : str
        Scenario name, one of ``SCENARIOS``.

    Returns
    -------
    SimConfig

    Raises
    ------
    ValueError
        If the scenario is unknown, or the base configuration already
        has a feature switched on.
    """
    if scenario not in SWITCHES:
        raise ValueError(
            f"unknown scenario {scenario!r}; choose from {SCENARIOS}"
        )
    switched_on = [
        name
        for name, on in (
            ("outages", base.outages.enabled),
            ("price_shocks", base.price_shocks.enabled),
            ("offer_response", base.offer_response.enabled),
            ("reserves", base.reserves.enabled),
            ("forecast_errors", base.forecast_errors.scale > 0),
            ("steep_supply", base.steep_supply.enabled),
        )
        if on
    ]
    if switched_on:
        raise ValueError(
            "the base configuration must have every scenario feature "
            f"off; on: {', '.join(switched_on)}"
        )
    config = base
    for switch in SWITCHES[scenario]:
        config = switch(config)
    return config
