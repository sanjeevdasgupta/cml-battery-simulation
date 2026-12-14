import pytest

from batsim.config import SimConfig
from batsim.simulation.scenarios import SCENARIOS, scenario_config


def test_base_scenario_is_the_base_configuration(
    base_config: SimConfig,
) -> None:
    assert scenario_config(base_config, "S0") == base_config


def test_each_scenario_switches_on_its_feature(base_config: SimConfig) -> None:
    assert scenario_config(base_config, "S1").outages.enabled
    assert scenario_config(base_config, "S1b").price_shocks.enabled
    assert scenario_config(base_config, "S2").offer_response.enabled
    assert scenario_config(base_config, "S3").reserves.enabled
    assert scenario_config(base_config, "S4").forecast_errors.scale == 1.0
    assert scenario_config(base_config, "S5").steep_supply.enabled
    combined = scenario_config(base_config, "S6")
    assert combined.outages.enabled and combined.reserves.enabled
    assert combined.forecast_errors.scale == 1.0
    assert not combined.steep_supply.enabled
    assert SCENARIOS[0] == "S0"


def test_unknown_scenario_and_modified_base_are_rejected(
    base_config: SimConfig,
) -> None:
    with pytest.raises(ValueError, match="unknown"):
        scenario_config(base_config, "S9")
    with pytest.raises(ValueError, match="reserves"):
        scenario_config(scenario_config(base_config, "S3"), "S1")
