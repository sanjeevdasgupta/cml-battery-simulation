"""Fixtures shared by all tests."""

from pathlib import Path

import pandas as pd
import pytest

from batsim.calibration.market import CalibratedMarket, calibrate_market
from batsim.config import SimConfig, load_config
from batsim.data.prepare import read_hourly_inputs, read_units
from batsim.inputs.days import InputDays, load_input_days

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIG_PATH = PROJECT_ROOT / "config" / "base.yaml"


@pytest.fixture(scope="session")
def base_config_path() -> Path:
    """Path of the base configuration file."""
    return BASE_CONFIG_PATH


@pytest.fixture(scope="session")
def base_config() -> SimConfig:
    """The base configuration, loaded once for all tests."""
    return load_config(BASE_CONFIG_PATH)


@pytest.fixture(scope="session")
def config(base_config: SimConfig) -> SimConfig:
    """The configuration a test runs with; modules may shorten it."""
    return base_config


@pytest.fixture(scope="session")
def hourly(base_config: SimConfig) -> pd.DataFrame:
    """The committed processed hourly data."""
    return read_hourly_inputs(base_config.data, PROJECT_ROOT)


@pytest.fixture(scope="session")
def units(base_config: SimConfig) -> pd.DataFrame:
    """The committed processed unit list."""
    return read_units(base_config.data, PROJECT_ROOT)


@pytest.fixture(scope="session")
def market(
    base_config: SimConfig, hourly: pd.DataFrame, units: pd.DataFrame
) -> CalibratedMarket:
    """Market components calibrated to the committed processed data."""
    return calibrate_market(base_config, hourly, units)


@pytest.fixture(scope="session")
def days(base_config: SimConfig, hourly: pd.DataFrame) -> InputDays:
    """Historical days for resampling, for periods of up to 90 days."""
    return load_input_days(hourly, base_config.data, n_days=90)
