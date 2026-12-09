"""Fixtures shared by all tests."""

from pathlib import Path

import pandas as pd
import pytest

from batsim.calibration.market import (
    CalibratedMarket,
    build_input_days,
    calibrate_market,
)
from batsim.config import SimConfig, load_config
from batsim.data.prepare import ProcessedData, read_processed
from batsim.inputs.days import InputDays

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
def processed(base_config: SimConfig) -> ProcessedData:
    """The committed processed data."""
    return read_processed(base_config.data, PROJECT_ROOT)


@pytest.fixture(scope="session")
def hourly(processed: ProcessedData) -> pd.DataFrame:
    """The committed processed hourly data."""
    return processed.hourly


@pytest.fixture(scope="session")
def market(
    base_config: SimConfig, processed: ProcessedData
) -> CalibratedMarket:
    """Market components calibrated to the committed processed data."""
    return calibrate_market(base_config, processed)


@pytest.fixture(scope="session")
def days(base_config: SimConfig, processed: ProcessedData) -> InputDays:
    """Historical days for resampling, for periods of up to 90 days."""
    return build_input_days(base_config, processed)
