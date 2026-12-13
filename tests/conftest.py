"""Fixtures shared by all tests."""

import json
from pathlib import Path

import numpy as np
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


SYNTHETIC_RUN = "2026-12-12_test"
"""Prefix of the synthetic result files."""
SYNTHETIC_BATTERIES = {
    "batteries_up_to_1.5h": 494.0,
    "batteries_1.5_to_3h": 646.0,
    "batteries_over_3h": 120.0,
}
SYNTHETIC_FLEET_FACTORS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75)


def _measures(rng: np.random.Generator, exact: bool) -> dict[str, float]:
    """Return random performance measures; zero error if exact."""
    bias = 0.0 if exact else float(rng.normal(0, 60))
    return {
        "n_replications": 10,
        "mean_true_effect": 30.0,
        "mean_estimate": 30.0 + bias,
        "bias": bias,
        "bias_mcse": 0.0 if exact else float(rng.uniform(0.1, 2)),
        "relative_bias": bias / 30.0,
        "error_sd": 0.0 if exact else float(rng.uniform(1, 80)),
        "rmse": abs(bias),
        "coverage": 1.0 if exact else float(rng.uniform(0, 1)),
        "mean_ci_width": 0.0 if exact else float(rng.uniform(1, 50)),
    }


def write_synthetic_results(folder: Path) -> None:
    """Write synthetic result files for one run, as the scripts do."""
    from batsim.evaluation.labels import (
        ESTIMATORS,
        EXTENSION_SCENARIOS,
        OUTCOMES,
        SCENARIOS,
    )

    rng = np.random.default_rng(0)
    estimators = ("bid_based", "supply_stack")
    for scenario in SCENARIOS:
        pd.DataFrame(
            {
                "outcome": outcome,
                "horizon": horizon,
                "estimator": estimator,
                **_measures(rng, estimator == "bid_based"),
                "mean_true_effect": 30.0 + (horizon == "long_run"),
            }
            for outcome in OUTCOMES
            for horizon in ("short_run", "long_run")
            for estimator in ESTIMATORS
        ).to_csv(
            folder / f"{SYNTHETIC_RUN}_{scenario}_summary.csv", index=False
        )
    for scenario in EXTENSION_SCENARIOS:
        prefix = folder / f"{SYNTHETIC_RUN}_{scenario}"
        replications = pd.DataFrame(
            {
                "replication": replication,
                "battery": battery,
                "outcome": outcome,
                "target": target,
                "estimator": estimator,
                "true_effect": mw / (100 if target == "direct" else 160),
                "estimate": mw / 100 + rng.normal(),
            }
            for replication in range(10)
            for battery, mw in SYNTHETIC_BATTERIES.items()
            for outcome in OUTCOMES
            for target in ("direct", "total")
            for estimator in estimators
        )
        replications.to_csv(
            f"{prefix}_group_effects_replications.csv", index=False
        )
        pd.DataFrame(
            {
                "battery": battery,
                "outcome": outcome,
                "target": target,
                "estimator": estimator,
                **_measures(rng, False),
                "mean_true_effect": mw / (100 if target == "direct" else 160),
            }
            for battery, mw in SYNTHETIC_BATTERIES.items()
            for outcome in OUTCOMES
            for target in ("direct", "total")
            for estimator in estimators
        ).to_csv(f"{prefix}_group_effects_summary.csv", index=False)
        pd.DataFrame(
            {
                "fleet_factor": factor,
                "outcome": outcome,
                "quantity": quantity,
                "target": target,
                "estimator": estimator,
                **_measures(rng, False),
                "mean_true_effect": 5.0 / factor + len(target),
            }
            for factor in SYNTHETIC_FLEET_FACTORS
            for outcome in OUTCOMES
            for quantity, target in (
                ("average", "average"),
                ("average", "marginal"),
                ("direct_marginal", "direct_marginal"),
                ("direct_marginal", "marginal"),
            )
            for estimator in estimators
        ).to_csv(f"{prefix}_fleet_scaling_summary.csv", index=False)
        metadata = {
            "calibrated_market": {
                "batteries": [
                    {"name": name, "power_mw": mw}
                    for name, mw in SYNTHETIC_BATTERIES.items()
                ]
            }
        }
        Path(f"{prefix}_group_and_marginal_metadata.json").write_text(
            json.dumps(metadata), encoding="utf-8"
        )
    deep = folder / f"{SYNTHETIC_RUN}_S6_replications.csv"
    pd.DataFrame(
        {
            "replication": replication,
            "outcome": outcome,
            "horizon": horizon,
            "estimator": estimator,
            "true_effect": 30.0 + (horizon == "long_run"),
            "estimate": 30.0
            + rng.normal(0, 100.0 if estimator == "switchback" else 3.0),
        }
        for replication in range(10)
        for outcome in OUTCOMES
        for horizon in ("short_run", "long_run")
        for estimator in ESTIMATORS
    ).to_csv(deep, index=False)


@pytest.fixture
def synthetic_results(tmp_path: Path) -> Path:
    """Folder with synthetic result files of run ``SYNTHETIC_RUN``."""
    write_synthetic_results(tmp_path)
    return tmp_path
