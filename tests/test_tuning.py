import pandas as pd
import pytest

from batsim.config import SimConfig
from batsim.evaluation.tuning import (
    FIRST_REPLICATION,
    SPLINE_ID,
    STACK_ID,
    TREES_ID,
    VARIANTS,
    tuning_summary,
)


def test_variants_are_distinct() -> None:
    names = [variant.name for variant in VARIANTS]
    assert len(names) == len(set(names))


@pytest.mark.parametrize(
    ("estimator", "section"),
    [
        (TREES_ID, "ml_counterfactual"),
        (SPLINE_ID, "ml_counterfactual"),
        (STACK_ID, "supply_stack"),
    ],
)
def test_variants_include_the_configured_settings(
    base_config: SimConfig, estimator: str, section: str
) -> None:
    configured = getattr(base_config.estimators, section)
    assert any(
        all(getattr(configured, key) == value for key, value in v.settings)
        for v in VARIANTS
        if v.estimator == estimator
    )


def test_every_variant_builds(base_config: SimConfig) -> None:
    for variant in VARIANTS:
        assert variant.build(base_config).estimator_id == variant.estimator


def test_tuning_seeds_are_outside_the_study() -> None:
    assert FIRST_REPLICATION >= 1000


def _results() -> pd.DataFrame:
    # Variant "good" errs by 1, "bad" by 3, in two scenarios and outcomes.
    rows = []
    for scenario in ("S0", "S6"):
        for outcome in ("a", "b"):
            for replication in range(4):
                for variant, error in (("good", 1.0), ("bad", 3.0)):
                    sign = 1 if replication % 2 else -1
                    rows.append(
                        {
                            "scenario": scenario,
                            "outcome": outcome,
                            "replication": replication,
                            "estimator": "e",
                            "variant": variant,
                            "true_effect": 10.0,
                            "estimate": 10.0 + sign * error,
                        }
                    )
    return pd.DataFrame(rows)


def test_summary_ranks_the_more_accurate_variant_first() -> None:
    summary = tuning_summary(_results())
    assert list(summary["variant"]) == ["good", "bad"]
    assert list(summary["mean_rank"]) == [1.0, 2.0]
    good = summary.set_index("variant").loc["good"]
    assert good["rmse_a"] == pytest.approx(1.0)
    assert good["bias_b"] == pytest.approx(0.0)
