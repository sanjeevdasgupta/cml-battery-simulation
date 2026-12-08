import numpy as np
import pytest

from batsim.seeds import SeedBundle, replication_seed


def test_same_seed_same_draws() -> None:
    a = SeedBundle.from_seed(42)
    b = SeedBundle.from_seed(42)
    for name in ("weather", "outages", "forecast_errors", "switchback"):
        draws_a = getattr(a, name).random(100)
        draws_b = getattr(b, name).random(100)
        np.testing.assert_array_equal(draws_a, draws_b)


def test_streams_differ_from_each_other() -> None:
    bundle = SeedBundle.from_seed(42)
    weather = bundle.weather.random(100)
    outages = bundle.outages.random(100)
    assert not np.array_equal(weather, outages)


def test_streams_are_independent_of_use_order() -> None:
    # Drawing from one stream must not change another (common random
    # numbers across factual and counterfactual runs).
    a = SeedBundle.from_seed(7)
    a.weather.random(1000)
    b = SeedBundle.from_seed(7)
    np.testing.assert_array_equal(a.outages.random(10), b.outages.random(10))


def test_replication_seeds_unique_and_reproducible() -> None:
    seeds = [replication_seed(1, r) for r in range(1000)]
    assert len(set(seeds)) == 1000
    assert replication_seed(1, 5) == replication_seed(1, 5)
    with pytest.raises(ValueError):
        replication_seed(1, -1)
