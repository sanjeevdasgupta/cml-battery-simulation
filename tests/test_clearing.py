import numpy as np
import pytest
from scipy.optimize import linprog

from batsim.market.clearing import ClearingResult, clear_market
from batsim.market.offers import PriceSteps

FLOOR = -1000.0
CAP = 17500.0


def _steps(prices: list[float], quantities: list[float]) -> PriceSteps:
    owners = np.array([f"p{i}" for i in range(len(prices))])
    return PriceSteps(np.array(prices), np.array(quantities), owners)


def _clear(
    demand: float,
    offers: PriceSteps,
    bids: PriceSteps | None = None,
    must_run: float = 0.0,
) -> ClearingResult:
    return clear_market(
        demand, must_run, offers, bids or PriceSteps.empty(), FLOOR, CAP
    )


def test_cheapest_offers_serve_demand_and_marginal_sets_price() -> None:
    offers = _steps([30.0, 10.0, 20.0], [100.0, 100.0, 100.0])
    result = _clear(150.0, offers)
    assert result.price_aud_per_mwh == 20.0
    np.testing.assert_allclose(result.offer_dispatch_mw, [0.0, 100.0, 50.0])
    assert result.unserved_demand_mw == 0.0


def test_exact_fit_uses_last_accepted_offer_price() -> None:
    offers = _steps([10.0, 20.0, 30.0], [100.0, 100.0, 100.0])
    result = _clear(200.0, offers)
    assert result.price_aud_per_mwh == 20.0


def test_shortage_sets_price_at_cap() -> None:
    offers = _steps([10.0, 20.0], [100.0, 100.0])
    result = _clear(250.0, offers)
    assert result.price_aud_per_mwh == CAP
    assert result.unserved_demand_mw == pytest.approx(50.0)


def test_oversupply_at_floor_is_shared_pro_rata() -> None:
    offers = _steps([FLOOR, FLOOR, 50.0], [300.0, 100.0, 100.0])
    result = _clear(200.0, offers)
    assert result.price_aud_per_mwh == FLOOR
    np.testing.assert_allclose(result.offer_dispatch_mw, [150.0, 50.0, 0.0])


def test_bid_served_only_up_to_its_price() -> None:
    offers = _steps([10.0, 20.0, 40.0], [100.0, 100.0, 100.0])
    bids = _steps([30.0], [150.0])
    result = _clear(100.0, offers, bids)
    # The bid takes the 20 AUD/MWh offer but not the 40 AUD/MWh one.
    np.testing.assert_allclose(result.bid_dispatch_mw, [100.0])
    assert result.price_aud_per_mwh == 30.0


def test_fixed_demand_served_before_bids_at_the_cap() -> None:
    offers = _steps([10.0], [100.0])
    bids = _steps([CAP], [50.0])
    result = _clear(80.0, offers, bids)
    np.testing.assert_allclose(result.bid_dispatch_mw, [20.0])
    assert result.unserved_demand_mw == 0.0


def test_must_run_serves_demand_first_and_never_sets_price() -> None:
    offers = _steps([FLOOR, -30.0, 40.0], [700.0, 700.0, 500.0])
    result = _clear(1200.0, offers, must_run=100.0)
    assert result.must_run_dispatch_mw == 100.0
    assert result.price_aud_per_mwh == -30.0
    np.testing.assert_allclose(result.offer_dispatch_mw, [700.0, 400.0, 0.0])


def test_must_run_not_cut_when_floor_offers_exceed_demand() -> None:
    offers = _steps([FLOOR], [700.0])
    result = _clear(600.0, offers, must_run=100.0)
    assert result.must_run_dispatch_mw == 100.0
    assert result.price_aud_per_mwh == FLOOR
    np.testing.assert_allclose(result.offer_dispatch_mw, [500.0])


def test_must_run_above_demand_is_cut_back_without_bids() -> None:
    result = _clear(80.0, _steps([10.0], [50.0]), must_run=100.0)
    assert result.must_run_dispatch_mw == 80.0
    assert result.offer_dispatch_mw[0] == 0.0
    assert result.price_aud_per_mwh == FLOOR


def test_must_run_surplus_sold_to_bids_before_offers() -> None:
    # 20 MW of must-run beyond demand and a cheap offer both want to
    # sell to a 50 MW export bid; the surplus goes first.
    result = _clear(
        80.0,
        _steps([-30.0], [100.0]),
        bids=_steps([40.0], [50.0]),
        must_run=100.0,
    )
    assert result.must_run_dispatch_mw == 100.0
    assert result.offer_dispatch_mw[0] == pytest.approx(30.0)
    assert result.bid_dispatch_mw[0] == pytest.approx(50.0)
    assert result.price_aud_per_mwh == -30.0


def test_negative_demand_spills_rooftop_surplus_first() -> None:
    # Demand of -100 MW is a rooftop surplus; with must-run of 80 MW,
    # 180 MW must be sold. The bid takes 150 MW, so 30 MW of rooftop
    # output is spilled and must-run output is untouched.
    result = _clear(
        -100.0,
        _steps([10.0], [50.0]),
        bids=_steps([5.0], [150.0]),
        must_run=80.0,
    )
    assert result.must_run_dispatch_mw == 80.0
    assert result.bid_dispatch_mw[0] == pytest.approx(150.0)
    assert result.unserved_demand_mw == 0.0
    assert result.rooftop_spill_mw == pytest.approx(30.0)
    assert result.price_aud_per_mwh == FLOOR


def test_prices_outside_limits_rejected() -> None:
    with pytest.raises(ValueError, match="within floor and cap"):
        _clear(10.0, _steps([CAP + 1.0], [10.0]))
    with pytest.raises(ValueError, match="non-negative"):
        _clear(10.0, _steps([10.0], [10.0]), must_run=-1.0)


def _clear_by_linear_program(
    demand: float, offers: PriceSteps, bids: PriceSteps
) -> tuple[float, np.ndarray, np.ndarray, float]:
    """Solve the same market as a welfare-maximising linear program.

    Variables: accepted offers, accepted bids and unserved demand
    (valued at the cap). The price is the dual of the balance
    constraint.
    """
    n_offers, n_bids = len(offers), len(bids)
    cost = np.concatenate(
        [offers.prices_aud_per_mwh, -bids.prices_aud_per_mwh, [CAP]]
    )
    balance = np.concatenate([np.ones(n_offers), -np.ones(n_bids), [1.0]])
    bounds = [(0.0, q) for q in offers.quantities_mw]
    bounds += [(0.0, q) for q in bids.quantities_mw]
    bounds += [(0.0, demand)]
    solution = linprog(
        cost,
        A_eq=balance[np.newaxis, :],
        b_eq=[demand],
        bounds=bounds,
        method="highs",
    )
    assert solution.status == 0
    price = float(solution.eqlin.marginals[0])
    x = solution.x
    return (
        price,
        x[:n_offers],
        x[n_offers : n_offers + n_bids],
        float(x[-1]),
    )


def test_merit_order_matches_linear_program_on_random_hours() -> None:
    rng = np.random.default_rng(2026)
    for _ in range(1000):
        n_offers = int(rng.integers(1, 30))
        n_bids = int(rng.integers(0, 5))
        offers = _steps(
            list(rng.uniform(FLOOR, 5000.0, n_offers)),
            list(rng.uniform(1.0, 300.0, n_offers)),
        )
        bids = _steps(
            list(rng.uniform(FLOOR, 5000.0, n_bids)),
            list(rng.uniform(1.0, 200.0, n_bids)),
        )
        demand = float(rng.uniform(0.0, 1.2 * offers.quantities_mw.sum()))
        result = _clear(demand, offers, bids)
        price, offer_lp, bid_lp, unserved_lp = _clear_by_linear_program(
            demand, offers, bids
        )
        np.testing.assert_allclose(
            result.offer_dispatch_mw, offer_lp, atol=1e-6
        )
        np.testing.assert_allclose(result.bid_dispatch_mw, bid_lp, atol=1e-6)
        assert result.unserved_demand_mw == pytest.approx(
            unserved_lp, abs=1e-6
        )
        assert result.price_aud_per_mwh == pytest.approx(price, abs=1e-6)
