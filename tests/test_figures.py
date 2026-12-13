from pathlib import Path

import pytest

from batsim.evaluation.figures import (
    FIGURES,
    load_results,
    save_figures,
    spread_labels,
)
from batsim.evaluation.labels import SCENARIOS
from conftest import SYNTHETIC_BATTERIES, SYNTHETIC_RUN


def test_load_results_reads_every_table(synthetic_results: Path) -> None:
    results = load_results(synthetic_results, SYNTHETIC_RUN)
    assert set(results.summary["scenario"]) == set(SCENARIOS)
    assert results.battery_mw == SYNTHETIC_BATTERIES
    assert not results.replications.empty


# Random test data can leave too little room for tight layout.
@pytest.mark.filterwarnings("ignore:Tight layout not applied")
def test_save_figures_writes_every_figure(
    synthetic_results: Path, tmp_path: Path
) -> None:
    out = tmp_path / "figures"
    results = load_results(synthetic_results, SYNTHETIC_RUN)
    paths = save_figures(results, out, SYNTHETIC_RUN)
    assert [path.name for path in paths] == [
        f"{SYNTHETIC_RUN}_{name}.png" for name in FIGURES
    ]
    assert all(path.stat().st_size > 0 for path in paths)


def test_spread_labels_keeps_order_and_gap() -> None:
    placed = spread_labels([1.0, 0.95, 3.0, 0.9], min_gap=0.2)
    assert placed[3] == pytest.approx(0.9)
    assert placed[1] == pytest.approx(1.1)
    assert placed[0] == pytest.approx(1.3)
    assert placed[2] == pytest.approx(3.0)


def test_spread_labels_leaves_distant_labels() -> None:
    assert spread_labels([0.0, 5.0], min_gap=1.0) == [0.0, 5.0]
