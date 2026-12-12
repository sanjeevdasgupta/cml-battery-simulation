import pytest

from batsim.evaluation.parallel import map_replications


def _square(replication: int) -> int:
    return replication * replication


@pytest.mark.parametrize("workers", [1, 3])
def test_results_come_back_in_replication_order(workers: int) -> None:
    assert map_replications(_square, 7, workers) == [r * r for r in range(7)]


def test_at_least_one_worker_is_needed() -> None:
    with pytest.raises(ValueError, match="workers"):
        map_replications(_square, 3, 0)
