"""Run independent replications in sequence or in parallel processes.

Each replication draws its own seed from its index, so its result does
not depend on which process runs it or in what order: running with
several workers gives exactly the results of a single process.
"""

from __future__ import annotations

import logging
import multiprocessing
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed

logger = logging.getLogger(__name__)


def map_replications[T](
    task: Callable[[int], T], n_replications: int, workers: int = 1
) -> list[T]:
    """Run ``task`` for every replication index and collect the results.

    Parameters
    ----------
    task : callable
        Function of the replication index, starting at 0. With more
        than one worker it runs in freshly started processes, so it
        must be picklable: a module-level function, or a
        ``functools.partial`` of one.
    n_replications : int
        Number of replications.
    workers : int
        Number of processes; 1 runs every replication in this process.

    Returns
    -------
    list
        Results in replication order.

    Raises
    ------
    ValueError
        If ``workers`` is below 1.
    """
    if workers < 1:
        raise ValueError("workers must be at least 1")
    if workers == 1:
        results = []
        for replication in range(n_replications):
            logger.info(
                "replication %d of %d", replication + 1, n_replications
            )
            results.append(task(replication))
        return results
    done: dict[int, T] = {}
    # Spawned processes start fresh, which is safe in every platform and
    # the default on macOS; forking a multi-threaded process is not.
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        futures = {
            pool.submit(task, replication): replication
            for replication in range(n_replications)
        }
        for future in as_completed(futures):
            done[futures[future]] = future.result()
            logger.info(
                "replication %d finished (%d of %d)",
                futures[future] + 1,
                len(done),
                n_replications,
            )
    return [done[replication] for replication in range(n_replications)]
