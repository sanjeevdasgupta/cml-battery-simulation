"""Independent random streams for one replication.

All runs within a replication (the factual run and every
counterfactual run) are built from the same seed, so they see
identical weather, outages and forecast errors. Outcome differences
between them are then due to the batteries alone, not to different
random draws. This is the method of common random numbers.
"""

from __future__ import annotations

import dataclasses

import numpy as np


@dataclasses.dataclass(frozen=True)
class SeedBundle:
    """One random number generator per source of randomness.

    Attributes
    ----------
    weather : numpy.random.Generator
        Resampling of historical weather days.
    outages : numpy.random.Generator
        Thermal outages and battery availability.
    forecast_errors : numpy.random.Generator
        Errors of demand, wind and solar forecasts.
    switchback : numpy.random.Generator
        Random switching of the battery fleet on and off.
    """

    weather: np.random.Generator
    outages: np.random.Generator
    forecast_errors: np.random.Generator
    switchback: np.random.Generator

    @classmethod
    def from_seed(cls, seed: int) -> SeedBundle:
        """Create the four streams from one replication seed.

        Parameters
        ----------
        seed : int
            Replication seed. The same seed always gives the same
            streams.

        Returns
        -------
        SeedBundle
            Four statistically independent generators. Drawing from
            one does not change the others.
        """
        children = np.random.SeedSequence(seed).spawn(4)
        weather, outages, forecast_errors, switchback = (
            np.random.default_rng(child) for child in children
        )
        return cls(weather, outages, forecast_errors, switchback)


def replication_seed(base_seed: int, replication: int) -> int:
    """Return the seed of one replication.

    Parameters
    ----------
    base_seed : int
        Study-wide seed from the configuration.
    replication : int
        Replication index, starting at 0.

    Returns
    -------
    int
        A seed that is reproducible and distinct for each replication.

    Raises
    ------
    ValueError
        If ``replication`` is negative.
    """
    if replication < 0:
        raise ValueError("replication must be non-negative")
    # The varying index goes first, as recommended in: NumPy Developers.
    # Parallel random number generation. NumPy documentation, accessed
    # 8 December 2026.
    # https://numpy.org/devdocs/reference/random/parallel.html
    state = np.random.SeedSequence([replication, base_seed])
    return int(state.generate_state(1)[0])
