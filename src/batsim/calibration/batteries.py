"""Battery fleet built from the region's registered batteries.

The fleet is every bidirectional battery unit that dispatched in the
chosen month. Units are grouped by storage duration (energy over
power), and each group is simulated as one aggregate battery with the
group's total power and energy, so the fleet keeps its real mix of
short and long batteries.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from batsim.agents.battery import Battery
from batsim.config import BatteryFleetConfig
from batsim.data.prepare import BATTERY

BIDIRECTIONAL = "BIDIRECTIONAL"


def fleet_units(units: pd.DataFrame, fleet_month: str) -> pd.DataFrame:
    """Return the battery units that dispatched in ``fleet_month``.

    Parameters
    ----------
    units : pandas.DataFrame
        Processed unit list with ``category``, ``DISPATCHTYPE``,
        ``capacity_mw``, ``storage_mwh``, ``first_dispatch`` and
        ``last_dispatch``.
    fleet_month : str
        Month, ``YYYY-MM``.

    Returns
    -------
    pandas.DataFrame
        The selected rows of ``units``.
    """
    start = pd.Timestamp(f"{fleet_month}-01")
    end = start + pd.offsets.MonthBegin(1)
    selected = units.loc[
        (units["category"] == BATTERY)
        & (units["DISPATCHTYPE"] == BIDIRECTIONAL)
        & (units["first_dispatch"] < end)
        & (units["last_dispatch"] >= start)
    ]
    missing = selected[["capacity_mw", "storage_mwh"]].isna().any(axis=1)
    if missing.any():
        names = ", ".join(selected.loc[missing, "DUID"])
        raise ValueError(f"batteries without power or energy: {names}")
    return selected


def calibrate_battery_fleet(
    units: pd.DataFrame, fleet: BatteryFleetConfig
) -> tuple[Battery, ...]:
    """Build one aggregate battery per duration group.

    Parameters
    ----------
    units : pandas.DataFrame
        Processed unit list (see :func:`fleet_units`).
    fleet : BatteryFleetConfig
        Fleet month, duration bounds, scale and shared parameters.

    Returns
    -------
    tuple of Battery
        One battery per non-empty group, shortest first.
    """
    selected = fleet_units(units, fleet.fleet_month)
    duration = selected["storage_mwh"] / selected["capacity_mw"]
    bounds = fleet.duration_bounds_hours
    group = np.searchsorted(np.asarray(bounds), duration, side="left")
    totals = selected.groupby(group)[["capacity_mw", "storage_mwh"]].sum()
    labels = _group_labels(bounds)
    return tuple(
        Battery(
            name=labels[number],
            power_mw=fleet.fleet_scale * float(power),
            energy_mwh=fleet.fleet_scale * float(energy),
            round_trip_efficiency=fleet.round_trip_efficiency,
            soc_min_share=fleet.soc_min_share,
            soc_max_share=fleet.soc_max_share,
            initial_soc_share=fleet.initial_soc_share,
            degradation_cost_aud_per_mwh=fleet.degradation_cost_aud_per_mwh,
            quadratic_degradation_factor=fleet.quadratic_degradation_factor,
        )
        for number, power, energy in zip(
            totals.index.to_numpy(dtype=int).tolist(),
            totals["capacity_mw"].to_numpy(),
            totals["storage_mwh"].to_numpy(),
            strict=True,
        )
    )


def _group_labels(bounds: tuple[float, ...]) -> list[str]:
    """Name each group after its durations, e.g. ``batteries_1.5_to_3h``."""
    edges = [f"{bound:g}" for bound in bounds]
    if not edges:
        return ["batteries"]
    return (
        [f"batteries_up_to_{edges[0]}h"]
        + [
            f"batteries_{low}_to_{high}h"
            for low, high in zip(edges, edges[1:], strict=False)
        ]
        + [f"batteries_over_{edges[-1]}h"]
    )
