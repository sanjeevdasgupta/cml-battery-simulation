"""Interconnector to the neighbouring region calibrated to observed flows.

The limits on flow into and out of the region are AEMO's hourly
interconnector limits, part of the hourly inputs. When the flow is
well inside the hour's limit, the two regional prices differ only by a
small margin, mainly losses on the links; the margins are the median
price gaps in such hours, estimated separately for imports and
exports.
"""

from __future__ import annotations

import pandas as pd

from batsim.config import DataConfig, InterconnectorConfig
from batsim.data.prepare import data_period
from batsim.market.offers import InterconnectorLink


def calibrate_interconnector(
    hourly: pd.DataFrame, data: DataConfig, settings: InterconnectorConfig
) -> InterconnectorLink:
    """Estimate the link's price margins.

    Parameters
    ----------
    hourly : pandas.DataFrame
        Hourly inputs with ``net_interchange_mw`` (positive for
        exports), ``import_limit_mw``, ``export_limit_mw``,
        ``price_aud_per_mwh`` and ``neighbour_price_aud_per_mwh``,
        indexed by hour start.
    data : DataConfig
        Data period.
    settings : InterconnectorConfig
        Share of the hour's limit below which flows count as
        unconstrained, and the factor applied to the limits.

    Returns
    -------
    InterconnectorLink
    """
    period = data_period(hourly, data)
    flow = period["net_interchange_mw"]
    gap = period["price_aud_per_mwh"] - period["neighbour_price_aud_per_mwh"]
    share = settings.unconstrained_share
    importing = (flow < 0) & (-flow < share * period["import_limit_mw"])
    exporting = (flow > 0) & (flow < share * period["export_limit_mw"])
    if not importing.any() or not exporting.any():
        raise ValueError("need unconstrained hours in both directions")
    return InterconnectorLink(
        import_margin_aud_per_mwh=float(gap[importing].median()),
        export_margin_aud_per_mwh=float(-gap[exporting].median()),
        limit_scale=settings.limit_scale,
    )
