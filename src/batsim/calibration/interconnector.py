"""Interconnector to the neighbouring region calibrated to observed flows.

The link is limited to the largest import and export observed in the
data period. When the flow is well inside these limits, the two
regional prices differ only by a small margin, mainly losses on the
link; the margins are the median price gaps in such hours, estimated
separately for imports and exports.
"""

from __future__ import annotations

import pandas as pd

from batsim.config import DataConfig, InterconnectorConfig
from batsim.data.prepare import data_period
from batsim.market.offers import InterconnectorLink


def calibrate_interconnector(
    hourly: pd.DataFrame, data: DataConfig, settings: InterconnectorConfig
) -> InterconnectorLink:
    """Estimate the link's limits and price margins.

    Parameters
    ----------
    hourly : pandas.DataFrame
        Hourly inputs with ``net_interchange_mw`` (positive for
        exports), ``price_aud_per_mwh`` and
        ``neighbour_price_aud_per_mwh``, indexed by hour start.
    data : DataConfig
        Data period.
    settings : InterconnectorConfig
        Share of the limit below which flows count as unconstrained,
        and the factor applied to the limits.

    Returns
    -------
    InterconnectorLink
    """
    period = data_period(hourly, data)
    flow = period["net_interchange_mw"]
    gap = period["price_aud_per_mwh"] - period["neighbour_price_aud_per_mwh"]
    import_limit = float(max(-flow.min(), 0.0))
    export_limit = float(max(flow.max(), 0.0))
    share = settings.unconstrained_share
    importing = (flow < 0) & (flow > -share * import_limit)
    exporting = (flow > 0) & (flow < share * export_limit)
    if not importing.any() or not exporting.any():
        raise ValueError("need unconstrained hours in both directions")
    return InterconnectorLink(
        import_limit_mw=settings.limit_scale * import_limit,
        export_limit_mw=settings.limit_scale * export_limit,
        import_margin_aud_per_mwh=float(gap[importing].median()),
        export_margin_aud_per_mwh=float(-gap[exporting].median()),
    )
