"""Estimators of the batteries' effect on prices and curtailment.

Estimators work only with ``batsim.observe.AnalystData`` and the
public market rules in ``batsim.market``. They must not import any
part of the simulation itself; a test enforces this.
"""
