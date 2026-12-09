"""Physical and cost parameters of a battery."""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class Battery:
    """One battery, or one aggregate of similar batteries.

    Attributes
    ----------
    name : str
        Identifier of the battery.
    power_mw : float
        Maximum charging and discharging power, MW.
    energy_mwh : float
        Energy capacity, MWh.
    round_trip_efficiency : float
        Share of charged energy that can be discharged, between 0
        and 1.
    soc_min_share, soc_max_share : float
        Lower and upper limits of the state of charge, as shares of
        ``energy_mwh``.
    initial_soc_share : float
        State of charge at the start of each optimisation period, as a
        share of ``energy_mwh``. The battery must end the period at
        least this full.
    degradation_cost_aud_per_mwh : float
        Linear degradation cost per MWh discharged, AUD/MWh.
    quadratic_degradation_factor : float
        Size of the quadratic degradation term relative to the linear
        one (dimensionless, see ``quadratic_degradation_aud_per_mw2h``).
    """

    name: str
    power_mw: float
    energy_mwh: float
    round_trip_efficiency: float
    soc_min_share: float
    soc_max_share: float
    initial_soc_share: float
    degradation_cost_aud_per_mwh: float
    quadratic_degradation_factor: float

    def __post_init__(self) -> None:
        """Check that power and energy are positive."""
        if self.power_mw <= 0 or self.energy_mwh <= 0:
            raise ValueError(f"{self.name}: power and energy must be > 0")

    @property
    def duration_hours(self) -> float:
        """Hours of discharge at full power from full to empty."""
        return self.energy_mwh / self.power_mw

    @property
    def one_way_efficiency(self) -> float:
        """Efficiency of charging, and of discharging, each (0 to 1)."""
        return float(self.round_trip_efficiency**0.5)

    @property
    def quadratic_degradation_aud_per_mw2h(self) -> float:
        """Coefficient ``q`` of the degradation term ``0.5 * q * d**2``.

        ``d`` is the discharge in MW over one hour. The term makes the
        battery's optimisation problem strictly convex, so that its
        optimal schedule is unique. At full discharge power the term
        equals ``quadratic_degradation_factor / 2`` times the linear
        degradation cost. Unit: AUD per MW squared per hour.
        """
        return (
            self.quadratic_degradation_factor
            * self.degradation_cost_aud_per_mwh
            / self.power_mw
        )
