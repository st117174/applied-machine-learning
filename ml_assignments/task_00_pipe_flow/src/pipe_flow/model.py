"""Analytical reference and composite trapezoidal area integration."""

from dataclasses import dataclass
from math import fsum, isfinite, pi


@dataclass(frozen=True)
class Pipe:
    radius_m: float
    mean_speed_m_s: float
    kinematic_viscosity_m2_s: float
    density_kg_m3: float

    def __post_init__(self):
        positive = (self.radius_m, self.kinematic_viscosity_m2_s, self.density_kg_m3)
        if any(not isfinite(value) or value <= 0 for value in positive):
            raise ValueError("Radius, kinematic viscosity and density must be finite and positive.")
        if not isfinite(self.mean_speed_m_s):
            raise ValueError("Mean speed must be finite.")

    def axial_velocity(self, radius):
        if not 0 <= radius <= self.radius_m:
            raise ValueError("Radial position must be within the pipe.")
        return 2 * self.mean_speed_m_s * (1 - (radius / self.radius_m) ** 2)

    @property
    def exact_discharge(self):
        return pi * self.radius_m**2 * self.mean_speed_m_s

    @property
    def kinematic_pressure_drop_per_m(self):
        return 8 * self.kinematic_viscosity_m2_s * self.mean_speed_m_s / self.radius_m**2

    @property
    def pressure_drop_pa_per_m(self):
        return self.density_kg_m3 * self.kinematic_pressure_drop_per_m

    @property
    def reynolds_number(self):
        return 2 * self.radius_m * abs(self.mean_speed_m_s) / self.kinematic_viscosity_m2_s

    def integrated_discharge(self, intervals):
        if isinstance(intervals, bool) or not isinstance(intervals, int) or intervals < 1:
            raise ValueError("Specify a positive integer number of intervals.")
        step = self.radius_m / intervals
        # The integrand 2*pi*r*u is zero at both endpoints.
        return 2 * pi * step * fsum(
            (j * step) * self.axial_velocity(j * step) for j in range(1, intervals)
        )
