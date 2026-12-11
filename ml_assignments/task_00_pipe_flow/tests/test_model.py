from dataclasses import replace
from math import nan, pi
import unittest

from pipe_flow.model import Pipe


class TestPipe(unittest.TestCase):
    def setUp(self):
        self.pipe = Pipe(0.00227, 0.521646, 1.48e-5, 1.0)

    def test_profile_at_axis_half_radius_and_wall(self):
        for fraction, factor in [(0, 2), (0.5, 1.5), (1, 0)]:
            speed = self.pipe.axial_velocity(fraction * self.pipe.radius_m)
            self.assertAlmostEqual(speed, factor * self.pipe.mean_speed_m_s)

    def test_inversion_of_pressure_gradient(self):
        pipe = self.pipe
        axis = pipe.kinematic_pressure_drop_per_m * pipe.radius_m**2 / (4 * pipe.kinematic_viscosity_m2_s)
        self.assertAlmostEqual(axis, pipe.axial_velocity(0))

    def test_density_changes_dynamic_pressure_only(self):
        dense = replace(self.pipe, density_kg_m3=2)
        self.assertEqual(dense.kinematic_pressure_drop_per_m, self.pipe.kinematic_pressure_drop_per_m)
        self.assertEqual(dense.pressure_drop_pa_per_m, 2 * self.pipe.pressure_drop_pa_per_m)
        self.assertEqual(dense.reynolds_number, self.pipe.reynolds_number)

    def test_volume_flux_and_quadrature_error(self):
        for n in (1, 4, 8, 16, 32, 64):
            expected = pi * self.pipe.radius_m**2 * self.pipe.mean_speed_m_s
            self.assertAlmostEqual(self.pipe.integrated_discharge(n) / expected, 1 - n**-2)

    def test_zero_and_reverse_flow(self):
        for speed in (0, -self.pipe.mean_speed_m_s):
            pipe = replace(self.pipe, mean_speed_m_s=speed)
            self.assertEqual(pipe.axial_velocity(0), 2 * speed)
            self.assertAlmostEqual(pipe.integrated_discharge(4), pi * pipe.radius_m**2 * speed * 15/16)

    def test_invalid_inputs(self):
        for name, value in (("radius_m", 0), ("density_kg_m3", -1),
                            ("kinematic_viscosity_m2_s", nan), ("mean_speed_m_s", nan)):
            with self.assertRaises(ValueError):
                replace(self.pipe, **{name: value})
        for position in (-0.1, self.pipe.radius_m * 2, nan):
            with self.assertRaises(ValueError):
                self.pipe.axial_velocity(position)
        for intervals in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                self.pipe.integrated_discharge(intervals)
