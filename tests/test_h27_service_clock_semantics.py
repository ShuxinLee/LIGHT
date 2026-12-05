"""No simulator, fitted table or algorithm alteration is needed for these checks."""
import json
import unittest

from scripts.audit_h27_service_clock_semantics import characterize_clock, isolated_discharge


class ServiceClockSemanticsTests(unittest.TestCase):
    def test_actual_executor_application_and_observation_clocks(self) -> None:
        clock = characterize_clock()
        self.assertEqual(clock["green_applied_time"], 3.)
        self.assertEqual(clock["first_pre_command_green_observation_time"], 3.5)
        self.assertEqual(clock["observation_lag_seconds"], .5)
        self.assertFalse(clock["is_actual_simulation"])

    def test_existing_discharge_is_fractional_fluid_mass(self) -> None:
        result = isolated_discharge(3., .5)
        self.assertTrue(result["formula_matches"])
        self.assertAlmostEqual(result["actual_existing_model_ten_second_mass"], 9.5 / 3.)
        self.assertEqual(result["time_to_one_vehicle_mass"], 3.5)
        json.dumps(result, allow_nan=False)

    def test_first_crossing_latency_is_not_lost_time(self) -> None:
        result = isolated_discharge(3., 1.)
        self.assertEqual(result["actual_existing_model_ten_second_mass"], 3.)
        self.assertEqual(result["time_to_one_vehicle_mass"], 4.)
        # Four hypothetical crossings at1/4/7/10s require an intercept of -2s.
        self.assertEqual(10 - 4 * 3., -2.)

    def test_zero_loss_config_rejected_without_changing_model_validation(self) -> None:
        with self.assertRaisesRegex(ValueError, "finite positive service times"):
            isolated_discharge(3., 0.)


if __name__ == "__main__":
    unittest.main()
