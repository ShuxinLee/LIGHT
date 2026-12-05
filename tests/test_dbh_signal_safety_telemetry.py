from types import SimpleNamespace
import unittest

from world.world_sumo import World


class SignalSafetyTelemetryTests(unittest.TestCase):
    def test_direct_engine_telemetry_is_read_only_and_serializable(self) -> None:
        simulation = SimpleNamespace(
            getDeltaT=lambda: 0.5,
            getCollidingVehiclesIDList=lambda: ("v2", "v1"),
            getStartingTeleportIDList=lambda: ("v3",),
            getDepartedIDList=lambda: ("v4",),
        )
        trafficlight = SimpleNamespace(
            getRedYellowGreenState=lambda identifier: {"I0": "GGrr", "I1": "yyrr"}[identifier],
            getPhase=lambda identifier: {"I0": 0, "I1": 4}[identifier],
        )
        world = SimpleNamespace(
            eng=SimpleNamespace(simulation=simulation, trafficlight=trafficlight),
            intersections=[SimpleNamespace(id="I0"), SimpleNamespace(id="I1")],
            strict_signal_transition=True,
            only_signal_control=True,
            disable_route_guidance=True,
        )
        result = World.get_signal_safety_debug_metrics(world)
        self.assertEqual(result["simulation_step_seconds"], 0.5)
        self.assertEqual(result["collision_ids"], ["v1", "v2"])
        self.assertEqual(result["teleport_start_ids"], ["v3"])
        self.assertEqual(result["signal_states"], ["GGrr", "yyrr"])
        self.assertTrue(result["only_signal_control"])


if __name__ == "__main__":
    unittest.main()
