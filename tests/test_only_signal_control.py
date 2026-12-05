import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read_text(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


class OnlySignalControlTest(unittest.TestCase):
    def test_base_configs_enable_only_signal_control(self):
        for cfg in (
            "configs/tsc/base.yml",
            "configs/tsc_preemption/base.yml",
            "configs/tsc_preemption_routeEMV/base.yml",
        ):
            text = read_text(cfg)
            self.assertRegex(text, r"(?m)^\s+only_signal_control:\s+True\s*$")
            self.assertRegex(text, r"(?m)^\s+disable_route_guidance:\s+True\s*$")
            self.assertRegex(text, r"(?m)^\s+disable_emv_injection:\s+True\s*$")
            self.assertRegex(text, r"(?m)^\s+disable_emv_preemption:\s+True\s*$")

    def test_world_disables_guidance_when_only_signal_control(self):
        source = read_text("world/world_sumo.py")
        self.assertIn("def _registered_world_bool", source)
        self.assertIn("self.only_signal_control = _registered_world_bool", source)
        self.assertIn("self.disable_route_guidance = (", source)
        self.assertIn(
            "This branch disables route guidance and keeps fixed routes",
            source,
        )

        guarded_blocks = {
            "_init_emv_routing": r"def _init_emv_routing\(self\):.*?"
            r"disable_route_guidance.*?self\._emv_router = None.*?return",
            "_emv_routing_tick": r"def _emv_routing_tick\(self\):.*?"
            r"disable_route_guidance.*?return",
            "_emv_apply_static_route_once": r"def _emv_apply_static_route_once\(self\):.*?"
            r"disable_route_guidance.*?return",
            "_tick_rl": r"def _tick_rl\(self, ev_id: str\):.*?"
            r"disable_route_guidance.*?return",
            "_enable_rerouting_device": r"def _enable_rerouting_device\(self, ev_id: str\):.*?"
            r"disable_route_guidance.*?return",
        }
        for name, pattern in guarded_blocks.items():
            self.assertIsNotNone(re.search(pattern, source, re.S), name)

    def test_world_disables_runtime_vehicle_injection(self):
        source = read_text("world/world_sumo.py")
        self.assertIsNotNone(
            re.search(
                r"def _init_emergency_vehicle_config\(self, sumo_dict\):.*?"
                r"disable_emv_injection.*?self\.ev_enable = False.*?return",
                source,
                re.S,
            )
        )
        self.assertIsNotNone(
            re.search(
                r"def _maybe_inject_emergency_vehicle\(self\):.*?"
                r"disable_emv_injection.*?return",
                source,
                re.S,
            )
        )
        self.assertIsNotNone(
            re.search(
                r"def _init_emv_preemption\(self\):.*?"
                r"disable_emv_preemption.*?return",
                source,
                re.S,
            )
        )

    def test_action_space_is_signal_phase_control(self):
        env_source = read_text("environment.py")
        world_source = read_text("world/world_sumo.py")
        agent_sources = "\n".join(
            read_text(path)
            for path in ("agent/dqn.py", "agent/fixedtime.py", "agent/maxpressure.py")
        )

        self.assertIn("self.action_space = gym.spaces.MultiDiscrete(action_dims)", env_source)
        self.assertIn("intersection.pseudo_step(action[i])", world_source)
        self.assertIn("gym.spaces.Discrete(len(self.world.id2intersection[inter_id].phases))", agent_sources)
        self.assertIn("gym.spaces.Discrete(len(self.inter_obj.phases))", agent_sources)
        self.assertNotIn("setRoute(", env_source + agent_sources)
        self.assertNotIn("rerouteTraveltime(", env_source + agent_sources)
        self.assertNotIn("changeTarget(", env_source + agent_sources)


if __name__ == "__main__":
    unittest.main()
