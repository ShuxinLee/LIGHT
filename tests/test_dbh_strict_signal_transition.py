"""Unit tests for the opt-in, physical-time yellow transition state machine."""

from types import SimpleNamespace
import unittest

from world.world_sumo import Intersection


def fake_intersection(step: float = 1.0):
    inter = SimpleNamespace(
        world=SimpleNamespace(strict_signal_transition=True, step_length=step),
        phases=[0, 1, 2, 3], yellow_phase_time=3.0, virtual_phase=0,
        current_phase=0, current_phase_time=0.0, _strict_green_action=0,
        _strict_transition_target=None, _strict_transition_elapsed=0.0,
    )
    inter.get_current_phase = lambda: inter.current_phase
    inter.calls = []

    def prepare(action):
        inter.calls.append(("yellow", action))
        inter.current_phase = 4

    def change(phase):
        inter.calls.append(("phase", phase))
        inter.current_phase = phase

    inter.prep_phase = prepare
    inter._change_phase = change
    inter._strict_pseudo_step = Intersection._strict_pseudo_step.__get__(inter)
    return inter


class StrictSignalTransitionTests(unittest.TestCase):
    def test_generated_transition_uses_yellow_only_in_strict_mode(self):
        class Phase:
            def __init__(self, duration, state):
                self.duration = duration
                self.state = state

        original = Intersection.create_yellows.__globals__["libsumo"].trafficlight.Phase
        Intersection.create_yellows.__globals__["libsumo"].trafficlight.Phase = Phase
        try:
            phases = [Phase(1.0, "GGrr"), Phase(1.0, "rrGG")]
            strict = SimpleNamespace(world=SimpleNamespace(strict_signal_transition=True))
            legacy = SimpleNamespace(world=SimpleNamespace(strict_signal_transition=False))
            strict_states = [phase.state for phase in Intersection.create_yellows(strict, phases, 3.0, 1)[0]]
            legacy_states = [phase.state for phase in Intersection.create_yellows(legacy, phases, 3.0, 1)[0]]
        finally:
            Intersection.create_yellows.__globals__["libsumo"].trafficlight.Phase = original
        self.assertTrue(any("y" in state for state in strict_states))
        self.assertFalse(any("y" in state for state in legacy_states))

    def test_one_second_has_three_yellow_steps(self):
        inter = fake_intersection(1.0)
        states = []
        for _ in range(4):
            Intersection.pseudo_step(inter, 1)
            states.append(inter.current_phase)
        self.assertEqual(states, [4, 4, 4, 1])
        self.assertEqual(inter._strict_green_action, 1)

    def test_half_second_has_six_yellow_steps(self):
        inter = fake_intersection(0.5)
        states = []
        for _ in range(7):
            Intersection.pseudo_step(inter, 2)
            states.append(inter.current_phase)
        self.assertEqual(states, [4, 4, 4, 4, 4, 4, 2])

    def test_hold_green_has_no_yellow(self):
        inter = fake_intersection()
        for _ in range(10):
            Intersection.pseudo_step(inter, 0)
        self.assertEqual(inter.current_phase, 0)
        self.assertFalse(any(name == "yellow" for name, _ in inter.calls))

    def test_midtransition_target_change_rejected(self):
        inter = fake_intersection()
        Intersection.pseudo_step(inter, 1)
        with self.assertRaisesRegex(ValueError, "target changed"):
            Intersection.pseudo_step(inter, 2)

    def test_invalid_action_rejected(self):
        inter = fake_intersection()
        with self.assertRaisesRegex(ValueError, "existing green"):
            Intersection.pseudo_step(inter, 9)


if __name__ == "__main__":
    unittest.main()
