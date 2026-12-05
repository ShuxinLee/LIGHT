"""Source-only H34 role/support fixtures; no engine startup or old batch replay."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unittest

from utils.traffic.native_actuation_domain import (
    ActuationDomain, DIRECT, INVARIANT, UNSUPPORTED, classify, domain_support, read_domain, set_bits,
)
from utils.traffic.service_deficit_ppo import GovernorInfeasible, GovernorSettings, MovementStatus, governor_mask


class DomainTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = GovernorSettings(10, 120, .9)
        self.direct = ActuationDomain("n:0", "n", 0, 0, "x", "r", ":v", ("G", "r", "r", "r"), (0,), (0,), (), (), DIRECT)
        self.invariant = ActuationDomain("n:1", "n", 1, 1, "y", "s", ":w", ("s",) * 4, (), (0, 1, 2, 3), (), (), INVARIANT)
        self.domains = {d.movement: d for d in (self.direct, self.invariant)}
        self.rows = [MovementStatus("n:0", (0,), (0,), 1, 0., 0., 0.),
                     MovementStatus("n:1", (0, 1, 2, 3), (), 2, 130., 140., 0.)]

    def support(self, rows: list[MovementStatus] | None = None, **kw: object):
        return domain_support(self.rows if rows is None else rows, self.domains, 2, 20., self.settings, **kw)

    def test_bits_are_right_to_left(self) -> None:
        self.assertEqual(set_bits("1001", 4), (0, 3))

    def test_bad_width_or_symbol_rejected(self) -> None:
        for bits in ("001", "001X"):
            with self.assertRaises(ValueError):
                set_bits(bits, 4)

    def test_variable_protection_direct(self) -> None:
        self.assertEqual(classify(("r", "G", "g", "r"), (0,), (0,)), DIRECT)

    def test_constant_s_requires_no_encoded_foes(self) -> None:
        self.assertEqual(classify(("s",) * 4, (), ()), INVARIANT)
        self.assertEqual(classify(("s",) * 4, (0,), ()), UNSUPPORTED)

    def test_constant_g_or_unprotected_variable_unsupported(self) -> None:
        self.assertEqual(classify(("G",) * 4, (), ()), UNSUPPORTED)
        self.assertEqual(classify(("r", "g", "r", "s"), (), ()), UNSUPPORTED)

    def test_wrong_action_count_or_state_unsupported(self) -> None:
        self.assertEqual(classify(("G", "r"), (), ()), UNSUPPORTED)
        self.assertEqual(classify(("G", "r", "y", "r"), (), ()), UNSUPPORTED)

    def test_invariant_oldest_recorded_not_fabricated_as_protected(self) -> None:
        support = self.support()
        self.assertEqual(support.allowed, (True,) * 4)
        self.assertEqual(len(support.invariant_alarms), 1)
        self.assertTrue(support.invariant_alarms[0]["deadline_exceeded"])
        self.assertEqual(support.invariant_alarms[0]["stopped_count"], 2)
        self.assertIsNone(support.urgent_movement)

    def test_original_h33_gate_remains_failed_for_same_fixture(self) -> None:
        with self.assertRaisesRegex(GovernorInfeasible, "HAS_NO_PROTECTED_ACTION"):
            governor_mask(self.rows, 2, 20., self.settings)

    def test_direct_oldest_still_forces_original_protected_action(self) -> None:
        rows = [replace(self.rows[0], no_discharge_seconds=125.), self.rows[1]]
        self.assertEqual(self.support(rows).allowed, (True, False, False, False))

    def test_direct_oldest_receiver_conflict_still_fails(self) -> None:
        rows = [replace(self.rows[0], no_discharge_seconds=125., receiver_occupancy=.95), self.rows[1]]
        with self.assertRaisesRegex(GovernorInfeasible, "NOT_RECEIVABLE"):
            self.support(rows)

    def test_invariant_receiving_alarm_not_claimed_phase_shield(self) -> None:
        rows = [self.rows[0], replace(self.rows[1], receiver_occupancy=.95)]
        support = self.support(rows)
        self.assertEqual(support.allowed, (True,) * 4)
        self.assertTrue(support.invariant_alarms[0]["receiver_exceeded"])

    def test_minimum_green_preserved(self) -> None:
        support = domain_support(self.rows, self.domains, 2, 7., self.settings)
        self.assertEqual(support.allowed, (False, False, True, False))

    def test_yellow_target_preserved(self) -> None:
        self.assertEqual(self.support(yellow_target=1).allowed, (False, True, False, False))

    def test_missing_current_movement_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.support(self.rows[:1])

    def test_unknown_current_movement_rejected(self) -> None:
        rows = [replace(self.rows[0], movement="other"), self.rows[1]]
        with self.assertRaises(ValueError):
            self.support(rows)

    def test_wrong_runtime_actions_rejected(self) -> None:
        rows = [replace(self.rows[0], protected_actions=(), service_actions=(0,)), self.rows[1]]
        with self.assertRaises(ValueError):
            self.support(rows)

    def test_bad_role_not_silently_ignored(self) -> None:
        self.domains["n:1"] = replace(self.invariant, role=UNSUPPORTED)
        with self.assertRaises(ValueError):
            self.support()

    def test_all_direct_receivers_blocked_fails_closed(self) -> None:
        rows, domains = [], {}
        for action in range(4):
            states = tuple("G" if a == action else "r" for a in range(4))
            d = replace(self.direct, movement=f"n:{action}", link_index=action, states=states, service=(action,), protected=(action,))
            domains[d.movement] = d
            rows.append(MovementStatus(d.movement, (action,), (action,), 1, 150., 150., 1.))
        with self.assertRaisesRegex(GovernorInfeasible, "ALL_RECEIVERS_EXCLUDED"):
            domain_support(rows, domains, 0, 20., self.settings)

    def test_node_with_no_direct_lever_unsupported(self) -> None:
        with self.assertRaisesRegex(ValueError, "no directly controlled"):
            domain_support(self.rows[1:], {"n:1": self.invariant}, 0, 20., self.settings)

    def test_actual_source_expectation_and_failed_link_role(self) -> None:
        root = Path(__file__).resolve().parents[1]
        domains = read_domain(root / "data/raw_data/changsha4x4/changsha4x4.net.xml")
        self.assertEqual(len(domains), 192)
        self.assertEqual(sum(d.role == DIRECT for d in domains.values()), 128)
        self.assertEqual(sum(d.role == INVARIANT for d in domains.values()), 64)
        self.assertEqual(domains["J7:9"].role, INVARIANT)


if __name__ == "__main__":
    unittest.main()
