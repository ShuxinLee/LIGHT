"""Integrity checks do not turn a failed parameter gate into control authorization."""
import unittest

from scripts.audit_h26_postrun_measurements import audit_signals


class SignalAuditTests(unittest.TestCase):
    def records(self, states: list[str]) -> list[dict]:
        return [{"time": i * .5, "states": {f"n{k}": state for k in range(16)}} for i, state in enumerate(states)]

    def test_three_second_yellow(self) -> None:
        result = audit_signals(self.records(["Gr", *["yr"] * 6, "rG"]))
        self.assertTrue(all(result["checks"].values()))
        self.assertEqual(result["yellow_spans"], 16)

    def test_short_yellow_and_direct_change_fail(self) -> None:
        result = audit_signals(self.records(["Gr", "yr", "rG", "Gr"]))
        self.assertFalse(result["checks"]["yellow_duration_three_seconds"])
        self.assertFalse(result["checks"]["no_direct_non_yellow_change"])


if __name__ == "__main__":
    unittest.main()
