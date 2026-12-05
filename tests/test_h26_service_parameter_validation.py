from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from tests.test_h25_prefix_behavior_control import prefix_fixture
from utils.traffic.service_parameter_validation import (
    classify_events, fit_profiles, serialize_state, deserialize_state,
)
from scripts.analyze_h26_service_parameters import applicability_gate


class ParameterTests(unittest.TestCase):
    def test_parameter_gate_requires_count_gain_not_just_event_gain(self) -> None:
        events = {method: {"startup": {"mae": 1.}, "headway": {"mae": value}}
                  for method, value in (("pooled", 1.), ("behavior", .9), ("original", 1.1))}
        scores = [{"seed": seed, "service_n": 100, "queue_n": 100,
                   **{method + "_" + field + "_error": value
                      for method, value in (("pooled", 100.), ("behavior", 100.), ("original", 110.))
                      for field in ("service", "queue")}} for seed in (1633, 1634)]
        result = applicability_gate(events, scores, True)
        self.assertFalse(result["passed"])
        for row in scores:
            row["behavior_service_error"] = 90.
        result = applicability_gate(events, scores, True)
        self.assertTrue(result["passed"])
        self.assertFalse(result["control_benefit_established"])
        scores[1]["behavior_service_error"] = 101.
        self.assertFalse(applicability_gate(events, scores, True)["passed"])

    def test_serialization_preserves_prefix_rollout(self) -> None:
        _, model, state = prefix_fixture()
        decoded = deserialize_state(json.loads(json.dumps(serialize_state(state))))
        plan = np.zeros((3, 2), dtype=int)
        self.assertEqual(model.rollout(state, plan).cost, model.rollout(decoded, plan).cost)
        self.assertEqual(state.cohorts, decoded.cohorts)

    def test_medians_are_unconstrained_and_ignore_ineligible(self) -> None:
        events = [dict(eligible=True, metric=metric, style=style, value_seconds=value)
            for metric in ("startup", "headway") for style, value in (("calm", 2.), ("neutral", 3.), ("aggressive", 4.))]
        events.append(dict(eligible=False, metric="headway", style="calm", value_seconds=100.))
        result = fit_profiles(events)
        self.assertEqual(set(result["pooled"]["headway_seconds"].values()), {3.})
        self.assertEqual(result["behavior"]["headway_seconds"]["aggressive"], 4.)

    def test_missing_group_cannot_fallback(self) -> None:
        with self.assertRaises(ValueError):
            fit_profiles([dict(eligible=True, metric="headway", style="neutral", value_seconds=2.)])

    def test_classifier_retains_left_censored_and_nonqueued_events(self) -> None:
        with tempfile.TemporaryDirectory() as path:
            directory = Path(path)
            signals = [dict(time=time, states={"n": state}) for time, state in ((0., "G"), (.5, "r"), (1., "G"), (1.5, "G"), (2., "G"), (2.5, "G"))]
            queues = [dict(time=.5, vehicle="first", incoming="a"), dict(time=1., vehicle="next", incoming="a")]
            base = dict(type="behavior_calm", intersection="n", link_index=0, incoming="a", outgoing="b", signal_before="G", signal_after="G")
            crossings = [dict(base, vehicle=v, start=start, end=end) for v, start, end in (("left", 0., .5), ("first", 1., 1.5), ("next", 2., 2.5), ("unqueued", 2.5, 3.))]
            for file, rows in (("signals.jsonl", signals), ("queue_observations.jsonl", queues), ("crossings.jsonl", crossings)):
                (directory / file).write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
            result = classify_events(directory, 1631)
        self.assertEqual(len(result), 8)
        left = next(r for r in result if r["vehicle"] == "left" and r["metric"] == "startup")
        self.assertEqual(left["exclusion_reason"], "left_censored_initial_green")
        first = next(r for r in result if r["vehicle"] == "first" and r["metric"] == "startup")
        self.assertTrue(first["eligible"])
        headway = next(r for r in result if r["vehicle"] == "next" and r["metric"] == "headway")
        self.assertTrue(headway["eligible"])
        self.assertEqual(headway["value_seconds"], 1.)


if __name__ == "__main__":
    unittest.main()
