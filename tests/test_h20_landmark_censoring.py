"""Independent edge cases for the prospective service target."""
import io
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from utils.behavior.service_landmarks import ServiceLandmarkCollector


class CensorTests(unittest.TestCase):
    def collector(self, state="G", lane="in", present=True, teleport=False):
        obj = ServiceLandmarkCollector.__new__(ServiceLandmarkCollector)
        obj.risks = io.StringIO()
        obj.risk_counts = {}
        obj.pending = {"v": {"incoming_lane": "in", "intersection": "j", "signal_before": "G", "start": 0., "at_risk_steps": 0}}
        obj.links = {"in": {"destinations": {":j"}}}
        obj.world = SimpleNamespace(eng=SimpleNamespace(
            simulation=SimpleNamespace(getTime=lambda: .5, getStartingTeleportIDList=lambda: ["v"] if teleport else [], getCollidingVehiclesIDList=lambda: []),
            vehicle=SimpleNamespace(getIDList=lambda: ["v"] if present else [], getLaneID=lambda v: lane),
            trafficlight=SimpleNamespace(getRedYellowGreenState=lambda j: state)))
        return obj

    @patch("utils.behavior.service_events.ServiceEventCollector.after_step")
    def test_red_change_censors_before_ambiguous_interval(self, mocked):
        obj = self.collector(state="y", lane=":j")
        obj.after_step()
        row = json.loads(obj.risks.getvalue())
        self.assertFalse(row["event"])
        self.assertEqual(row["at_risk_steps"], 0)

    @patch("utils.behavior.service_events.ServiceEventCollector.after_step")
    def test_positive_interval_record(self, mocked):
        obj = self.collector(lane=":j")
        obj.after_step()
        row = json.loads(obj.risks.getvalue())
        self.assertTrue(row["event"])
        self.assertEqual(row["at_risk_steps"], 1)

    @patch("utils.behavior.service_events.ServiceEventCollector.after_step")
    def test_unserved_vehicle_remains_at_risk(self, mocked):
        obj = self.collector()
        obj.after_step()
        self.assertEqual(obj.pending["v"]["at_risk_steps"], 1)
        self.assertEqual(obj.risks.getvalue(), "")

    @patch("utils.behavior.service_events.ServiceEventCollector.after_step")
    def test_teleport_never_becomes_event(self, mocked):
        obj = self.collector(lane=":j", teleport=True)
        obj.after_step()
        row = json.loads(obj.risks.getvalue())
        self.assertFalse(row["event"])
        self.assertEqual(row["termination"], "physical_event_censor")


if __name__ == "__main__":
    unittest.main()
