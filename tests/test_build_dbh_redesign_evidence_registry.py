from __future__ import annotations

import unittest
from collections import Counter

from scripts.build_dbh_redesign_evidence_registry import (
    CANDIDATES,
    classify_candidate,
    select_current_evidence,
)


def screening(passed: bool) -> dict[str, str]:
    return {"screening_gate_pass": str(passed)}


def confirmation(
    success: bool,
    queue: float,
    wins: int,
    guardrails: bool = True,
) -> dict[str, str]:
    return {
        "confirmation_success": str(success),
        "queue_improvement_mean_percent": str(queue),
        "queue_seed_wins": str(wins),
        "complete_three_seed_evidence": "True",
        "guardrails_pass": str(guardrails),
    }


class EvidenceRegistryTests(unittest.TestCase):
    def test_h7_screening_evidence_is_registered(self) -> None:
        h7 = [spec for spec in CANDIDATES if spec.hypothesis_id == "H7"]
        self.assertEqual(len(h7), 1)
        self.assertEqual(h7[0].candidate_method, "Shared-DBH-LogitResidual-PPO")
        self.assertEqual(h7[0].screening_seeds, "131/132/133")

    def test_h8_screening_evidence_is_registered(self) -> None:
        h8 = [spec for spec in CANDIDATES if spec.hypothesis_id == "H8"]
        self.assertEqual(len(h8), 1)
        self.assertEqual(h8[0].candidate_method, "Shared-DBH-Critic-FiLM-PPO")
        self.assertEqual(h8[0].screening_seeds, "151/152/153")

    def test_h9_screening_evidence_is_registered(self) -> None:
        h9 = [spec for spec in CANDIDATES if spec.hypothesis_id == "H9"]
        self.assertEqual(len(h9), 1)
        self.assertEqual(h9[0].candidate_method, "Shared-DBH-OnlineVType-FiLM-PPO")
        self.assertEqual(h9[0].screening_seeds, "171/172/173")

    def test_h10_screening_evidence_is_registered(self) -> None:
        h10 = [spec for spec in CANDIDATES if spec.hypothesis_id == "H10"]
        self.assertEqual(len(h10), 1)
        self.assertEqual(h10[0].candidate_method, "Shared-PressureResidual-PPO")
        self.assertEqual(h10[0].screening_seeds, "191/192/193")

    def test_h11_screening_evidence_is_registered(self) -> None:
        h11 = [spec for spec in CANDIDATES if spec.hypothesis_id == "H11"]
        self.assertEqual(len(h11), 1)
        self.assertEqual(h11[0].candidate_method, "Shared-TemporalDelta-PPO")
        self.assertEqual(h11[0].screening_seeds, "211/212/213")

    def test_h12_screening_evidence_is_registered(self) -> None:
        h12 = [spec for spec in CANDIDATES if spec.hypothesis_id == "H12"]
        self.assertEqual(len(h12), 1)
        self.assertEqual(h12[0].candidate_method, "Shared-CentralizedCritic-PPO")
        self.assertEqual(h12[0].screening_seeds, "231/232/233")
        self.assertEqual(h12[0].confirmation_seeds, "241/242/243")

    def test_h13_screening_evidence_is_registered(self) -> None:
        h13 = [spec for spec in CANDIDATES if spec.hypothesis_id == "H13"]
        self.assertEqual(len(h13), 1)
        self.assertEqual(h13[0].candidate_method, "Shared-LocalNeighbor-PPO")
        self.assertEqual(h13[0].screening_seeds, "251/252/253")
        self.assertEqual(h13[0].confirmation_seeds, "261/262/263")

    def test_h14_screening_evidence_is_registered(self) -> None:
        h14 = [spec for spec in CANDIDATES if spec.hypothesis_id == "H14"]
        self.assertEqual(len(h14), 1)
        self.assertEqual(h14[0].candidate_method, "Shared-Recurrent-PPO")
        self.assertEqual(h14[0].screening_seeds, "271/272/273")
        self.assertEqual(h14[0].confirmation_seeds, "281/282/283")

    def test_h15_screening_evidence_is_registered(self) -> None:
        h15 = [spec for spec in CANDIDATES if spec.hypothesis_id == "H15"]
        self.assertEqual(len(h15), 1)
        self.assertEqual(h15[0].candidate_method, "Shared-PPO-LocalAdapters")
        self.assertEqual(h15[0].screening_seeds, "291/292/293")
        self.assertEqual(h15[0].confirmation_seeds, "301/302/303")

    def test_h16_screening_evidence_is_registered(self) -> None:
        h16 = [spec for spec in CANDIDATES if spec.hypothesis_id == "H16"]
        self.assertEqual(len(h16), 1)
        self.assertEqual(h16[0].candidate_method, "Shared-PPO-LocalCriticHeads")
        self.assertEqual(h16[0].screening_seeds, "311/312/313")
        self.assertEqual(h16[0].confirmation_seeds, "321/322/323")

    def test_h17_frozen_protocol_is_registered(self) -> None:
        h17 = [spec for spec in CANDIDATES if spec.hypothesis_id == "H17"]
        self.assertEqual(len(h17), 1)
        self.assertEqual(h17[0].candidate_method, "Shared-PhaseBehaviorResidual-PPO")
        self.assertEqual(h17[0].screening_seeds, "331/332/333")
        self.assertEqual(h17[0].confirmation_seeds, "341/342/343")

    def test_rejects_failed_screen_without_confirmation(self) -> None:
        tier, disposition = classify_candidate(screening(False), None, Counter())
        self.assertEqual(tier, "SCREENING_ONLY")
        self.assertEqual(disposition, "REJECTED_AT_SCREENING")

    def test_marks_live_confirmation_without_using_partial_metrics(self) -> None:
        tier, disposition = classify_candidate(
            screening(True), None, Counter({"RUNNING": 2, "PENDING": 4})
        )
        self.assertEqual(tier, "INDEPENDENT_CONFIRMATION_PENDING")
        self.assertEqual(disposition, "CONFIRMATION_RUNNING")

    def test_small_replicated_gain_is_not_confirmed_success(self) -> None:
        rows = [
            {
                "candidate_method": "Shared-PPO-LC",
                "hypothesis_id": "H4",
                "validated_success_eligible": False,
                "directional_evidence_retained": True,
                "confirmation_queue_improvement_mean_percent": 1.336,
                "protocol_disposition": "REJECTED_AT_CONFIRMATION",
            }
        ]
        selected = select_current_evidence(rows)
        self.assertIsNone(selected["leading_confirmed_success"])
        self.assertEqual(
            selected["strongest_confirmed_directional"]["hypothesis_id"], "H4"
        )

    def test_confirmed_success_outranks_screening_peak(self) -> None:
        rows = [
            {
                "candidate_method": "ScreeningPeak",
                "hypothesis_id": "HX",
                "validated_success_eligible": False,
                "directional_evidence_retained": False,
                "confirmation_queue_improvement_mean_percent": "",
                "protocol_disposition": "REJECTED_AT_SCREENING",
            },
            {
                "candidate_method": "Confirmed",
                "hypothesis_id": "HY",
                "validated_success_eligible": True,
                "directional_evidence_retained": True,
                "confirmation_queue_improvement_mean_percent": 10.5,
                "protocol_disposition": "CONFIRMED_SUCCESS",
            },
        ]
        selected = select_current_evidence(rows)
        self.assertEqual(
            selected["leading_confirmed_success"]["candidate_method"], "Confirmed"
        )


if __name__ == "__main__":
    unittest.main()
