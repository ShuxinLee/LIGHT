import unittest
from scripts.analyze_h25_prefix_prediction import prediction_gate


def rows(service_ratio=.94, queue_ratio=1.):
    return [dict(seed=seed, service_n=100, queue_n=120, owner_n=8,
        neutral_service_abs_error_sum=200., prefix_service_abs_error_sum=200. * service_ratio,
        neutral_queue_abs_error_sum=300., prefix_queue_abs_error_sum=300. * queue_ratio,
        neutral_service_mae=2., prefix_service_mae=2. * service_ratio) for seed in (1611, 1612)]


class PredictionGateTests(unittest.TestCase):
    def test_registered_prediction_pass_is_not_control_benefit(self):
        result = prediction_gate(rows(), True)
        self.assertTrue(result["passed"])
        self.assertFalse(result["control_benefit_established"])
        self.assertFalse(result["formal_validation_authorized"])

    def test_small_service_gain_fails(self):
        self.assertFalse(prediction_gate(rows(.99), True)["passed"])

    def test_queue_worsening_fails(self):
        self.assertFalse(prediction_gate(rows(.9, 1.01), True)["passed"])

    def test_one_seed_failure_not_hidden_by_average(self):
        r = rows(.8)
        r[1]["prefix_service_abs_error_sum"] = 220
        r[1]["prefix_service_mae"] = 2.2
        self.assertFalse(prediction_gate(r, True)["passed"])

    def test_engineering_or_coverage_failure_blocks(self):
        self.assertFalse(prediction_gate(rows(), False)["passed"])
        r = rows()
        r[1]["owner_n"] = 7
        self.assertFalse(prediction_gate(r, True)["passed"])


if __name__ == "__main__":
    unittest.main()
