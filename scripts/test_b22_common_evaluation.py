import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.read_only_metrics import CommonMetricAccumulator, intersection_metrics


class CommonEvaluationTests(unittest.TestCase):
    def test_unequal_road_sizes(self) -> None:
        result = intersection_metrics([["a"], ["b", "c"]],
                                      {"a": 1, "b": 2, "c": 3},
                                      {"a": 0.9, "b": 0.1, "c": 0.1})
        self.assertEqual(result["queue"], 6)
        self.assertAlmostEqual(result["delay"], 0.5)
        self.assertNotAlmostEqual(result["delay"], 1.1 / 3)

    def test_missing_data_fails(self) -> None:
        with self.assertRaises(KeyError):
            intersection_metrics([["a"]], {}, {"a": 0})

    def test_duplicate_fails(self) -> None:
        with self.assertRaises(ValueError):
            intersection_metrics([["a"], ["a"]], {"a": 0}, {"a": 0})

    def test_nan_fails(self) -> None:
        with self.assertRaises(ValueError):
            intersection_metrics([["a"]], {"a": 0}, {"a": float("nan")})

    def test_empty_fails(self) -> None:
        with self.assertRaises(ValueError):
            intersection_metrics([], {}, {})

    def test_accumulator_averages_intersections_and_time(self) -> None:
        class Intersection:
            def __init__(self, name: str, lane: str) -> None:
                self.id = name
                self.in_roads = [name]
                self.road_lane_mapping = {name: [lane]}

        class World:
            intersections = [Intersection("i1", "a"), Intersection("i2", "b")]
            values = {"lane_waiting_count": {"a": 2, "b": 4},
                      "lane_delay": {"a": 0.2, "b": 0.4}}
            def get_info(self, key: str):
                return self.values[key]

        accumulator = CommonMetricAccumulator(World())
        accumulator.update()
        result = accumulator.result()
        self.assertEqual(result["decisions"], 1)
        self.assertAlmostEqual(result["queue"], 3.0)
        self.assertAlmostEqual(result["delay"], 0.3)


if __name__ == "__main__":
    unittest.main()
