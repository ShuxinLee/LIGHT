"""New prediction schema; preserves the frozen measurement-smoke collector."""
from __future__ import annotations
from utils.behavior.startup_collector import StartupCollector


class StartupPredictionCollector(StartupCollector):
    def snapshot(self, features: bool) -> dict:
        result = super().snapshot(features)
        if features:
            for row in result.values():
                if row["front"] is not None:
                    values = [a for _, a in self.history[row["front"]]]
                    row["features"]["history_deceleration_fraction"] = sum(a < -.5 for a in values) / len(values)
        return result
