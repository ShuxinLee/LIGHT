"""Run the SAME independent source review under registered import environment."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SETTINGS = ROOT / "experiments/h32-pareto-asymmetric-ppo/settings_rollout_import_recovery1.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--review", required=True, action="store_true")
    parser.parse_args()
    recovery = json.loads(SETTINGS.read_text())
    os.environ.update(recovery["environment"])
    from scripts import review_h32_rollout_interface as original
    # The immutable original review reads the merged settings from registration.
    original.SETTINGS = SETTINGS
    original.review()
