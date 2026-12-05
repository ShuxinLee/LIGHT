"""Same independent checks; source generator correction and evidence retained."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SETTINGS = ROOT / "experiments/h32-pareto-asymmetric-ppo/settings_rollout_fixture_recovery2.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--review", required=True, action="store_true")
    parser.parse_args()
    cfg = json.loads(SETTINGS.read_text()); os.environ.update(cfg["environment"])
    from tests import test_h32_rollout_fixture_recovery2 as fixtures
    from scripts import review_h32_rollout_interface as original
    from scripts.check_h32_architecture import save_new
    original.SETTINGS = SETTINGS
    original.review()
    save_new(ROOT / cfg["output_root"] / "source_fixture_diagnostic.json", fixtures.DIAGNOSTICS)
