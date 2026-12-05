"""Versioned settings/helper selection; independent signed arithmetic unchanged."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import scripts.audit_h31_signed_returns as independent
from utils.traffic.h31_signed_returns_recovery1 import guarded_signed_actor_step_recovery1


if __name__ == '__main__':
    independent.SETTINGS = ROOT / 'experiments/h31-reference-constrained-variational/settings_signed_returns_import_recovery2.json'
    independent.guarded_signed_actor_step = guarded_signed_actor_step_recovery1
    independent.main()
