"""One registered configuration-consistency recovery, preserving v1."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_h20_single_phase_probe as probe
import utils.logger as logger

original = logger.modify_config_file

def frozen_modify(path: str, config: dict) -> dict:
    config['world']['seed'] = 811
    config['world']['freeze_sim_config'] = True
    return original(path, config)

logger.modify_config_file = frozen_modify
probe.OUT = ROOT/'outputs/behavior_signal_summary/dbh_h20_single_phase_probe/recovery_v3'
probe.NAME = 'changsha4x4_h20_phase_recovery3_seed811'
probe.BASE = ROOT/'data/output_data/tsc/sumo_safety_s4_shared_ppo_lc'/probe.NAME
probe.__file__ = __file__
original_digest = probe.pilot.digest

def digest_with_recovery(path: Path) -> str:
    # Registration includes the exact adapter, source runner and recovery contract.
    if Path(path) == Path(__file__):
        import hashlib
        return hashlib.sha256(b''.join(p.read_bytes() for p in (
            Path(__file__), ROOT/'scripts/run_h20_single_phase_probe.py',
            ROOT/'experiments/h20-service-dynamics/recovery_single_phase_v2.md'))).hexdigest()
    return original_digest(path)

probe.pilot.digest = digest_with_recovery
if __name__ == '__main__':
    probe.main()
