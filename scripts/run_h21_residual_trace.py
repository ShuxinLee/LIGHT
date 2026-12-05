"""Fresh capture-only trajectories for the single registered residual candidate."""
import hashlib
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_h21_live_trace as trace

base = trace.base
base.OUT = ROOT/'outputs/behavior_signal_summary/dbh_h21/residual_trace_v1'
base.SEEDS = (907, 908, 909)
base.name = lambda seed: f'changsha4x4_h21_residual_seed{seed}'
base.__file__ = __file__
original_digest = base.digest


def digest(path: Path) -> str:
    if path.resolve() == Path(__file__).resolve():
        return hashlib.sha256(b''.join(p.read_bytes() for p in (
            path, ROOT/'scripts/run_h21_live_trace.py', ROOT/'scripts/run_h20_multi_actions.py',
            ROOT/'experiments/h21-network-service-control/protocol_residual_v1.md'))).hexdigest().upper()
    return original_digest(path)


base.digest = digest
if __name__ == '__main__':
    base.main()
