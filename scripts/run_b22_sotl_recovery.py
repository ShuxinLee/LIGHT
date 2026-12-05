"""Checkpoint-free SOTL adapter; no changes to its control rule."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_b22_baseline_smoke as batch
from agent.sotl import SOTLAgent
from common.registry import Registry


class CheckpointFreeSOTL(SOTLAgent):
    def load_model(self, e: int) -> None:
        """Rule-based controller has no checkpoint to load."""
        return None


Registry.mapping['model_mapping']['b22_sotl_checkpoint_free'] = CheckpointFreeSOTL
batch.METHODS = {'sotl': ('configs/tsc/sotl.yml', 'b22_sotl_checkpoint_free', False)}
batch.OUT = ROOT/'outputs/behavior_signal_summary/b22_baselines/sotl_recovery_v1'
batch.alias = lambda method: 'b22_sotl_recovery_v1'
batch.__file__ = __file__
if __name__ == '__main__':
    batch.main()
