"""Training-only matrix and information-schema audit; zero model fitting."""
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.behavior.action_value_interactions import build_action_design


def main() -> None:
    root = ROOT/'outputs/behavior_signal_summary/dbh_h20_action_value'
    records = []
    for seed in (831,832,833):
        data = json.loads((root/'pilot_v2'/str(seed)/'capture_pre_action.json').read_text())
        records.extend(item['record'] for item in data.values())
    result = dict(training_states=len(records), fits=0, new_simulations=0,
                  scope='training only; no holdout read', matrices={})
    for name, enabled in [('traffic',False),('history',True)]:
        x = np.array([build_action_design(r,a,enabled) for r in records for a in range(4)])
        rank = int(np.linalg.matrix_rank(x))
        result['matrices'][name] = dict(rows=len(x), columns=x.shape[1], rank=rank,
            nullity=x.shape[1]-rank, nonzero_columns=int(np.count_nonzero(np.any(x != 0,axis=0))))
    result['history_ranges'] = {k:[min(r['history'][k] for r in records),max(r['history'][k] for r in records)]
        for k in ('accel_mean','accel_std','deceleration_share','available_fraction','sample_count','span')}
    result['record_phase_history_present'] = any('phase_history' in r for r in records)
    result['stored_history_sample_widths'] = sorted({len(s) for r in records for s in r['history_samples']})
    out = root/'training_identifiability_audit.json'
    out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
