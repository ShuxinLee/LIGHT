"""Recompute saved phase-CV scores without fitting or reading holdout data."""
import json
from pathlib import Path

p = Path(__file__).resolve().parents[1]/'outputs/behavior_signal_summary/dbh_h20_action_value/phase_relative_cv_v1'
d = json.loads((p/'decision.json').read_text())
rows = json.loads((p/'predictions.json').read_text())
checks = []
for seed in (831,832,833):
    for model in ('traffic','history'):
        r = [x for x in rows if x['seed']==seed and x['model']==model]
        assert len(r)==16
        mae = sum(abs(x['prediction']-x['target']) for x in r)/16
        regret = 0.
        for rank in (0,5,10,15):
            g = sorted([x for x in r if x['rank']==rank],key=lambda x:x['action'])
            assert len(g)==4
            best = min(g,key=lambda x:x['prediction'])
            regret += (best['target']-min(x['target'] for x in g))/4
        saved = next(f for f in d['folds'] if f['seed']==seed)[model]
        checks.append(abs(mae-saved['mae'])<1e-10 and abs(regret-saved['regret'])<1e-10)
result = dict(passed=all(checks),checks=checks,
    mae_improvement_percent=100*(d['traffic_mae']-d['history_mae'])/d['traffic_mae'])
(p/'independent_arithmetic_audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
assert result['passed']
