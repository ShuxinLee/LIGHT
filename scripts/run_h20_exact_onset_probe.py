"""Single registered exact-onset replay; preserves all preceding outputs."""
from pathlib import Path
import sys
import os
import json
import shutil
import subprocess
import time
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_h20_measurement_pilot as pilot
OUT = ROOT / 'outputs/behavior_signal_summary/dbh_h20_startup/exact_onset_probe_v1'
PREFIX = 'exact_onset_probe_v1_seed321'
TARGET = ROOT / 'data/output_data/tsc/sumo_safety_s4_shared_ppo_lc/changsha4x4_safety_s4_seed321' / PREFIX

def main() -> None:
    os.chdir(ROOT)
    pilot.OUT, pilot.PREFIX, pilot.TARGET = OUT, PREFIX, TARGET
    if '--child' in sys.argv:
        from utils.behavior.exact_startup import ExactStartupCollector
        import utils.behavior.service_events as module
        module.ServiceEventCollector = ExactStartupCollector
        pilot.child()
        return
    from scripts import run_dbh_safety_s4 as safety
    if TARGET.exists():
        raise FileExistsError('Existing target preserved')
    OUT.mkdir(parents=True, exist_ok=False)
    manifest = safety.checkpoint_manifest(321)
    paths = [Path(__file__), ROOT / 'scripts/run_h20_measurement_pilot.py',
        ROOT / 'utils/behavior/exact_startup.py', ROOT / 'utils/behavior/startup_collector.py',
        ROOT / 'utils/behavior/startup_events.py', ROOT / 'utils/behavior/service_events.py',
        ROOT / 'world/world_sumo.py', ROOT / 'experiments/h20-service-dynamics/protocol_exact_onset_probe_v1.md',
        ROOT / 'configs/sim/changsha4x4_safety_s4_seed321.cfg',
        ROOT / 'data/sumo/changsha4x4/heterogeneity_scenarios/spatially_heterogeneous.rou.xml']
    hashes = {str(p.relative_to(ROOT)): pilot.digest(p) for p in paths}
    (TARGET / 'model').mkdir(parents=True)
    for name in manifest:
        shutil.copy2(safety.source_model_dir(321) / name, TARGET / 'model' / name)
    pilot.save('registration.json', dict(hashes=hashes, checkpoints=manifest, seed=321, training=False))
    pilot.save('status.json', dict(status='RUNNING', pid=os.getpid()))
    start = time.monotonic()
    try:
        env = dict(os.environ, SUMO_HOME='/usr/share/sumo')
        with (OUT / 'evaluation.log').open('x') as log:
            subprocess.run([sys.executable, '-u', str(Path(__file__)), '--child'], env=env,
                           stdout=log, stderr=subprocess.STDOUT, timeout=1800, check=True)
        safety.target_output = lambda seed: TARGET
        report = safety.analyze(321, (OUT / 'evaluation.log').read_text())
        old = json.loads((safety.OUTPUT / 'seed321_safety_result.json').read_text())
        crossings = {(r['vehicle'], r['incoming_lane'], r['interval_end']): r for r in
                     map(json.loads, (OUT / 'crossings.jsonl').read_text().splitlines())}
        counts = Counter()
        for r in map(json.loads, (OUT / 'startup_events.jsonl').read_text().splitlines()):
            counts['records'] += 1
            onset = r['exact_green_onset']
            assert r['green_onset_interval'] == [onset, onset]
            assert r['pre_onset_feature_time'] <= onset
            assert r['executed_action_id'] in (0, 1, 2, 3)
            if r['event']:
                c = crossings[(r['vehicle'], r['incoming_lane'], r['observation_end'])]
                assert r['latency_interval'] == [max(0., c['interval_start'] - onset), c['interval_end'] - onset]
                if r['initially_queued']:
                    counts['queued_events'] += 1
                    counts['positive_lower_queued_events'] += r['latency_interval'][0] > 0
            elif not r['empty_at_onset'] and r['initially_queued']:
                counts['positive_exposure_censors'] += r['observation_end'] > onset
        report.update(label_audit='PASS', counts=dict(counts),
            hashes_unchanged=all(pilot.digest(ROOT / p) == h for p, h in hashes.items()),
            noninterference=report['final_metric_line'] == old['final_metric_line'],
            elapsed_seconds=time.monotonic() - start, control_effect='UNTESTED')
        report['probe_pass'] = bool(report['gate_pass'] and report['hashes_unchanged'] and report['noninterference'] and counts['records'] > 100)
        pilot.save('decision.json', report)
        pilot.save('status.json', dict(status='COMPLETED', probe_pass=report['probe_pass']))
        print(json.dumps({k: report[k] for k in ('probe_pass','counts','noninterference','elapsed_seconds')}, indent=2))
    except Exception as error:
        pilot.save('status.json', dict(status='FAILED', error=repr(error)))
        raise

if __name__ == '__main__':
    main()
