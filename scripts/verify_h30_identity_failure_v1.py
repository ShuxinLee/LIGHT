"""Separate read-only verifier of preserved H30B incomplete replay records."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Iterable
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'outputs/behavior_signal_summary/dbh_h30/identity_replay_v1'
OUT = BASE / 'failure_closure_v1'


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open('rb') as handle:
        for data in iter(lambda: handle.read(1024 * 1024), b''):
            value.update(data)
    return value.hexdigest()


def first_difference(a: Any, b: Any, path: str = '$', eps: float = 1e-6) -> str | None:
    if type(a) != type(b):
        return path + ':type'
    if isinstance(a, dict):
        if a.keys() != b.keys():
            return path + ':keys'
        for key in sorted(a):
            error = first_difference(a[key], b[key], path + '.' + key, eps)
            if error:
                return error
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return path + ':length'
        for i, (left, right) in enumerate(zip(a, b)):
            error = first_difference(left, right, f'{path}[{i}]', eps)
            if error:
                return error
        return None
    if isinstance(a, float):
        tolerance = 0. if path.endswith('.time') or 'elapsed' in path or 'phase_time' in path else eps
        return None if math.isfinite(a) and math.isfinite(b) and abs(a-b) <= tolerance else path + ':numeric'
    return None if a == b else path + ':value'


def reconstruct(row: dict[str, Any]) -> tuple[float, float, list[float], float]:
    node_q, node_d, largest = [], [], 0.
    for value in row['nodes'].values():
        stopped = 0
        road_means = []
        for road in value['roads']:
            losses = []
            for lane in road:
                data = row['lanes'][lane]
                count = sum(speed < .1 for speed in data['speeds'])
                largest = max(largest, abs(count-data['halting']))
                stopped += count
                losses.append(1 - math.fsum(data['speeds']) / len(data['speeds']) / data['limit'] if data['speeds'] else 0.)
            road_means.append(math.fsum(losses) / len(losses))
        delay = math.fsum(road_means) / len(road_means)
        largest = max(largest, abs(stopped-value['queue']), abs(delay-value['delay']))
        node_q.append(stopped); node_d.append(delay)
    queue, delay = math.fsum(node_q) / len(node_q), math.fsum(node_d) / len(node_d)
    rewards = []
    for value in row['reward_raw']:
        q = math.fsum(math.fsum(road) / len(road) for road in value['incoming_detector_queue']) / len(value['incoming_detector_queue'])
        p = math.fsum(value['incoming_counts']) - math.fsum(value['outgoing_counts'])
        denom = max(1, len(value['incoming_counts']) + len(value['outgoing_counts']))
        reward = float(np.float32(max(-200., min(200., -q-abs(p)/denom))))
        largest = max(largest, abs(reward-value['actual_reward']))
        rewards.append(reward)
    return queue, delay, rewards, max(largest, abs(queue-row['queue']), abs(delay-row['delay']))


def verify_rows(rows: Iterable[dict[str, Any]], static: dict[str, Any]) -> dict[str, Any]:
    compact, counts, safety, check = {}, Counter(), [], {}
    metric_error = 0.
    for row in rows:
        key = row['window'], row['branch'], row['interval_tick']
        check['unique:' + str(key)] = key not in compact
        counts[row['branch']] += 1
        q, d, reward, err = reconstruct(row)
        metric_error = max(metric_error, err)
        check['clock:' + str(key)] = row['time'] == row['engine']['time'] == key[0] * 10. + (key[2]+1)*.5
        check['cache_digest:' + str(key)] = hashlib.sha256(json.dumps(row['caches'], sort_keys=True, allow_nan=False).encode()).hexdigest() == row['cache_hash']
        check['route_type:' + str(key)] = all(static.get(v) == (r['route'], r['type']) for v,r in row['engine']['vehicles'].items())
        if row['engine']['collision'] or row['engine']['teleport'] or row['route_type_errors']:
            safety.append({'window': key[0], 'branch': key[1], 'tick': key[2], 'time': row['time'],
                           'colliding_vehicle_ids': row['engine']['collision'],
                           'teleport_start_ids': row['engine']['teleport'], 'route_type_errors': row['route_type_errors']})
        compact[key] = {'engine': row['engine'], 'rebuilt': {'queue': q, 'delay': d, 'rewards': reward},
                        **{f:row[f] for f in ('actions','python_rng_hash','numpy_rng_hash','cache_hash')}}
    failures = []
    examples = []
    for window in range(30):
        for left,right in (('source','replay_a'),('source','replay_b'),('replay_a','replay_b')):
            for tick in range(20):
                a,b = compact.get((window,left,tick)), compact.get((window,right,tick))
                if a is None or b is None:
                    continue
                for field in ('engine','rebuilt','actions','python_rng_hash','numpy_rng_hash','cache_hash'):
                    error = first_difference(a[field],b[field])
                    if error:
                        failures.append((window,tick,left,right,field,error))
                        if field == 'engine' and len(examples) < 4:
                            common = sorted(set(a['engine']['vehicles']) & set(b['engine']['vehicles']))
                            for v in common:
                                va,vb = a['engine']['vehicles'][v],b['engine']['vehicles'][v]
                                if abs(va['acceleration']-vb['acceleration']) > 1e-6:
                                    examples.append({'window':window,'tick':tick,'pair':[left,right], 'vehicle':v,
                                        'acceleration_left':va['acceleration'],'acceleration_right':vb['acceleration'],
                                        'speed_left':va['speed'],'speed_right':vb['speed']})
                                    break
    return {'checks':check,'counts':dict(counts),'safety':safety,'pair_failures':failures,
            'examples':examples,'metric_error':metric_error,'compact':compact}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=False)
    started=time.monotonic()
    files=[Path(__file__), ROOT/'tests/test_h30_failure_closure.py',
           ROOT/'experiments/h30-reference-pareto-dynamics/protocol_failure_closure_v1.md']
    frozen={str(p.relative_to(ROOT)):digest(p) for p in files}
    original=BASE/'independent_audit.json'
    manifest={'registered_utc':datetime.now(timezone.utc).isoformat(), 'read_only':True,
              'hashes':frozen,'original_audit_sha256':digest(original), 'new_simulation_authorized':False}
    (OUT/'registration.json').write_text(json.dumps(manifest,indent=2))
    tests=subprocess.run([sys.executable,'-m','unittest','tests.test_h30_failure_closure','-v'],
                         cwd=ROOT,capture_output=True,text=True,timeout=120)
    (OUT/'software_tests.log').write_text(tests.stdout+tests.stderr)
    if tests.returncode:
        raise RuntimeError('readonly verifier fixtures failed')
    reg=json.loads((BASE/'registration.json').read_text())
    audit=json.loads(original.read_text())
    cfg=reg['settings']
    checks={}
    for path,h in reg['hashes'].items():
        checks['original_hash:'+path]=digest(ROOT/path)==h
    for path,h in reg['library_hashes'].items():
        checks['library_hash:'+path]=digest(Path(path))==h
    for key in ('protected_registration','h30a_registration'):
        prior=json.loads((ROOT/cfg[key]).read_text())
        for path,h in {**prior['hashes'],**prior.get('library_hashes',{})}.items():
            checks['protected_hash:'+path]=digest(ROOT/path)==h
    sync=json.loads((BASE/'output_sync_manifest.json').read_text())
    for entry in sync['files']:
        checks['sync_hash:'+entry['path']]=digest(BASE/'runtime_copy'/entry['path'])==entry['runtime_sha256']==entry['copy_sha256']
    static={v.attrib['id']:(v.find('route').attrib['edges'].split(),v.attrib['type'])
            for v in ET.parse(ROOT/cfg['route_file']).getroot().findall('vehicle')}
    with gzip.open(BASE/'runtime_copy/ticks.jsonl.gz','rt') as stream:
        review=verify_rows((json.loads(line) for line in stream),static)
    checks.update(review['checks'])
    checks['metric_arithmetic']=review['metric_error']<=1e-6
    checks['counts_reproduce_preserved_decision']=sum(review['counts'].values())==audit['actual_simulated_ticks']==732
    checks['source_has_complete_600ticks']=review['counts'].get('source')==600
    checks['partial_replay_counts_retained']=review['counts'].get('replay_a')==72 and review['counts'].get('replay_b')==60
    checks['first_safety_failure_retained']=review['safety']==[{'window':3,'branch':'replay_a','tick':11,'time':36.,
        'colliding_vehicle_ids':['2.0','2.2'],'teleport_start_ids':['2.2'],'route_type_errors':[]}]
    checks['source_necessary_safety_zero']=not any(r['branch']=='source' for r in review['safety'])
    recorded={(r['window'],r['tick'],*r['pair'],r['scope'],r['mismatch']) for r in audit['mismatches'] if 'tick' in r}
    checks['all_pair_mismatches_independently_rebuilt']=recorded==set(review['pair_failures'])
    checks['not_exact_replay_even_with_rng_present']=len(recorded)>0 and audit['checks']['all_snapshot_rng_present']
    checks['original_pass_fail_counts_exact']=sum(audit['checks'].values())==audit['checks_passed'] and sum(not x for x in audit['checks'].values())==audit['checks_failed']
    receipts=[json.loads(line) for line in (BASE/'runtime_copy/intervals.jsonl').read_text().splitlines()]
    checks['36complete_receipts_preserved']=len(receipts)==audit['complete_intervals']==36
    for row in receipts:
        entries=[review['compact'][row['window'],row['branch'],i]['rebuilt'] for i in range(20)]
        means=[math.fsum(r['rewards'][j] for r in entries)/20 for j in range(16)]
        checks['interval_reward:'+str((row['window'],row['branch']))]=max(abs(a-b) for a,b in zip(means,row['node_reward_20tick_mean']))<=1e-6
        checks['interval_metric:'+str((row['window'],row['branch']))]=abs(math.fsum(r['queue'] for r in entries)/20-row['queue_20tick_mean'])<=1e-6 and abs(math.fsum(r['delay'] for r in entries)/20-row['delay_20tick_mean'])<=1e-6
    for path,h in frozen.items():
        checks['new_hash:'+path]=digest(ROOT/path)==h
    checks['original_audit_preserved']=digest(original)==manifest['original_audit_sha256']
    checks['original_failed_gate_not_overridden']=audit['status']=='ENGINEERING_INCOMPLETE' and audit['next_stage_authorized'] is False
    result={'status':'VERIFIED_NEGATIVE_ENGINEERING_CLOSURE' if all(checks.values()) else 'VERIFICATION_FAILURE_REQUIRES_READONLY_INVESTIGATION',
        'checks_passed':sum(checks.values()),'checks_failed':sum(not v for v in checks.values()),'checks':checks,
        'finished_utc':datetime.now(timezone.utc).isoformat(),'wall_seconds':time.monotonic()-started,
        'all_seeds':[30100],'branches':review['counts'],'observed_safety':review['safety'],
        'matched_tick_pair_mismatch_count':len(recorded),'first_numeric_examples':review['examples'],
        'maximum_independent_metric_error':review['metric_error'], 'original_engineering_pass':False,
        'predictive_or_control_efficacy_tested':False,'new_simulation_started':False,
        'specific_internal_serialization_cause':'UNKNOWN','next_predictive_stage_authorized':False,
        'same_automation_should_remain_paused':True}
    (OUT/'closure_verification.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    brief={k:v for k,v in result.items() if k!='checks'}
    report='# H30B bounded stop: replay mechanism not identified\n\n'+json.dumps(brief,indent=2)+'\n\n'
    report+='The uninterrupted reference source completed300s without recorded collision/teleport. Restored reference branches diverged and triggered safety failure; only732of1800ticks and36of90intervals are complete. This is an engineering replay limitation, not a measured style-module or control failure. RNG XMLpresence and Python cache restoration did not establish physical identity. The particular SUMO subsystem responsible is UNKNOWN.\n\n'
    report+='All original files, seeds, incomplete windows, tracebacks and audits are preserved. No H30 fit/heldout/action/control/formal was run. Paired offline response labels are unusable under this registered mechanism. No unpaired replacement, gate relaxation or batch retry is authorized. Existing dbh is paused by the registered stop rule. Final dual10%, global optimality and publication readiness remain unestablished.\n'
    (OUT/'negative_evidence_stop_report.md').write_text(report)
    print(json.dumps(brief,sort_keys=True))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__=='__main__':
    main()
