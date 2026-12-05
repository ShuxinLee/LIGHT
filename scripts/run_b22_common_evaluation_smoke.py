"""Live validation of agent-independent B22 metrics; no efficacy ranking."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.sotl import SOTLAgent
from common.read_only_metrics import CommonMetricAccumulator
from common.registry import Registry
from common.metrics import Metrics
from scripts import run_b22_baseline_smoke as batch

OUT = ROOT / "outputs/behavior_signal_summary/b22_baselines/common_evaluation_v1"
PROTOCOL = ROOT / "experiments/b22-baseline-selection/protocol_common_evaluation_v1.md"


class CheckpointFreeSOTL(SOTLAgent):
    def load_model(self, e: int) -> None:
        return None


Registry.mapping["model_mapping"]["b22_sotl_common_eval_source"] = CheckpointFreeSOTL
batch.METHODS = dict(batch.METHODS)
batch.METHODS["sotl"] = ("configs/tsc/sotl.yml", "b22_sotl_common_eval_source", False)
batch.OUT = OUT
batch.alias = lambda method: f"b22_{method}_common_eval_v1"
batch.__file__ = __file__


def install_metric_adapter(instances: list[Metrics]) -> None:
    original_init = Metrics.__init__
    original_clear = Metrics.clear
    original_update = Metrics.update

    def adapted_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.b22_common = CommonMetricAccumulator(self.world)
        instances.append(self)

    def adapted_clear(self):
        original_clear(self)
        self.b22_common.clear()

    def adapted_update(self, rewards=None):
        original_update(self, rewards)
        self.b22_common.update()

    Metrics.__init__ = adapted_init
    Metrics.clear = adapted_clear
    Metrics.update = adapted_update


def child(method: str) -> None:
    instances: list[Metrics] = []
    install_metric_adapter(instances)
    batch.child(method)
    if len(instances) != 1:
        raise RuntimeError(f"Expected one Metrics instance, found {len(instances)}")
    metric = instances[0]
    common = metric.b22_common.result()
    runtime_path = OUT / method / "runtime.json"
    runtime = json.loads(runtime_path.read_text())
    runtime["common_evaluation"] = common
    runtime["native_evaluation"] = {
        "queue": float(metric.queue()),
        "delay": float(metric.delay()),
        "travel_time": float(metric.real_average_travel_time()),
        "throughput": int(metric.throughput()),
    }
    batch.save(runtime_path, runtime)


def prepare() -> dict[str, str]:
    hashes = batch.prepare()
    for path in (
        PROTOCOL,
        ROOT / "common/read_only_metrics.py",
        ROOT / "scripts/test_b22_common_evaluation.py",
        Path(__file__),
    ):
        hashes[str(path.relative_to(ROOT))] = batch.digest(path)
    registration_path = OUT / "registration.json"
    registration = json.loads(registration_path.read_text())
    registration.update(
        hashes=hashes,
        purpose="agent-independent metric validation; ranking prohibited",
        expected_final_decisions=60,
        expected_intersection_samples=960,
        protocol=str(PROTOCOL.relative_to(ROOT)),
    )
    batch.save(registration_path, registration)
    return hashes


def audit(method: str, execution: dict) -> dict:
    runtime = json.loads((OUT / method / "runtime.json").read_text())
    common = runtime["common_evaluation"]
    native = runtime["native_evaluation"]
    learned = bool(batch.METHODS[method][2])
    queue_difference = abs(common["queue"] - native["queue"])
    delay_difference = abs(common["delay"] - native["delay"])
    checks = {
        "process_completed": execution.get("checks", {}).get("exit_ok", False),
        "decisions": common["decisions"] == 60,
        "intersection_samples": common["intersection_samples"] == 960,
        "finite": all(math.isfinite(float(common[key])) for key in ("queue", "delay")),
        "queue_matches_native": queue_difference < 1e-5,
        "learned_delay_matches_native": (delay_difference < 1e-5) if learned else True,
        "inputs_unchanged": execution.get("checks", {}).get("unchanged", False),
        "phase_shape": execution.get("checks", {}).get("phase_shape", False),
        "final_metric": execution.get("checks", {}).get("final_metric", False),
    }
    return {
        "method": method,
        "learned": learned,
        "passed": all(checks.values()),
        "checks": checks,
        "common": {key: common[key] for key in ("queue", "delay", "decisions", "intersection_samples")},
        "native": native,
        "queue_absolute_difference": queue_difference,
        "delay_absolute_difference": delay_difference,
        "rule_delay_mismatch_expected": (not learned) and delay_difference >= 1e-5,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--child", choices=batch.METHODS)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.child:
        child(args.child)
        return

    import fcntl

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with (OUT.parent / "common_evaluation_controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume:
            registration = json.loads((OUT / "registration.json").read_text())
            hashes = registration["hashes"]
            allowed = {"PENDING", "COMPLETED"}
            if not all(json.loads((OUT / method / "status.json").read_text())["status"] in allowed
                       for method in batch.METHODS):
                raise RuntimeError("Audit failed/stale runs before recovery")
        else:
            hashes = prepare()
        with ThreadPoolExecutor(max_workers=2) as pool:
            executions = list(pool.map(lambda method: batch.execute(method, hashes), batch.METHODS))
        results = [audit(method, execution) for method, execution in zip(batch.METHODS, executions)]
        decision = {
            "passed": all(result["passed"] for result in results),
            "ranking_authorized": False,
            "methods": results,
        }
        batch.save(OUT / "decision.json", decision)
        print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
