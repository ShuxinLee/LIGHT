"""Independent reset-aware sums, native optimizer and all16 accounting review."""

from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch

from scripts.check_h32_architecture import save_new, stamp, verify
from scripts.check_h32_rollout_interface import SETTINGS
from tests.test_h32_on_policy_interface import candidate_fixture, native_fixture, tick_rows
from utils.traffic.h32_on_policy_interface import native_interval_signals, update_rollout


def review() -> None:
    cfg = json.loads(SETTINGS.read_text())
    out = ROOT / cfg["output_root"]
    with (out / "controller.lock").open("r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        reg = json.loads((out / "registration.json").read_text())
        verify(reg)
        if json.loads((out / "software_result.json").read_text())["status"] != "FIXTURES_PASS_REVIEW_PENDING":
            raise RuntimeError("software failure preserved; review not authorized")
        started = time.perf_counter()
        torch.set_num_threads(cfg["torch_threads"])
        checks: list[dict] = []
        def check(name: str, passed: object) -> None:
            checks.append({"name": name, "passed": bool(passed)})
        _, native = native_fixture()
        save_new(out / "native_optimizer_fixture.json", native)
        check("native_true_optimizer_changed", native["actor_changed"])
        check("native1024_rows", native["rows"] == 1024)
        check("native_buffer_reset", native["buffer_rows_after"] == native["boundary_rows_after"] == 0)
        check("native_original_four_epochs64_minibatches", set(native["actor_optimizer_steps"]) == {64}
              and set(native["critic_optimizer_steps"]) == {64})
        model, buffer, _, raw = candidate_fixture()
        actor = torch.optim.Adam(model.actor_parameters(), lr=cfg["learning_rate"])
        critic = torch.optim.Adam(model.critic_parameters(), lr=cfg["learning_rate"])
        receipt = update_rollout(model, buffer, actor, critic, cfg,
                                generator=torch.Generator().manual_seed(cfg["software_seed"]))
        save_new(out / "all16_update_fixture.json", {"input_rows": raw, "receipt": receipt})
        signals = np.asarray([r["signals"] for r in raw], dtype=np.float64)
        values = np.asarray([r["values"] for r in raw], dtype=np.float64)
        nxt = np.asarray([r["next_values"] for r in raw], dtype=np.float64)
        terminal = np.asarray([r["terminal"] for r in raw])
        reset = np.asarray([r["terminal"] or r["truncated"] for r in raw])
        advantages = np.asarray(receipt["advantages"])
        targets = np.asarray(receipt["targets"])
        # Explicit forward discounted sums stop at reset, not just true terminal.
        explicit = np.zeros_like(signals)
        for t in range(1024):
            for j in range(t, 1024):
                explicit[t] += (cfg["gamma"] * cfg["gae_lambda"]) ** (j - t) * (
                    signals[j] + cfg["gamma"] * (not terminal[j]) * nxt[j] - values[j])
                if reset[j]: break
            check(f"direct_sum_all16_three_heads_{t}", np.allclose(advantages[t], explicit[t], atol=1e-4, rtol=0))
            check(f"direct_target_all16_three_heads_{t}", np.allclose(targets[t], explicit[t] + values[t], atol=1e-4, rtol=0))
        for t in np.flatnonzero(reset):
            expected = signals[t] + cfg["gamma"] * (not terminal[t]) * nxt[t]
            check(f"reset_endpoint_bootstrap_{t}", np.allclose(targets[t], expected, atol=1e-6))
        check("signed_delay_unclipped", bool(np.any(signals[..., 2] < 0)))
        check("attempts_not_updates", receipt["attempts"] == 64
              and receipt["committed"] + receipt["not_committed"] == 64)
        check("at_least_one_real_source_transaction", receipt["committed"] > 0)
        check("nonempty_optimizers_true_commit_count", bool(actor.state) and bool(critic.state)
              and all(int(s["step"]) == receipt["committed"] for s in actor.state.values())
              and all(int(s["step"]) == receipt["committed"] for s in critic.state.values()))
        check("model_changed_only_committed", receipt["source_weight_sha"] != receipt["final_weight_sha"])
        check("exact1024_buffer_cleared", len(buffer.records) == 0)
        for e in range(4):
            selected = [r for r in receipt["receipts"] if r["epoch"] == e]
            check(f"one_shuffle_all1024_epoch_{e}", sorted(j for r in selected for j in r["rows"]) == list(range(1024)))
        for i, r in enumerate(receipt["receipts"]):
            if r["committed"]:
                check(f"committed_sample_guards_{i}", all(r["checks"].values()))
                check(f"committed_actual_two_dots_{i}", max(r["actual_dots"]) < 0)
                check(f"committed_original_two_cost_nonincrease_{i}",
                      all(r["new_losses"][k] <= r["old_losses"][k] + cfg["numeric_tolerance"] for k in (1, 2)))
        rows = tick_rows()
        native_signals = native_interval_signals(rows, [str(i) for i in range(16)]).numpy()
        # Independent physical lane counts and explicit lane-road-node averaging.
        independent_q, independent_d = [], []
        for row in rows:
            qs, ds = [], []
            for node in [str(i) for i in range(16)]:
                roads = row["nodes"][node]["roads"]
                qs.append(sum(1 for road in roads for lane in road
                              for speed in row["lanes"][lane]["speeds"] if speed < .1))
                ds.append(sum(sum(1 - sum(row["lanes"][l]["speeds"]) / len(row["lanes"][l]["speeds"])
                                      / row["lanes"][l]["limit"] if row["lanes"][l]["speeds"] else 0.
                                      for l in road) / len(road) for road in roads) / len(roads))
            independent_q.append(sum(qs) / 16); independent_d.append(sum(ds) / 16)
        check("global_stopped_sum_not_per_lane", np.allclose(native_signals[:, 1], sum(independent_q) / 20, atol=1e-7))
        check("signed_lane_road_node_mean", np.allclose(native_signals[:, 2], sum(independent_d) / 20, atol=1e-7))
        for i in range(16):
            expected_r = sum(row["reward_raw"][i]["actual_reward"] for row in rows) / 20
            check(f"native20tick_reward_{i}", abs(native_signals[i, 0] - expected_r) < 1e-7)
        verify(reg)
        failures = sum(not r["passed"] for r in checks)
        result = {"status": "SOURCE_INTERFACE_PASS" if not failures else "SOURCE_INTERFACE_REVIEW_FAIL",
                  "finished_utc": stamp(), "checks_passed": len(checks) - failures, "checks_failed": failures,
                  "checks": checks, "wall_seconds": time.perf_counter() - started,
                  "candidate_attempts": receipt["attempts"], "candidate_committed": receipt["committed"],
                  "candidate_not_committed": receipt["not_committed"],
                  "simulation_ticks": 0, "traffic_training_updates": 0,
                  "next_traffic_authorized": False, "protected_hash_count": len(reg["protected_hashes"])}
        save_new(out / "independent_review.json", result)
        print(json.dumps({k: v for k, v in result.items() if k != "checks"}))
        if failures: raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--review", required=True, action="store_true")
    parser.parse_args()
    review()
