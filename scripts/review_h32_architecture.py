"""Independent H32 arithmetic review: explicit sums/grid, no traffic records."""

from __future__ import annotations

import argparse
from copy import deepcopy
import fcntl
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from scripts.check_h32_architecture import SETTINGS, save_new, stamp, verify
from utils.traffic.pareto_asymmetric_ppo import (
    LocalParetoModel, NetworkParetoModel, common_descent, guarded_transaction, vector_gae,
)


def same(a: object, b: object) -> bool:
    if isinstance(a, Tensor):
        return isinstance(b, Tensor) and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return type(a) is type(b) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


Tensor = torch.Tensor


def review() -> None:
    cfg = json.loads(SETTINGS.read_text())
    out = ROOT / cfg["output_root"]
    with (out / "controller.lock").open("r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        reg = json.loads((out / "registration.json").read_text())
        verify(reg)
        software = json.loads((out / "software_result.json").read_text())
        if software["status"] != "FIXTURES_PASS_REVIEW_PENDING":
            raise RuntimeError("source fixtures have not passed; preserve failure")
        started = time.perf_counter()
        torch.set_num_threads(cfg["torch_threads"])
        torch.manual_seed(cfg["software_seed"])
        rng = np.random.default_rng(cfg["software_seed"])
        checks: list[dict] = []
        def check(name: str, ok: object) -> None:
            checks.append({"name": name, "passed": bool(ok)})

        for i in range(51):
            a, b = rng.normal(size=(2, 7))
            an, bn = a / np.linalg.norm(a), b / np.linalg.norm(b)
            w = np.linspace(0, 1, 10001)
            squared = ((w[:, None] * an + (1 - w[:, None]) * bn) ** 2).sum(1)
            result = common_descent(torch.from_numpy(a), torch.from_numpy(b))
            d = result.vector.numpy()
            check(f"grid_min_norm_{i}", abs(float(d @ d) - float(squared.min())) < 1e-7)
            check(f"raw_two_direction_dots_{i}", a @ d > 0 and b @ d > 0)
            check(f"reported_dots_{i}", np.allclose(result.dots, [an @ d, bn @ d], atol=1e-12))

        signals = rng.normal(size=(9, 16, 3)); signals[..., 1] = np.abs(signals[..., 1])
        values = rng.normal(size=signals.shape); values[..., 1] = np.abs(values[..., 1])
        nxt = rng.normal(size=signals.shape); nxt[..., 1] = np.abs(nxt[..., 1])
        terminal = np.zeros((9, 16), dtype=bool); terminal[3] = True; terminal[-1] = True
        advantage, target = vector_gae(*(torch.from_numpy(x) for x in (signals, values, nxt, terminal)))
        expected = np.zeros_like(signals)
        for t in range(9):
            for node in range(16):
                for k in range(3):
                    for j in range(t, 9):
                        expected[t, node, k] += (.99 * .95) ** (j - t) * (
                            signals[j, node, k] + .99 * (not terminal[j, node]) * nxt[j, node, k]
                            - values[j, node, k])
                        if terminal[j, node]: break
                    check(f"explicit_gae_{t}_{node}_{k}",
                          abs(advantage[t, node, k].item() - expected[t, node, k]) < 1e-12)
                    check(f"explicit_target_{t}_{node}_{k}",
                          abs(target[t, node, k].item() - expected[t, node, k] - values[t, node, k]) < 1e-12)
        check("negative_delay_retained", np.any(signals[..., 2] < 0) and bool((target[..., 2] < 0).any()))

        neutral = NetworkParetoModel(cfg["physical_dim"], hidden=cfg["hidden"])
        behavior = NetworkParetoModel(cfg["physical_dim"], hidden=cfg["hidden"], behavior_enabled=True)
        behavior.load_state_dict(neutral.state_dict())
        physical = torch.rand(4, 16, cfg["physical_dim"])
        style = torch.rand(4, 16, 4, 3); style /= style.sum(-1, keepdim=True)
        mask = torch.ones(4, 16, 4, dtype=torch.bool)
        a, va = neutral(physical)
        b, vb = behavior(physical, style, mask)
        check("all16_initial_actor_exact", torch.equal(a, b))
        check("all16_initial_critic_exact", torch.equal(va, vb))
        for node in behavior.nodes:
            with torch.no_grad(): node.style_value.weight.copy_(torch.randn(3, 12))
        changed_logits, changed_values = behavior(physical, style, mask)
        check("inference_actor_style_independent", torch.equal(a, changed_logits))
        check("training_critic_style_informative_capability", not torch.equal(va, changed_values))
        absent = behavior(physical, torch.full_like(style, float("nan")), torch.zeros_like(mask))
        missing = behavior(physical)
        check("all16_exact_missing_fallback", all(torch.equal(x, y) for x, y in zip(absent, missing)))
        nominal = sum(p.numel() for p in behavior.parameters())
        check("matched_nominal_count", nominal == sum(p.numel() for p in neutral.parameters()))

        # Audit ONE accepted step using direct policy probability algebra, not
        # the production clipped-surrogate function as an arithmetic oracle.
        model = LocalParetoModel(12, hidden=8, behavior_enabled=True)
        x = torch.rand(8, 12)
        actor = torch.optim.Adam(model.actor_parameters(), lr=cfg["learning_rate"])
        critic = torch.optim.Adam(model.critic_parameters(), lr=cfg["learning_rate"])
        old_logits = model(x)[0].detach()
        old_p = old_logits.softmax(-1)
        def policy() -> tuple:
            logits = model(x)[0]
            ratio = logits.softmax(-1)[:, 0] / old_p[:, 0]
            loss = torch.stack([ratio.mean()] * 3)
            return loss, logits
        def value() -> Tensor:
            return (model(x)[1] - torch.tensor([-2., 3., -.1])).square().mean()
        previous = deepcopy(model.state_dict())
        receipt = guarded_transaction(model, actor, critic, policy, value)
        save_new(out / "accepted_transaction_fixture.json", receipt)
        new_log = model(x)[0].detach().log_softmax(-1)
        old_log = old_logits.log_softmax(-1)
        rebuilt_kl = (old_p * (old_log - new_log)).sum(-1).mean().item()
        ratio = (new_log[:, 0] - old_log[:, 0]).exp().mean().item()
        check("genuine_actor_critic_update_accepted", receipt["committed"] and bool(actor.state and critic.state))
        check("accepted_real_probability_cost_nonincrease", ratio <= 1 + cfg["numeric_tolerance"])
        check("accepted_kl_independent", abs(rebuilt_kl - receipt["kl"]) < 1e-7)
        check("accepted_critic_changed", not same(previous["critic.0.weight"], model.state_dict()["critic.0.weight"]))
        model_state, astate, cstate = deepcopy(model.state_dict()), deepcopy(actor.state_dict()), deepcopy(critic.state_dict())
        old_again = model(x)[0].detach().softmax(-1)[:, 0]
        def opposed() -> tuple:
            logits = model(x)[0]
            r = logits.softmax(-1)[:, 0] / old_again
            return torch.stack([-r.mean(), r.mean(), r.mean()]), logits
        rejected = guarded_transaction(model, actor, critic, opposed, value)
        save_new(out / "rejected_transaction_fixture.json", rejected)
        check("opposed_reward_rejected", not rejected["committed"])
        check("complete_model_rollback", same(model_state, model.state_dict()))
        check("nonempty_actor_optimizer_rollback", same(astate, actor.state_dict()))
        check("nonempty_critic_optimizer_rollback", same(cstate, critic.state_dict()))
        verify(reg)
        check("original_frozen_hashes_unchanged", True)
        failed = sum(not c["passed"] for c in checks)
        result = {
            "status": "H32A_SOFTWARE_PASS_NOT_CONTROL_EVIDENCE" if failed == 0 else "H32A_SOFTWARE_FAIL",
            "finished_utc": stamp(), "passed": len(checks) - failed, "failed": failed,
            "wall_seconds": time.perf_counter() - started, "checks": checks,
            "nominal_parameters_all16_per_arm": nominal,
            "nominal_parameters_per_node": nominal // 16,
            "protected_hash_count": len(reg["protected_hashes"]),
            "simulation_ticks": 0, "traffic_training_updates": 0,
            "traffic_authorized": False, "formal_dual_ten_percent_established": False,
        }
        save_new(out / "independent_review.json", result)
        print(json.dumps({k: v for k, v in result.items() if k != "checks"}))
        if failed: raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true", required=True)
    parser.parse_args()
    review()
