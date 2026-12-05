"""H32B1 deterministic source fixtures; no simulator or traffic data."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from agent.ppo import PPOActor, PPOCritic, PPOAgent, _RolloutBuffer
from utils.traffic.h32_native_ppo_boundary import BoundaryAwareNativePPO
from utils.traffic.h32_on_policy_interface import (
    NativeDimensionNetwork, OnPolicyNativeAdapter, OnPolicyRollout, Transition,
    initialize_from_native, model_hash, native_interval_signals, native_physical_view,
    phase_style_view, segmented_gae, update_rollout,
)

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = ROOT / "experiments/h32-pareto-asymmetric-ppo/settings_rollout_interface_v1.json"


def settings() -> dict:
    return json.loads(SETTINGS.read_text())


def raw_styles() -> list[dict]:
    return [{"intersection_id": str(i), "phases": [{"links": [["in", str(j)]]} for j in range(4)],
             "vehicles": [{"vehicle": f"v{i}_{j}", "style": j % 3 if j != 3 else None,
                           "assignment": [{"pair": ["in", str(j)], "weight": 1.}]} for j in range(4)]}
            for i in range(16)]


def tick_rows(start: float = 0.) -> list[dict]:
    return [{"time": start + .5 * (t + 1), "queue": 1., "delay": -.1,
             "reward_raw": [{"actual_reward": float(np.float32(-i / 7))} for i in range(16)],
             "nodes": {str(i): {"roads": [[f"{i}a", f"{i}b"]]} for i in range(16)},
             "lanes": {f"{i}{k}": {"speeds": [0.] if k == "a" else [12.], "limit": 5.}
                       for i in range(16) for k in ("a", "b")}}
            for t in range(20)]


def transition(index: int = 0, *, terminal: bool = False, truncated: bool = False) -> Transition:
    dims = settings()["fixture_dimensions"]
    return Transition([torch.full((1, d), float(index)) for d in dims], torch.zeros(1, 16, 4, 3),
        torch.zeros(1, 16, 4, dtype=torch.bool),
        [torch.full((1, d), float(index + 1)) for d in dims], torch.zeros(1, 16, 4, 3),
        torch.zeros(1, 16, 4, dtype=torch.bool), torch.zeros(16, dtype=torch.long),
        torch.zeros(16), torch.full((16, 3), float(index)), torch.full((16, 3), float(index + 1)),
        torch.tensor([[-1., 2., -.1]]).repeat(16, 1), terminal, truncated, 0, index * 10.,
        (index + 1) * 10., "source_fixture_only")


def native_fixture() -> tuple[BoundaryAwareNativePPO, dict]:
    """Construct a NEW CPU native optimizer, never a world/checkpoint/old trajectory."""
    cfg = settings()
    torch.manual_seed(cfg["software_seed"])
    np.random.seed(cfg["software_seed"])
    agent = object.__new__(BoundaryAwareNativePPO)
    agent.device = torch.device("cpu")
    agent.actor, agent.critic = PPOActor(12, 4), PPOCritic(12)
    agent.actor_opt = torch.optim.Adam(agent.actor.parameters(), lr=cfg["learning_rate"])
    agent.critic_opt = torch.optim.Adam(agent.critic.parameters(), lr=cfg["learning_rate"])
    agent.buffer = _RolloutBuffer(1024)
    agent.reset_after, agent.native_updates = [], 0
    for name in ("gamma", "gae_lambda", "clip_range", "ppo_epochs", "batch_size", "value_coef", "grad_clip"):
        setattr(agent, name, cfg[name])
    agent.entropy_coef = .01
    agent.epsilon = agent.epsilon_min = 0.
    agent.phase, agent.one_hot, agent.reward_scale = True, True, 1.
    agent.action_space = SimpleNamespace(n=4)
    with torch.no_grad():
        for t in range(1024):
            ob = np.sin(np.arange(8, dtype=np.float32) + t / 23).reshape(1, -1)
            phase = np.array([t % 4])
            next_ob = np.sin(np.arange(8, dtype=np.float32) + (t + 1) / 23).reshape(1, -1)
            next_phase = np.array([(t + 1) % 4])
            probabilities = agent.actor(torch.tensor(agent._build_feature(ob, phase))).softmax(-1)
            agent.remember_boundary(ob, phase, t % 4, probabilities, float(np.float32(np.cos(t / 31))),
                                    next_ob, next_phase, terminal=t == 539,
                                    truncated=(t + 1) % 180 == 0 and t != 539)
    before = deepcopy(agent.actor.state_dict())
    loss = agent.train()
    steps = [int(s["step"]) for s in agent.actor_opt.state.values()]
    receipt = {"loss": loss, "rows": 1024, "native_rollout_updates": agent.native_updates,
               "actor_optimizer_steps": steps,
               "critic_optimizer_steps": [int(s["step"]) for s in agent.critic_opt.state.values()],
               "buffer_rows_after": len(agent.buffer), "boundary_rows_after": len(agent.reset_after),
               "actor_changed": any(not torch.equal(before[k], v) for k, v in agent.actor.state_dict().items()),
               "scope": "SOURCE_ONLY_NATIVE_OPTIMIZATION_NOT_TRAFFIC"}
    return agent, receipt


def candidate_fixture() -> tuple[NativeDimensionNetwork, OnPolicyRollout, dict, list[dict]]:
    cfg = settings()
    torch.manual_seed(cfg["software_seed"])
    model = NativeDimensionNetwork(cfg["fixture_dimensions"], behavior_enabled=True)
    n = 1024
    physical, nxt = [], []
    for d in cfg["fixture_dimensions"]:
        rows = []
        ends = []
        for t in range(n):
            j = t % 180
            base = np.arange(d, dtype=np.float32)
            rows.append(np.sin(base + j / 31 + (t // 180) / 10))
            ends.append(np.sin(base + (j + 1) / 31 + (t // 180) / 10))
        physical.append(torch.tensor(np.asarray(rows)))
        nxt.append(torch.tensor(np.asarray(ends)))
    shares, masks, _ = phase_style_view(raw_styles())
    shares = shares.repeat(n, 1, 1, 1); masks = masks.repeat(n, 1, 1)
    with torch.no_grad():
        logits, values = model(physical, shares, masks)
        next_values = model(nxt, shares, masks)[1]
        actions = torch.multinomial(logits.softmax(-1).reshape(-1, 4), 1).reshape(n, 16)
        logp = logits.log_softmax(-1).gather(-1, actions[..., None]).squeeze(-1)
    source_sha, buffer = model_hash(model), OnPolicyRollout()
    raw = []
    for t in range(n):
        q = float(2. + np.sin(t / 37))
        delay = float(-.2 + .1 * q)
        signals = torch.tensor([[-q, q, delay]]).repeat(16, 1)
        terminal, truncated = t == 539, (t + 1) % 180 == 0 and t != 539
        row = Transition([p[t:t+1] for p in physical], shares[t:t+1], masks[t:t+1],
            [p[t:t+1] for p in nxt], shares[t:t+1], masks[t:t+1], actions[t], logp[t],
            values[t], next_values[t], signals, terminal, truncated, t // 180,
            (t % 180) * 10., (t % 180 + 1) * 10., source_sha)
        buffer.append(row)
        raw.append({"signals": signals.tolist(), "values": values[t].tolist(),
                    "next_values": next_values[t].tolist(), "terminal": terminal,
                    "truncated": truncated, "episode": t // 180})
    return model, buffer, cfg, raw


class InterfaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(1)

    def test_ragged_original_dimensions(self) -> None:
        dims = settings()["fixture_dimensions"]
        m = NativeDimensionNetwork(dims)
        self.assertEqual(m([torch.zeros(2, d) for d in dims])[0].shape, (2, 16, 4))

    def test_wrong_dimension_count(self) -> None:
        with self.assertRaises(ValueError): NativeDimensionNetwork([12] * 15)

    def test_native_feature_order(self) -> None:
        agent = SimpleNamespace(ob_length=12, phase=True, one_hot=True, action_space=SimpleNamespace(n=4))
        agent.get_ob = lambda: np.arange(8, dtype=np.float32)[None]
        agent.get_phase = lambda: np.array([2])
        agent._build_feature = lambda ob, ph: PPOAgent._build_feature(agent, ob, ph)
        physical, raw = native_physical_view([agent] * 16)
        self.assertEqual(physical[0].tolist(), [[0, 1, 2, 3, 4, 5, 6, 7, 0, 0, 1, 0]])
        self.assertEqual(raw[15]["dimension"], 12)

    def test_new_native_tensor_copy(self) -> None:
        dims = settings()["fixture_dimensions"]
        torch.manual_seed(32105)
        agents = [SimpleNamespace(actor=PPOActor(d, 4), critic=PPOCritic(d)) for d in dims]
        model = NativeDimensionNetwork(dims, behavior_enabled=True)
        initialize_from_native(model, agents)
        for node, agent, d in zip(model.nodes, agents, dims):
            x = torch.ones(3, d)
            self.assertTrue(torch.equal(node.actor(x), agent.actor(x)))
            self.assertTrue(torch.equal(node.critic[4].weight[0], agent.critic.out.weight[0]))
            self.assertTrue(torch.equal(node.critic[4].bias[0], agent.critic.out.bias[0]))
            self.assertTrue(torch.allclose(node.critic(x)[:, 0], agent.critic(x).squeeze(-1), atol=1e-7, rtol=0))
            self.assertEqual(node.style_value.weight.count_nonzero().item(), 0)

    def test_empty_style_missing_exactzero(self) -> None:
        raw = raw_styles()
        for node in raw: node["vehicles"].clear()
        shares, masks, manifest = phase_style_view(raw, permutation_generator=torch.Generator().manual_seed(32105))
        self.assertFalse(masks.any()); self.assertFalse(shares.any()); self.assertFalse(manifest)

    def test_current_multiset_and_missing_positions(self) -> None:
        a, b, manifest = phase_style_view(raw_styles(), permutation_generator=torch.Generator().manual_seed(32105))
        original = sorted(r["original"] for r in manifest if r["available"])
        applied = sorted(r["applied"] for r in manifest if r["available"])
        self.assertEqual(original, applied)
        self.assertTrue(all(r["applied"] == -1 for r in manifest if not r["available"]))
        self.assertEqual(b.sum().item(), 48); self.assertEqual(a[:, :, 3].count_nonzero().item(), 0)

    def test_partial_missing_phase_zero(self) -> None:
        raw = raw_styles()
        raw[0]["vehicles"].append({"vehicle": "unknown", "style": None,
                                  "assignment": [{"pair": ["in", "0"], "weight": 1.}]})
        shares, masks, _ = phase_style_view(raw)
        self.assertFalse(masks[0, 0, 0]); self.assertFalse(shares[0, 0, 0].any())

    def test_invalid_attribution(self) -> None:
        raw = raw_styles(); raw[0]["vehicles"][0]["assignment"][0]["weight"] = .5
        with self.assertRaises(ValueError): phase_style_view(raw)

    def test_duplicate_vehicle(self) -> None:
        raw = raw_styles(); raw[0]["vehicles"].append(deepcopy(raw[0]["vehicles"][0]))
        with self.assertRaises(ValueError): phase_style_view(raw)

    def test_native_signed_global_signals(self) -> None:
        signals = native_interval_signals(tick_rows(), [str(i) for i in range(16)])
        self.assertTrue(torch.equal(signals[:, 1], torch.ones(16)))
        self.assertTrue(torch.all(signals[:, 2] < 0))
        self.assertAlmostEqual(signals[15, 0].item(), float(np.float32(-15 / 7)), places=6)

    def test_metric_no_per_lane_substitute(self) -> None:
        rows = tick_rows(); rows[0]["queue"] = .5
        with self.assertRaises(ValueError): native_interval_signals(rows, [str(i) for i in range(16)])

    def test_incomplete_interval(self) -> None:
        with self.assertRaises(ValueError): native_interval_signals(tick_rows()[:-1], [str(i) for i in range(16)])

    def test_noncausal_tick(self) -> None:
        rows = tick_rows(); rows[10]["time"] += .5
        with self.assertRaises(ValueError): native_interval_signals(rows, [str(i) for i in range(16)])

    def test_nonfinite_tick(self) -> None:
        rows = tick_rows(); rows[0]["delay"] = float("nan")
        with self.assertRaises(ValueError): native_interval_signals(rows, [str(i) for i in range(16)])

    def test_reward_precision_not_replaced(self) -> None:
        rows = tick_rows(); rows[0]["reward_raw"][0]["actual_reward"] = .123456789123
        with self.assertRaises(ValueError): native_interval_signals(rows, [str(i) for i in range(16)])

    def test_truncation_bootstrap_no_reset_leak(self) -> None:
        s = torch.tensor([[1., 2., -.2], [900., 900., 900.]])
        v, nxt = torch.zeros_like(s), torch.ones_like(s)
        a, r = segmented_gae(s, v, nxt, torch.tensor([False, False]), torch.tensor([True, False]))
        self.assertTrue(torch.allclose(a[0], s[0] + .99 * nxt[0]))
        self.assertTrue(torch.equal(a, r)); self.assertFalse(a.requires_grad)

    def test_true_terminal_zero_bootstrap(self) -> None:
        s = torch.tensor([[1., 2., -.2]])
        a, _ = segmented_gae(s, torch.zeros_like(s), torch.ones_like(s) * 900,
                             torch.tensor([True]), torch.tensor([True]))
        self.assertTrue(torch.equal(a, s))

    def test_terminal_needs_reset(self) -> None:
        with self.assertRaises(ValueError): segmented_gae(torch.zeros(1, 3), torch.zeros(1, 3),
            torch.zeros(1, 3), torch.tensor([True]), torch.tensor([False]))

    def test_rollout_clones_inputs(self) -> None:
        b, t = OnPolicyRollout(), transition(); b.append(t); t.physical[0].fill_(9)
        self.assertFalse(b.records[0].physical[0].any())

    def test_frozen_weight_continuity(self) -> None:
        b = OnPolicyRollout(); b.append(transition()); t = transition(1); t.weight_sha = "changed"
        with self.assertRaises(ValueError): b.append(t)

    def test_actual_next_values_continuity(self) -> None:
        b = OnPolicyRollout(); b.append(transition()); t = transition(1); t.values += .01
        with self.assertRaises(ValueError): b.append(t)

    def test_actual_next_labels_continuity(self) -> None:
        b = OnPolicyRollout(); b.append(transition()); t = transition(1); t.shares += .01
        with self.assertRaises(ValueError): b.append(t)

    def test_reset_episode_receipt(self) -> None:
        b = OnPolicyRollout(); b.append(transition(truncated=True)); t = transition(0); t.episode = 1
        b.append(t); self.assertEqual(len(b.records), 2)

    def test_illegal_action(self) -> None:
        t = transition(); t.actions[0] = 4
        with self.assertRaises(ValueError): OnPolicyRollout().append(t)

    def test_nonfinite_transition_clock(self) -> None:
        t = transition(); t.time = float("nan")
        with self.assertRaises(ValueError): OnPolicyRollout().append(t)

    def test_costs_must_be_broadcast(self) -> None:
        t = transition(); t.signals[1, 2] = .2
        with self.assertRaises(ValueError): OnPolicyRollout().append(t)

    def test_no_partial_flush(self) -> None:
        cfg = settings(); model = NativeDimensionNetwork(cfg["fixture_dimensions"])
        with self.assertRaises(ValueError): update_rollout(model, OnPolicyRollout(),
            torch.optim.Adam(model.actor_parameters()), torch.optim.Adam(model.critic_parameters()),
            cfg, generator=torch.Generator().manual_seed(32105))

    def test_native_1024_real_original_optimizer(self) -> None:
        _, receipt = native_fixture()
        self.assertEqual(set(receipt["actor_optimizer_steps"]), {64})
        self.assertEqual(set(receipt["critic_optimizer_steps"]), {64})
        self.assertTrue(receipt["actor_changed"]); self.assertEqual(receipt["native_rollout_updates"], 1)
        self.assertEqual(receipt["buffer_rows_after"], 0); self.assertEqual(receipt["boundary_rows_after"], 0)
        self.assertTrue(np.isfinite(receipt["loss"]))

    def test_candidate_1024_all16_transactions(self) -> None:
        model, buffer, cfg, _ = candidate_fixture()
        receipt = update_rollout(model, buffer, torch.optim.Adam(model.actor_parameters(), lr=cfg["learning_rate"]),
            torch.optim.Adam(model.critic_parameters(), lr=cfg["learning_rate"]), cfg,
            generator=torch.Generator().manual_seed(32105))
        self.assertEqual(receipt["attempts"], 64)
        self.assertEqual(receipt["committed"] + receipt["not_committed"], 64)
        self.assertGreater(receipt["committed"], 0)
        self.assertEqual(len(buffer.records), 0)
        self.assertTrue(np.isfinite(receipt["targets"]).all())

    def test_evaluation_zero_update_and_cached_next_frame(self) -> None:
        cfg = settings(); model = NativeDimensionNetwork(cfg["fixture_dimensions"])
        world = SimpleNamespace(intersections=[SimpleNamespace(id=str(i), phases=range(4)) for i in range(16)])
        agents = [SimpleNamespace(ob_length=d) for d in cfg["fixture_dimensions"]]
        def frame(t: float) -> dict:
            return {"physical": [torch.full((1, d), t) for d in cfg["fixture_dimensions"]],
                    "shares": torch.zeros(1, 16, 4, 3), "available": torch.zeros(1, 16, 4, dtype=torch.bool),
                    "time": t}
        adapter = OnPolicyNativeAdapter(world, agents, model, cfg, {},
                                        update_generator=torch.Generator().manual_seed(32105))
        before = model_hash(model)
        with patch("utils.traffic.h32_on_policy_interface.collect_native_frame", side_effect=[frame(0.), frame(10.), frame(20.)]) as capture:
            adapter.reset(training=False, episode=0); adapter.act(); adapter.observe(tick_rows())
            adapter.act(); adapter.observe(tick_rows(10.), truncated=True)
            self.assertEqual(capture.call_count, 3)
        self.assertFalse(adapter.buffer.records); self.assertFalse(adapter.actor.state)
        self.assertFalse(adapter.critic.state); self.assertEqual(before, model_hash(model))


if __name__ == "__main__":
    unittest.main()
