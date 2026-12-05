"""SAME source assertions; corrected declared arithmetic and endpoint caching."""

from __future__ import annotations

import numpy as np
import torch

from tests import test_h32_on_policy_interface as original
from utils.traffic.h32_on_policy_interface import NativeDimensionNetwork, OnPolicyRollout, Transition, model_hash, phase_style_view

ORIGINAL_TICK_ROWS = original.tick_rows
DIAGNOSTICS: dict = {}


def corrected_ticks(start: float = 0.) -> list[dict]:
    rows = ORIGINAL_TICK_ROWS(start)
    for row in rows:
        roads = row["nodes"]["0"]["roads"]
        row["delay"] = sum(sum(1 - sum(row["lanes"][l]["speeds"]) / len(row["lanes"][l]["speeds"])
                                  / row["lanes"][l]["limit"] for l in road) / len(road)
                           for road in roads) / len(roads)
    return rows


def corrected_candidate() -> tuple[NativeDimensionNetwork, OnPolicyRollout, dict, list[dict]]:
    cfg = original.settings()
    torch.manual_seed(cfg["software_seed"])
    model = NativeDimensionNetwork(cfg["fixture_dimensions"], behavior_enabled=True)
    n, physical, nxt = 1024, [], []
    for d in cfg["fixture_dimensions"]:
        base = np.arange(d, dtype=np.float32)
        physical.append(torch.tensor(np.asarray([np.sin(base + (t % 180) / 31 + (t // 180) / 10) for t in range(n)])))
        nxt.append(torch.tensor(np.asarray([np.sin(base + (t % 180 + 1) / 31 + (t // 180) / 10) for t in range(n)])))
    shares, masks, _ = phase_style_view(original.raw_styles())
    shares = shares.repeat(n, 1, 1, 1); masks = masks.repeat(n, 1, 1)
    with torch.no_grad():
        logits, bulk_values = model(physical, shares, masks)
        bulk_next = model(nxt, shares, masks)[1]
        actions = torch.multinomial(logits.softmax(-1).reshape(-1, 4), 1).reshape(n, 16)
        logp = logits.log_softmax(-1).gather(-1, actions[..., None]).squeeze(-1)
    continuous = [t for t in range(1, n) if t % 180 != 0]
    discrepancies = [(bulk_next[t-1] - bulk_values[t]).abs().max().item() for t in continuous]
    DIAGNOSTICS.clear()
    DIAGNOSTICS.update(bulk_unequal_endpoints=sum(d != 0 for d in discrepancies),
                       bulk_endpoint_max_abs_difference=max(discrepancies),
                       physical_endpoints_all_exact=all(all(torch.equal(p[t:t+1], q[t-1:t])
                                                          for p, q in zip(physical, nxt)) for t in continuous),
                       original_declared_delay=-.1, independently_rebuilt_delay=corrected_ticks()[0]["delay"])
    source_sha, buffer, raw = model_hash(model), OnPolicyRollout(), []
    cached = None
    with torch.no_grad():
        for t in range(n):
            x, xp = [p[t:t+1] for p in physical], [p[t:t+1] for p in nxt]
            current = model(x, shares[t:t+1], masks[t:t+1])[1][0]
            if cached is not None and t % 180 != 0:
                if not torch.equal(current, cached):
                    raise ValueError("real one-row frozen next-value continuity still fails")
                current = cached
            next_value = model(xp, shares[t:t+1], masks[t:t+1])[1][0]
            q = float(2. + np.sin(t / 37)); delay = float(-.2 + .1 * q)
            signals = torch.tensor([[-q, q, delay]]).repeat(16, 1)
            terminal, truncated = t == 539, (t + 1) % 180 == 0 and t != 539
            buffer.append(Transition(x, shares[t:t+1], masks[t:t+1], xp, shares[t:t+1], masks[t:t+1],
                actions[t], logp[t], current, next_value, signals, terminal, truncated, t // 180,
                (t % 180) * 10., (t % 180 + 1) * 10., source_sha))
            raw.append({"signals": signals.tolist(), "values": current.tolist(),
                        "next_values": next_value.tolist(), "terminal": terminal,
                        "truncated": truncated, "episode": t // 180})
            cached = next_value
    return model, buffer, cfg, raw


original.tick_rows = corrected_ticks
original.candidate_fixture = corrected_candidate
InterfaceTests = original.InterfaceTests
