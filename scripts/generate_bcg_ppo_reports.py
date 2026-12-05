"""Generate BCG-PPO design and upgrade reports."""

from __future__ import annotations

from pathlib import Path


OUT_DIR = Path("outputs/behavior_signal_summary/bcg_ppo_upgrade")


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.strip() + "\n", encoding="utf-8")


def main() -> None:
    write(
        OUT_DIR / "partc_method_gap_review.md",
        """
# Part C Method Gap Review

## Current gap

The existing PPO/IPPO+BS baseline appends calm/neutral/aggressive/entropy features
to the traffic observation and feeds the whole vector into a plain MLP. This proves
that behavior heterogeneity can be used as state information, but it does not model
three important issues:

1. Sparse behavior observations have different reliability from dense observations.
2. Missing grid-time behavior defaults should not be trusted as strongly as observed behavior.
3. Neighboring intersections may share behavior structure, but the current MLP treats
   every intersection independently.

## Upgrade direction

BCG-PPO addresses these representation gaps while keeping the traffic-signal control
problem unchanged. It does not add route guidance, rerouting, dynamic assignment,
or path-choice actions.
""",
    )
    write(
        OUT_DIR / "bcg_ppo_method_definition.md",
        """
# Behavior-Confidence-Gated Graph PPO/IPPO

## Observation split

The observation is split as:

`traffic_obs = obs[..., :-4]`

`behavior_obs = obs[..., -4:] = [calm_share, neutral_share, aggressive_share, entropy_norm]`

## Confidence

Default confidence is derived from entropy:

`confidence = clip(1 - entropy_norm, 0, 1)`

If trip-count information is available, the confidence can be multiplied by a
sample-count confidence term. Uniform fallback behavior therefore has low confidence.

## Gated fusion

Traffic and behavior are encoded separately. The behavior residual is injected into
traffic embeddings through a confidence gate:

`h = TrafficEncoder(traffic_obs)`

`b = BehaviorEncoder(behavior_obs)`

`g = sigmoid(W[b, confidence]) * confidence`

`fused = h + g * W_b b`

The PPO policy and value heads are unchanged after the fused representation.

## Graph propagation

For small multi-intersection networks, a dense behavior graph attention layer can
propagate fused embeddings over the intersection graph. The implementation avoids
`torch_scatter` and uses a dense adjacency matrix suitable for Changsha4x4.

## Scope boundary

This method changes only the representation used by PPO/IPPO. It does not change
reward, action space, routes, OD, path choice, rerouting, traffic assignment, or
vehicle guidance.
""",
    )
    write(
        OUT_DIR / "behavior_provider_confidence_audit.md",
        """
# Behavior Provider Confidence Audit

`BehaviorProvider.get_behavior()` now keeps the original fields and additionally
exposes:

- `trip_count`: alias of `total_trip_count`;
- `is_default`: whether uniform/global fallback was used;
- `valid`: whether observed behavior was found for the intersection/time bin;
- `mapped_grid_id`: `grid_x,grid_y` for observed rows;
- `time_bin`: resolved behavior time bin for observed rows.

Existing state/reward/action behavior is unchanged. Missing behavior remains safe
and falls back to uniform behavior.
""",
    )
    write(
        OUT_DIR / "bcg_ppo_upgrade_report.md",
        """
# BCG-PPO Upgrade Report

## Added

- `agent/behavior_modules.py`
- `agent/bcg_ppo.py`
- `utils/behavior_graph.py`
- `scripts/build_behavior_graph_changsha4x4.py`
- `scripts/diagnose_bcg_ppo_gates.py`
- `scripts/run_changsha_bcg_ppo_smoke.sh`
- `scripts/run_changsha_bcg_ppo_50ep.sh`

## Unchanged

- Action space remains signal phase control.
- Reward formula is unchanged.
- Route files and OD are fixed during training.
- Route guidance/reroute/dynamic assignment remain disabled by configuration.

## Prepared experiments

Nine 50ep screening configs were created under
`configs/experiments_behavior_signal_changsha_bcg_ppo_50ep/`, with matching
`configs/tsc/exp_bcg_*.yml` wrappers.

## Next gate

Proceed to 7B only after unit tests and smoke tests pass.
""",
    )
    print(f"wrote reports under {OUT_DIR}")


if __name__ == "__main__":
    main()

