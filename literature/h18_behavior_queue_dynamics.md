# H18 design grounding

Checked against primary sources on 2026-09-05. These sources motivate design
choices, not a claim that H18 is new, effective, or ready for a journal.

## Auxiliary learning

[Reinforcement Learning with Unsupervised Auxiliary Tasks](https://arxiv.org/abs/1611.05397),
Max Jaderberg and coauthors, 2016, studies auxiliary learning signals and shared
representations in reinforcement learning. It motivates testing observable
auxiliary targets instead of assuming an extra feature is useful. H18 is NOT
UNREAL: its supervised next-queue predictor is separate from the PPO policy
gradient, and it supplies a bounded action bias. The paper does not validate
this use in traffic control or imply a particular improvement percentage.

## Action-aligned traffic structure

[Learning Phase Competition for Traffic Signal Control](https://arxiv.org/abs/1905.04722),
Guanjie Zheng and coauthors, 2019, describes FRAP and phase-competition structure.
It motivates aligning traffic representation with signal movements. H18 does
not implement FRAP or inherit its empirical results. Current-phase lane counts,
type proportions, and a shared scalar predictor are a distinct engineering
hypothesis. This limited source check does not establish novelty over the full
literature on predictive or model-based signal control.

## Simulator semantics

[SUMO car-following documentation](https://eclipse.dev/sumo/docs/Car-Following-Models/index.html)
documents microscopic behavior models. The controlled vType profiles already
present in this repository are synthetic settings, not measured driver-parameter
calibration. Reading current simulated type labels is privileged upper-bound
information. No real deployment validity follows from such an experiment.

## What must be demonstrated locally

1. On a common held-out set of transitions, aligned type inputs add predictive
   value beyond the same traffic features without labels and with shuffled labels.
2. In equal-budget paired tests, predictive value translates into lower queue
   without the frozen travel-time, delay and throughput guardrails failing.
3. New parameters and action-structured traffic features are not mistaken for
   the effect of behavior information itself.
4. All performance claims use final testing, not the final training episode.

Neither the literature nor smoke tests establish these four claims for H18.
