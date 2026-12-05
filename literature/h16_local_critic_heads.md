# H16 Literature Note: Local Critic Heads Under a Shared Policy

## Primary sources

1. Zhou et al., *Using a single actor to output personalized policy for
   different intersections* (2025), arXiv:2503.07678.
   https://arxiv.org/abs/2503.07678

   The traffic-signal study identifies non-IID intersection observations as a
   difficulty for fully shared policies and uses multiple value heads in its
   critic. H16 does not reproduce the paper's graph or hyper-action mechanism;
   it isolates only the local value-head proposition on the frozen H4 backbone.

2. Christianos et al., *Scaling Multi-Agent Reinforcement Learning with
   Selective Parameter Sharing* (ICML 2021).
   https://proceedings.mlr.press/v139/christianos21a.html

   This work formalizes the capacity-versus-sharing tradeoff in multi-agent RL.
   H15 tested small local residuals in both policy and value networks and failed;
   H16 narrows the intervention to value estimation while preserving a completely
   shared policy.

3. Yu et al., *The Surprising Effectiveness of PPO in Cooperative Multi-Agent
   Games* (NeurIPS 2022).
   https://papers.neurips.cc/paper_files/paper/2022/hash/9c1535a02f0ce079433344e14d910597-Abstract-Datasets_and_Benchmarks.html

   The paper supports using carefully controlled PPO baselines and emphasizes
   implementation details in multi-agent settings. H16 therefore changes one
   component only and retains the frozen H4 PPO objective and optimizer schedule.

## Scope calibration

These sources motivate a falsifiable test; they do not establish that local
critic heads improve the present Changsha signal-control scenario. The H16 claim
is restricted to whether intersection-specific scalar value heads improve the
frozen paired experiment. No literature result is treated as experimental
evidence for this repository.
