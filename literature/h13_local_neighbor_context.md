# H13 Literature Note: Local Neighbor Context for TSC

## Primary sources

1. Wei et al., "CoLight: Learning Network-level Cooperation for Traffic Signal
   Control," CIKM 2019. The paper uses graph attention to exchange information
   among neighboring intersections and motivates topology-aware cooperation.
   Source: https://arxiv.org/abs/1905.05717

2. Zhang et al., "Learning Decentralized Traffic Signal Controllers with
   Multi-Agent Graph Reinforcement Learning," 2023. The paper studies
   topology-aware aggregation for decentralized traffic-signal agents.
   Source: https://arxiv.org/abs/2311.03756

## Use in this project

These sources motivate a falsifiable local-coordination experiment; they do not
establish that H13 will improve this repository's frozen PPO baseline. H13 uses a
fixed one-hop mean rather than reproducing either paper's full graph model. The
result must therefore be interpreted only as evidence about this minimal local
context mechanism on the Changsha 4x4 scenario.
