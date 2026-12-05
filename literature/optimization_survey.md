# Focused Literature Survey for the Redesign

This survey records primary-source design cues; it does not copy claims into the
paper before local experiments confirm them.

1. **Diagnosing Reinforcement Learning for Traffic Signal Control**
   (Zheng et al., 2019, arXiv:1905.04716). The paper argues that concise,
   transportation-grounded state and reward definitions can matter more than added
   model complexity. Relevance: motivates testing traffic observability before new
   attention modules. https://arxiv.org/abs/1905.04716
2. **Learning Phase Competition for Traffic Signal Control (FRAP)**
   (Zheng et al., 2019, arXiv:1905.04722). It encodes competition among conflicting
   phases and traffic movements. Relevance: phase state and demand structure should
   be explicit. https://arxiv.org/abs/1905.04722
3. **CoLight: Learning Network-level Cooperation for Traffic Signal Control**
   (Wei et al., 2019, arXiv:1905.05717). It uses graph attention for intersection
   cooperation. Relevance: coordination is a later hypothesis, not the first repair.
   https://arxiv.org/abs/1905.05717
4. **Expression Might Be Enough: Advanced-XLight**
   (Zhang et al., 2021, arXiv:2112.10107). It combines running demand and pressure in
   an advanced traffic state. Relevance: motivates H1.
   https://arxiv.org/abs/2112.10107
5. **Bridging the Reality Gap of RL-based TSC using Domain Randomization and Meta
   Learning** (Muller and Sabatelli, 2023, arXiv:2307.11357). Relevance: a policy
   trained across behavior dynamics is more informative than one separately trained
   under each constant composition. https://arxiv.org/abs/2307.11357
6. **Multi-Task Reinforcement Learning with Context-based Representations**
   (Sodhani et al., ICML 2021). Relevance: supports explicit context conditioning
   rather than treating behavior values as undifferentiated raw features.
   https://proceedings.mlr.press/v139/sodhani21a.html

