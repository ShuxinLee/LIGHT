# Literature Note: H15 Partial Parameter Sharing

## Research question

H4 produced the first reproducible structural gain in this repository: complete
parameter sharing improved queue in 3/3 independent 200-episode seed pairs, but
the mean gain was only 1.336%. H15 tests whether full sharing imposes a bias that
can be reduced by retaining a common representation and adding very small local
actor/critic residual adapters.

## Primary-source support

1. Christianos et al., *Scaling Multi-Agent Reinforcement Learning with Selective
   Parameter Sharing*, ICML 2021. The paper shows that indiscriminate sharing can
   be environment dependent and proposes selective sharing to combine sample
   efficiency with the capacity of multiple policies.
   https://proceedings.mlr.press/v139/christianos21a.html

2. Terry et al., *Revisiting Parameter Sharing in Multi-Agent Deep Reinforcement
   Learning*, 2020. The work formalizes agent indication and explains why a fully
   shared policy cannot express different agent policies without a mechanism that
   distinguishes agents.
   https://arxiv.org/abs/2005.13625

3. Fu et al., *Revisiting Some Common Practices in Cooperative Multi-Agent
   Reinforcement Learning*, ICML 2022. The analysis cautions that parameter sharing
   can be problematic in some multi-agent landscapes, supporting a direct test of
   the bias introduced by complete sharing rather than assuming it is always best.
   https://proceedings.mlr.press/v162/fu22d.html

## Translation to this repository

The literature motivates the sharing-granularity question but does not establish
that local adapters will improve the Changsha signal-control task. H15 therefore
uses a deliberately narrow intervention:

- keep the exact H4 shared actor/critic trunks and pooled PPO update;
- add one rank-4 zero-initialized residual adapter per intersection to actor logits
  and critic value;
- preserve the original lane-count observation, action, reward, OD, route paths,
  and evaluation protocol;
- require independent confirmation before any behavior-conditioned combination.

The local adapter is chosen instead of an agent-ID input because it isolates the
capacity question: the shared representation stays unchanged, while only a small
local correction is learnable. It is not presented as an implementation of any
one cited method.

## Falsification and risks

- If the candidate fails the paired screen, the full-sharing bias is not the main
  limitation under this fixed rank-4 design.
- Learned local adapters may overfit the single 4x4 network and do not imply
  transfer to unseen intersections.
- More local parameters reduce the regularizing effect of full sharing.
- A positive screen is exploratory until untouched seeds 301/302/303 complete the
  frozen 200-episode confirmation.
- The 10% queue target remains an evaluation threshold, never a tuning objective.
