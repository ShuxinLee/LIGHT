# Primary-source audit, 2026-10-08

1. Ebi, Ernst, Bohm and Lambrechts (ICML 2026), Informed Asymmetric Actor-Critic:
   Leveraging Privileged Signals Beyond Full-State Access.
   https://proceedings.mlr.press/v306/ebi26a.html
   Verified official proceedings, not merely the earlier under-review version.
   Inspiration: informative training-only signals in a critic and explicit
   informativeness checks. H32 does not transfer its theoretical conditions
   automatically to truncated vector GAE, synthetic labels or coupled traffic.

2. Liu et al. (ICLR 2025), Efficient Discovery of Pareto Front for Multi-Objective
   Reinforcement Learning.
   https://proceedings.iclr.cc/paper_files/paper/2025/hash/adb77ecc8ba1c2d3135c86a46b8f2496-Abstract-Conference.html
   Verified conference proceedings. Inspiration: treat conflicting objectives
   explicitly. H32 does NOT implement C-MORL's policy population/front discovery.

3. Sener and Koltun (NeurIPS 2018), Multi-Task Learning as Multi-Objective
   Optimization.
   https://papers.nips.cc/paper/2018/hash/432aca3a1e345e339f35a30c8f65edce-Abstract.html
   Classical foundation for gradient combinations. H32 uses a closed-form
   two-vector calculation, not the paper's large-model approximation. Local
   descent assumptions do not certify Adam steps or simulation performance.

4. Zhang et al. (ICML 2022), Expression might be enough: representing pressure
   and demand for reinforcement learning based traffic signal control.
   https://proceedings.mlr.press/v162/zhang22ah.html
   Supports considering information relevance before model complexity; it does
   not establish that our current behavior labels help PPO. No new Advanced-XLight
   performance is claimed or extracted for this repository.

Selected combination is a NEW RESEARCH HYPOTHESIS, not a reproduction of any
one cited algorithm and not an established transportation contribution.
