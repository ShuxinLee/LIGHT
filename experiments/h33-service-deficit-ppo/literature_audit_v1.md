# H33 Literature Audit: Primary Sources and Transfer Boundaries

Checked2026-10-08. Paraphrases, not copied equations or performance promises.

1. Agha et al., *Exploring Under Constraints with Model-Based Actor-Critic and
   Safety Filters*, CoRL2024 proceedings published as PMLR270(2025):1216-1230.
   https://proceedings.mlr.press/v270/agha25a.html
   Their CASE uses constrained learning with planning backup filters. Motivation
   borrowed: violations during exploration need attention, not only final policy
   checks. H33 does NOT reproduce its learned dynamics or planning filter and
   inherits NONE of its empirical gains or safety guarantees.

2. Gao et al., *Controlling Underestimation Bias in Constrained Reinforcement
   Learning for Safe Exploration*, ICML2025, PMLR267:18290-18316.
   https://proceedings.mlr.press/v267/gao25b.html
   MICE addresses underestimated cost values with intrinsic costs/memory.
   H33 deliberately does NOT add another learned cost critic, intrinsic reward
   or memory network. This paper reinforces that estimated constraints alone
   need not prevent training violations; it does not prove our governor safe.

3. Huang and Ontanon, *A Closer Look at Invalid Action Masking in Policy Gradient
   Algorithms*, FLAIRS35(2022), arXiv2006.14171v3.
   https://arxiv.org/abs/2006.14171
   https://doi.org/10.32473/flairs.v35i.130584
   Borrow consistent masked sampling and policy probability evaluation. Our
   service/receiver exclusions are engineered admissibility choices, NOT proven
   invalid-action ground truth or collision-free actions. Mask state/history must
   be logged; applying a new mask during optimization would break accounting.

4. Zhang et al., *Expression might be enough: representing pressure and demand
   for reinforcement learning based traffic signal control*, ICML2022,
   PMLR162:26645-26654.
   https://proceedings.mlr.press/v162/zhang22ah.html
   Borrow focus on control-relevant movement representation, not model size.
   Advanced-MP/MPLight/CoLight are NOT implemented or renamed as H33; native
   phase definitions are not changed to fit another repository.

5. SUMO official documentation, *Why Vehicles are teleporting*.
   https://sumo.dlr.de/docs/Simulation/Why_Vehicles_are_teleporting.html
   Teleports can have different causes and can remove vehicles temporarily.
   Do not infer a single starvation cause from a native teleport count. Preserve
   warnings/reason text, IDs, times, arrivals and unfinished vehicles in fresh
   instrumentation. Do not disable or postpone teleports to manufacture safety.

Novelty boundary: stateful service-aware exploration plus label-urgency input is
an AI-proposed hypothesis, not a verified novel contribution. Publication venue
and acceptance cannot be guaranteed; related methods and matched safe baselines
must be evaluated before a claim. No data from retired/held-out seeds used for fit.
