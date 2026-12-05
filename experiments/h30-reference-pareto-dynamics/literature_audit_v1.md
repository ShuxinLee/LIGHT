# H30 primary-source mechanism audit

Accessed2026-10-06. Citations motivate mechanisms; reported paper outcomes
and their theoretical guarantees are NOT local experiment results.

## Baseline-referenced policy improvement

Laroche, Trichelair and Remi Tachet Des Combes(2019), Safe Policy Improvement
with Baseline Bootstrapping, ICML/PMLR97:3652-3661.
https://proceedings.mlr.press/v97/laroche19a.html
Original proceedings abstract verified: batch policy improvement retains a
baseline in uncertain state-action regions. Transfer: explicit abstention
instead of unconditional learned actions. H30 is NOT SPIBB or its finite-MDP
proof; empirical paired-regression error envelopes do not inherit its guarantees.

## Joint multi-agent reference actions

Bianchi, Zorzi, Castellini, Simao, Spaan and Farinelli(2024), Scalable Safe Policy
Improvement for Factored Multi-Agent MDPs, ICML/PMLR235:3952-3973.
https://proceedings.mlr.press/v235/bianchi24b.html
Original proceedings abstract verified: factorized transitions/value and
constrained joint action selection scale baseline bootstrapping to multi-agent
settings; evaluated on SysAdmin/UAV domains. Transfer: never equate separately
accepted local phase changes to a safe joint network action. H30's small
coordinate candidate search is not their Max-Plus/MCTS algorithm or theorem.

## Moving demand alongside queues

Zhang, Wu, Shen, Lu, Du and Wu(2022), Expression might be enough: representing
pressure and demand for reinforcement learning based traffic signal control,
ICML/PMLR162:26645-26654.
https://proceedings.mlr.press/v162/zhang22ah.html
https://proceedings.mlr.press/v162/zhang22ah/zhang22ah.pdf
Original full paper inspected. It combines effective moving demand and queued
pressure. Transfer: current moving traffic remains common input to BOTH arms.
Its positive experiments do not show driving-style labels add information here.

## Trajectory attributes and signal control

Hoang, Walton and Vu(2024), Optimal decentralized signal control for platooning
in connected vehicle networks, Transportation Research Part C167:104832.
https://doi.org/10.1016/j.trc.2024.104832
https://research.monash.edu/en/publications/optimal-decentralized-signal-control-for-platooning-in-connected-/
Author institutional metadata and abstract verified; full derivation unavailable
through publisher access. It uses platoon delay/speed/position in pressure.
Transfer: movement-dependent traffic response rather than style-specific fixed
service rates. No stability theorem, weights or numeric improvement transferred.

Capacity-aware back-pressure, IEEE TCNS2(2):164-173(2015), DOI
10.1109/TCNS.2014.2378871, https://arxiv.org/abs/1309.6484, verified primary
abstract. It motivates finite receiving capacity. H30 does not reproduce its
normalized pressure formula or guarantee spillback absence.

## Alternatives explicitly rejected, not silently scanned

1. More style startup/headway fits: closed H24-H28 transfer failure.
2. Larger direct Q, PPO-logit or neural gate: no evidence addressing joint
   queue/delay tradeoff or teleport failures; H29 is closed.
3. Diffusion/LLM/attention: no identified perception problem requiring them.
4. Select unsafe PPO alone as easy comparator: invalid final acceptance.
5. Change reward, phase duration or demand to force a target: outside scope.

Selected hypothesis is constrained action-dependent response modeling plus
reference fallback. Novelty and practical value remain to be demonstrated,
not justified by the prestige of any cited venue.
