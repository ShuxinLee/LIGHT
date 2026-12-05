# H29 Primary-Source Literature and Transfer Boundaries

Access date: 2026-10-04. Literature is evidence for mechanisms, not local gains.

| Verified publication | Source | Useful element | Boundary |
| --- | --- | --- | --- |
| Zhang et al., ICML 2022, Expression might be enough: representing pressure and demand for reinforcement learning based traffic signal control, PMLR162:26645-26654 | https://proceedings.mlr.press/v162/zhang22ah.html | Separates queued pressure and effective moving demand; Advanced-XLight representation template | Older but directly relevant original proceedings. Our four-phase Double-DQN adaptation is not its official implementation or a transferred performance guarantee. |
| Hoang, Walton and Vu, TRC167 (2024),104832, Optimal decentralized signal control for platooning in connected vehicle networks | https://research.monash.edu/en/publications/optimal-decentralized-signal-control-for-platooning-in-connected-/ ; https://doi.org/10.1016/j.trc.2024.104832 | Uses platoon speed/position and other attributes in pressure-based signal decisions | Author institutional metadata/abstract verified. Full derivation not audited here. Its throughput theorem and learned weights are not transplanted. No vehicle trajectory control is added. |
| Wang et al., Nature Communications15 (2024),1306, Traffic light optimization with low penetration rate vehicle trajectory data | https://www.nature.com/articles/s41467-024-45427-4 | Explicit traffic-state estimation connects trajectories with signal optimization | This paper ignores heterogeneous driving behavior in its stochastic point-queue simplification. It is NOT evidence that driving-style labels improve our controller; fixed-time retiming differs from our phase-only actions. |
| Li et al., ICML2025, RobustLight: Improving Robustness via Diffusion Reinforcement Learning for Traffic Signal Control, PMLR267:36192-36214 | https://proceedings.mlr.press/v267/li25cs.html | Addresses missing/attacked traffic observations | Not selected: observation attack recovery is not the diagnosed failure. Do not add diffusion for venue prestige. |

A search result for TRC2024 DOI10.1016/j.trc.2024.104528 was inaccessible at the
publisher (HTTP403). It does not supply unverified algorithm details to this
design. Joint vehicle-platoon/trajectory optimization papers are not adopted
because vehicle control violates the current signal-only boundary.

The selected design is deliberately smaller than graph, diffusion, language-model
or multi-level trajectory-control alternatives. No unseen 2026 paper is called
accepted, and no reported paper improvement is presented as a repository result.
