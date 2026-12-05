# H24 literature-driven redesign (2026-10-04)

## Evidence and scope

These are verified original sources, not recommendations inferred from venue
prestige. Reported gains in these papers are not results of this project. An
arXiv submission is not treated as a confirmed conference publication. Publisher
access failures are recorded rather than replaced with invented methods.

| Method | Verified source/status | Relevant mechanism | Decision for this project |
| --- | --- | --- | --- |
| C-MP | [Author manuscript](https://arxiv.org/pdf/2407.01421); TRB 200 (2025), 103308, [DOI](https://doi.org/10.1016/j.trb.2025.103308); publisher full text inaccessible in this audit | Speeds distinguish arriving/departing platoons in pressure decisions | Borrow the need to model moving arrivals, not only stopped queues. No stability theorem is transferred to our model. |
| hCAFE | [AAAI 2026 official paper](https://ojs.aaai.org/index.php/AAAI/article/view/40939), 36207-36216 | Configuration-aware flow estimates account for both ends of a link and finite storage | Primary new design inspiration: explicitly propagate link inflow, outflow and receiving capacity. Our phase-action solver is not a reproduction of its PDDL+ configuration solver. |
| HyLight | [Author institution record](https://pure.kaist.ac.kr/en/publications/hybrid-approach-for-coordinated-traffic-signal-control-capturing-/), TRC 188 (2026), 105718 | Offset and phase-split interdependence; phase statistics | Supports network coordination motivation. Direct transplantation rejected because its actions and reward differ from the frozen setting. |
| FuzzyLight | [KDD 2025 author manuscript and publication metadata](https://arxiv.org/html/2501.15820v1), DOI 10.1145/3690624.3709393 | Two-stage phase selection and learned duration, sensor robustness | Relevant reference; direct reproduction is not a matched phase-only baseline because it learns duration. No duration action added. |
| RobustLight | [ICML 2025 official proceedings](https://proceedings.mlr.press/v267/li25cs.html) | Diffusion-based restoration of attacked/missing observations | Not the next candidate: missing/noisy sensing is not the established failure mechanism. Keep as future coverage robustness reference. |
| VLMLight | [NeurIPS 2025 official proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3849b5861dcaeaf4758eef0979a98cc6-Abstract-Conference.html) | Vision-language safety meta-control | Not the next candidate: different sensing, special-event scope and inference budget. Do not add an LLM to numerical phase control without causal evidence. |
| X-Light | [IJCAI 2024 official proceedings](https://www.ijcai.org/proceedings/2024/11) | Neighbor trajectories and cross-city meta-learning | Cross-city evidence is unavailable here. Do not claim its transfer capability for a single network. |
| G2P-XLight | [Author preprint](https://arxiv.org/html/2503.20205v1), March 2025; accepted top-conference status NOT VERIFIED | Action-relevant upstream/downstream phase representation | Useful representation reference only. Not labelled ICML or another accepted venue. |

## Failure synthesis from local evidence

1. H22 establishes differences in controlled-synthetic discharge headway, not a
   demonstrated signal-control advantage or field calibration.
2. H23 static required-green-time/PPO rank fusion worsened queue by 0.090847% and
   dimensionless delay by 0.366473%, with one extra teleport. The modified action
   reached only a median one of sixteen intersections. This direction is closed.
3. A longer queue of slower drivers is not automatically the phase that minimizes
   network cost. Downstream blockage, moving arrivals and opportunity cost matter.
4. B22/B23 have not established a safety-qualified strongest learned baseline.
   Earlier ranks and native cross-agent delay are insufficient for final claims.
5. Replacing an actor by a larger actor, or adding another static behavior vector,
   does not resolve the missing network-action-value mechanism.

## New candidate, not a literature reproduction

H24 is **BH-NMPC: Behavior-Conditioned Network Model Predictive Control**.
It replaces PPO action generation with a finite-storage, mass-conserving network
rollout over existing phase actions. A behavior-neutral version, N-MPC, uses
exactly the same topology, arrivals, solver and budget. The sole behavior
difference is measured headway/startup service parameters. An unchanged native
MaxPressure controller supplies a separate rule baseline.

The proposal is an original, unvalidated adaptation of the physical modelling
principles above. It is neither a new PPO objective nor an already successful
DRL method. No pretrained PPO logits, retired evaluation seeds, diffusion model,
vision-language model or unconstrained architectural search is used.

If the matched behavior ablation fails, a good N-MPC result may support a new
traffic-control backbone but not a driving-behavior contribution. No policy
training is justified by prediction accuracy alone.
