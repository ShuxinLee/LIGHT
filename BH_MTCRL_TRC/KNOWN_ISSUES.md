# Known Issues (2026-12-05)
1. Five-second CO2 snapshots multiplied by interval approximate integration. Audit against 1-s rates and mg/s -> kg conversion before carbon claims.
2. Route PPO probabilities: verify collected multinomial/allocation probability matches training likelihood, masks, realized counts and executed assignments. Unresolved; no algorithm change in preparation.
3. Python built-in hash can vary across interpreter processes. PYTHONHASHSEED=42 is set by setup scripts before launch; replace with stable digest only in next algorithm audit.
4. Training horizon 1800 s versus evaluation 3600 s plus clearance changes congestion regime. Demand files retain all 9310 departures; 300-s smoke is not demand completion testing.
5. Route emission factors include uncalibrated proxy assumptions. No measured speed-acceleration-emission surface validates them.
6. Counterfactual critic is insensitive to route action: four states/16 replays, Spearman -0.40, interaction sign agreement 0%, MAE 53.56. See original statistics JSON.
7. Global randomized class assignment underuses real spatial/time heterogeneity. Occupied-cell aggregates are prepared locally; linkage/coverage audit still required.
8. Complete BH-MTCRL underperforms strong baselines in existing independent tests. No superiority claim or paper drafting until performance gate passes.
9. _m24/_m24b historical runs have invalid composition semantics; preserve as failed records, do not pool with _v3.
10. Current default beta_cf=0.5/warmup=3 differs from reported final beta_cf=0.25/warmup=8. Preserve protocol and avoid silent default reuse.
11. Original git root is nested BH_MTCRL_TRC (master, no remote); parent LIGHT snapshot has no .git. Preparation remote branch uses separate fresh clone, preserving local history.
12. Original G: private trajectory drive is unmounted; DBNet D: source absent. AV windows are not raw trajectories.
13. Fields named actual_co2 are derived from travel_oil_l * 2.31 in historical code, not directly measured CO2. Origin of fuel field still requires validation.
14. No clean Linux environment or multiprocess reproducibility validation completed. libsumo absent in tested base Conda; CPU torch is functional.
