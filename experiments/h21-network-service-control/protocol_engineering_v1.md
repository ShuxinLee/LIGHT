# H21 engineering gate, registered before implementation

Budget: CPU unit tests only this round, seeds901/902, at most5optimizer steps
per test. No SUMO, model-selection data, new route/demand or formal training.
Hypotheses: service prediction is nonnegative and trainable; simultaneous movement
flows preserve vehicle mass and never exceed source vehicles/destination storage;
joint search can respond to neighbor-coupled costs and never increase its initial
sequence cost. Invalid/nonfinite input must fail. Failure blocks online smoke.

Expected controls: red effective time0=>no discharge; downstream storage full=>
no inflow; competing movements share source/destination budgets; sink export
is explicitly conserved. Test learning/behavior gradient only on synthetic arrays
and label it numerical engineering validation, not behavior classification or traffic
benefit. Search includes existing plan, deterministic tie handling, bounded sweeps.

Next registration must freeze a movement-label/reward-replay audit, new collection
seeds not841-843, budget, masks and exact evaluator equivalence before simulation.
No long training from these toy tests. No auxiliary reward changes. Resume autonomous
research on H21; do not resume stopped H20 variants. Final10%test remains independent.
