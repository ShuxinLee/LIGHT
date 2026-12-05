# Heuristics

## HE01: Isolate prediction supervision from policy manipulation
- Rationale: learn queue targets through supervised gradients and detach the
  prediction pathway from PPO gradients; test whether this improves forecast fidelity.
- Provenance: ai-suggested
- Sensitivity: high; forecast accuracy and off-support action estimates remain risks.
- Code ref: ../../../agent/behavior_queue_dynamics_ppo.py

## HE02: Use the existing output-path API
- Rationale: deriving the same path as the runtime avoids a status-to-artifact
  mismatch. Four original incorrect status paths were retained before correction.
- Provenance: ai-executed
- Sensitivity: low for this smoke; runtime path conventions remain authoritative.
- Code ref: ../../../scripts/run_dbh_h18_smoke.py; ../../../utils/logger.py
