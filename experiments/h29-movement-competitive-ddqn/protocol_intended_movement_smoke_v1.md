# H29C Observable Intended-Movement Engineering Smoke

Registered prospectively after the read-only attribution_semantics_v1 audit.
This is a versioned representation correction, not a retrospective H29B PASS.
H29B original and recovery1 remain failed; all logs and frozen sources retained.
The 4115+3537 disagreement vehicle-snapshots ALL reported a native controlled
pair on the same incoming edge as the physical lane, with mass conservation.
No architecture/optimizer/reward/action/net/route/vType/metric change or fit.

## Corrected Contract

Represent currently observable intended next movement, not proof of the future
executed turn or current lane's exact link. Use ONLY the first getNextTLS result,
only when its TLS is this approached node, reported incoming EDGE matches the
current lane's edge, and pair belongs to the unchanged native movement union.
Current physical position/speed/acceleration/leader gap/limit are retained.
Record physical lane, reported pair, same-edge lane disagreement and assignment
type current_tls_intent. No whole route, future demand, best-lanes forecast,
future measured trajectory or executed-turn label enters the state.

Missing/other-node/cross-edge/ambiguous intent uses explicitly marked equal
current-lane-topology fallback. Known same-edge but native-unrepresented intent
is an explicit exclusion. The union remains the existing four-phase topology.
Both arms have identical intention/pooled motion information. Synthetic style
labels remain privileged controlled inputs; unknown => zero behavior block.

## Frozen Fresh Execution

- New engineering seed1811, paired APC-DDQN and BH-APC-DDQN. No rerun of1810.
- One300s training episode +300s greedy no-update evaluation per arm.
- All16 nodes, native4 actions,0.5s ticks,10s control,3s yellow,2222 parameters.
- All learner settings in runtime_smoke_settings_v1_recovery1.json unchanged:
  expected480 transitions/27 updates, CPU, maximum2workers,600s wall timeout.
- New unique output intended_movement_smoke_v1, hash manifest and run names.
- Same stopped queue/dimensionless delay and unchanged Scheme A reward.
- Every original H29B budget, safety, finite value, mass, gradient, reward,
  phase mapping, initial equality and evaluation-freeze gate remains binding.
- New representation-specific availability gate: >=95% assigned mass has exact
  CURRENT FIRST-TLS reported intent verified by same incoming edge and native
  pair; >=90% known labels. This is not the old physical-lane attribution gate
  relabeled as passed. Future executed movement correctness remains unverified.
- Independent raw audit parses net lane-to-edge mapping, verifies membership
  and physical-edge equality, rebuilds all features/reward/metric arithmetic.
- PASS only authorizes separate bounded baseline/behavior-ablation registration.
  No short performance ranking here, no200ep, no retired/formal seeds, no tuning.
  Failure stops this representation; no threshold lowering or silent retries.
