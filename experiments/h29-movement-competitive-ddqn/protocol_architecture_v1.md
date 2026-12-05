# H29A Architecture Acceptance, Not a Traffic Screening Protocol

Human authorization: redesign the algorithm rather than extend the failed branch.
Scope: pure runtime-order layout and neural Q architecture; synthetic unit fixtures
only. No data fitting, traffic simulation, checkpoint evaluation or policy training.

The frozen architecture settings are `prototype_settings_v1.json`. The falsifiable
engineering claim is that one small shared movement-competition network can
represent the existing four phase actions at all sixteen nodes without grid-example
mapping assumptions, and can exactly isolate an optional zero-initialized behavior
input under the same parameter budget.

Before calling this an executable traffic controller, every condition must hold:

1. Layout preserves native runtime action order and permitted lane links, without
   simulator writes, a hand-copied lane order, duplicate movement assignment or
   changing the phase definitions.
2. Q network supports arbitrary movement/phase order, padding and a one-phase
   fixture. Padding cannot change valid action values; padded actions cannot win.
3. Both arms have exactly2222 parameters and initially identical Q values for
   arbitrary finite optional behavior input under identical weights.
4. Enabled behavior receives a finite nonzero gradient; disabled behavior is
   never read and its input columns have zero gradients. Missing labels fall back
   to the neutral representation without making the traffic-only arm fail.
5. Nonfinite traffic, enabled malformed behavior and invalid action maps fail
   loudly. One synthetic optimizer update remains finite and changes Q values.
6. All previous traffic algorithms and source inputs remain unchanged. Tests
   are not promoted into results about queue, delay, optimality or behavior value.

Architecture test command:

```bash
python -m unittest discover -s tests -p test_h29_movement_competition.py -v
```

This command consumes no traffic seeds. It must not run B24-B28 or H24-H28 again.
Retired heldouts, including841-843,1611/1612,1633/1634 and1673/1674, cannot tune
the new model. Formal1701-1705 remain unread and are not silently reassigned.

Passing authorizes **only runtime source/movement attribution and matched-reward
integration work**. The collector, agent/replay schedule, safety limits, fresh
smoke seeds, paired train/test budgets, output uniqueness, controller locking,
analysis arithmetic and promotion/termination rules need a separate frozen
execution protocol before launching a simulator. No automatic training follows.

The next substantive experiment must measure actual control, not substitute
headway prediction for control again. Source mapping and real-update smoke are
engineering prerequisites, not new open-ended service identification studies.
