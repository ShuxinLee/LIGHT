# H29B Pre-Run Engineering Check

Source-only review and 33 focused tests passed before any fresh traffic execution.
WSL tc_cu128 Python tests finished in 2.046s. Compilation also passed. The test
seed0 uses synthetic software tensors, not traffic simulation or heldout data.

Scope: the existing World and CustomRewardGenerator are imported unchanged.
No original agent/world/trainer or net/route/vType has been edited. New runner
calls World.step with 16 existing actions. Signal transitions remain native.
Source access to full vehicle routes is confined to equality auditing, not
feature construction or action choice. Features read current next-TLS identity,
lane position/speed/acceleration/leader gap and current receiving lane counts.
No future demand, fixed-headway coefficient or startup-time fit is used.

Tests cover frozen architecture (19), causal current approach, fractionally
conserved missing-movement attribution, known-but-unrepresented exclusion,
current lane mismatch rejection, unknown style, absent class/gap, centered motion,
reward algebra/clipping, four-phase order, batch padding, PFRL true update and
evaluation freeze, equal initial Q and neutral feature invariance (14).

PFRL implementation inspected locally: online argmax with target Q evaluation;
batch_observe increments one transition per node; replay stores distinct env_id;
fixed-horizon truncation reset is not terminal. Registered warmup64/interval16
produces 27 updates from 480 transitions in the software fixture. Real traffic
must independently confirm that, gradients, 16-node mapping and safety.

Prelaunch actual resource query: no active experiment/controller/SUMO process,
WSL available18977MiB, swap0, GPU1584/16303MiB util0. Account shared remaining87%
short and50%weekly; these are not task costs. Two CPU workers are within the
registered limit. The absolute WSL nvidia-smi path works; the launcher emits
its preexisting proxy warning, unrelated to traffic/learner failures.

Protocol/settings are frozen before generated config/source/net/route/library
hash registration. This pre-run check is not a claim of runtime mapping PASS,
control benefit, strongest-baseline selection or final10% acceptance.
