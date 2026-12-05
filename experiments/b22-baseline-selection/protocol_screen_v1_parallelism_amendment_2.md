# B22 screen v1 parallelism amendment 2

Recorded before launch on 2026-09-15 after the user explicitly requested three
additional parallel runs. Scientific settings, configs, seeds, metrics and selection
rules remain exactly those in `protocol_screen_v1.md`.

Observed before launch: three active children (DQN seeds1111/1112 and Shared-PPO-LC
seed1113), WSL available memory16.2GB, swap0, GPU memory1.93/16.30GB. The operational
maximum is raised from3 to6 actual children. No additional main controller is allowed.

Three sidecars may claim only these pre-registered tail tasks:

1. `b22_shared_ppo_lc_screen_s1112`
2. `b22_shared_ppo_lc_screen_s1111`
3. `b22_ppo_lc_screen_s1113`

They are launched sequentially. Each verifies original hashes, PENDING target state,
and fewer than6 active children before claim. Each has a separate lock, registration,
controller log and decision. The original controller skips a target once COMPLETED.
Failure logs are retained and a failed sidecar is not automatically duplicated.

Do not exceed six workers and do not modify any running configuration. If available
WSL memory falls below6GB, swap becomes nonzero, CUDA/OOM/Killed appears, or process
stability deteriorates, stop adding workers and audit before recovery. This amendment
does not authorize early ranking or seed selection.
