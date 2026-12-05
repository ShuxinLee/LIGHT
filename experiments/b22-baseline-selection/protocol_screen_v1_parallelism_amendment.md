# B22 screen v1 parallelism amendment

Recorded before the additional worker starts on 2026-09-15. The user explicitly
requested increased parallel execution. All scientific settings, configs, seeds,
metrics and advancement rules in `protocol_screen_v1.md` remain unchanged.

Measured state before the amendment: two DQN children running at about one CPU core
each; WSL available memory about18GB, swap used0, GPU memory1.56/16.30GB and GPU
utilization4%. The allowed actual concurrency is increased from2 to3.

The running controller's thread pool cannot be resized safely. Exactly one sidecar
worker may claim `b22_shared_ppo_lc_screen_s1113`, the final task in the registered
queue. Its output/config/log are already unique and frozen. The main controller has
eleven learned runs ahead of that queue position, so the sidecar is expected to
complete before the original future reaches it; once status is COMPLETED, the main
controller's existing `execute` entry skips it. No second controller is created.

The sidecar must verify PENDING state, original registration hashes and exactly two
active screen children before claim. It writes a separate registration/decision.
If it fails, preserve its logs and do not launch another sidecar without audit.
Never exceed three actual children. This operational amendment does not change the
comparison budget and does not authorize selecting results early.
