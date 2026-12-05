$ErrorActionPreference = "Stop"

wsl.exe -e bash /home/lee/LibSignal-master-codex/scripts/autoscale_algorithm_screening_50ep_wsl.sh `
  --target_parallel 5 `
  --max_add_per_check 1 `
  --interval_seconds 600 `
  --cpu_load_limit_factor 2.00 `
  --min_mem_available_pct 25 `
  --max_gpu_mem_pct 80 `
  --max_gpu_util_pct 90
