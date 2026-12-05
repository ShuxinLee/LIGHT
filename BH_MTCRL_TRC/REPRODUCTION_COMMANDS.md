Windows (from BH_MTCRL_TRC):
```powershell
$env:PATH = "D:\Anconda;D:\Anconda\Library\bin;D:\SUMO\sumo-1.23.1\bin;" + $env:PATH
$env:SUMO_HOME = "D:\SUMO\sumo-1.23.1"
$env:PYTHONHASHSEED = "42"
& D:\Anconda\python.exe scripts/preflight.py
& D:\Anconda\python.exe scripts/preparation_smoke.py
```
Smoke uses seed 987, 300 s, zero clearance and one independent PPO/MAPPO episode. Execution validation only; 9310 demand file is retained, so most departures lie beyond the smoke horizon. Full baseline evaluation commands remain in original README; do not launch formal training during preparation.
