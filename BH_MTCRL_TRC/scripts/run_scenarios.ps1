# Sequential driver for the scenario sweeps (penetration, aggressive share, demand, surface).
# Each spec is run to completion before the next starts so that the 5 parallel SUMO
# workers do not oversubscribe the 24 logical cores.
$ErrorActionPreference = "Stop"
$root = "I:\OneDrive\博士工作\2.论文\驾驶行为异质性\信号控制\LibSignal-master\BH_MTCRL_TRC"
Set-Location $root
$env:SUMO_HOME = "D:\SUMO\sumo-1.23.1"
$env:PYTHONPATH = "D:\SUMO\sumo-1.23.1\tools"
$py = "D:\Anconda\python.exe"

$specs = @("eval_penetration", "eval_aggressive", "eval_demand", "eval_surface")
foreach ($s in $specs) {
    $log = "logs\$s.log"
    "[$(Get-Date -Format 'HH:mm:ss')] start $s" | Out-File -Append -Encoding utf8 logs\sweeps_driver.log
    & $py scripts\eval_matrix.py --spec "configs\$s.json" --workers 5 *> $log
    "[$(Get-Date -Format 'HH:mm:ss')] done $s (exit $LASTEXITCODE)" | Out-File -Append -Encoding utf8 logs\sweeps_driver.log
}
"[$(Get-Date -Format 'HH:mm:ss')] ALL SWEEPS DONE" | Out-File -Append -Encoding utf8 logs\sweeps_driver.log
