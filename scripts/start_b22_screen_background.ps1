param(
    [string]$Distro = "Ubuntu-20.04",
    [switch]$PrepareOnly
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$drive = $repoRoot.Substring(0, 1).ToLowerInvariant()
$tail = $repoRoot.Substring(2).Replace("\", "/")
$wslRepo = "/mnt/$drive$tail"
$python = "/home/lee/anaconda3/envs/tc_cu128/bin/python"
$runner = "$wslRepo/scripts/run_b22_baseline_screen.py"
if ($PrepareOnly) {
    $command = "cd -- '$wslRepo' && SUMO_HOME=/usr/share/sumo '$python' '$runner' --resume --prepare-only"
} else {
    $command = "cd -- '$wslRepo' && SUMO_HOME=/usr/share/sumo '$python' -u '$runner' --all --resume --max-parallel 2"
}
& wsl.exe -d $Distro -- bash -lc $command
exit $LASTEXITCODE
