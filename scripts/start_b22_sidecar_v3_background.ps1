param(
    [Parameter(Mandatory = $true)]
    [string]$Target,
    [string]$Distro = "Ubuntu-20.04"
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$drive = $repoRoot.Substring(0, 1).ToLowerInvariant()
$tail = $repoRoot.Substring(2).Replace("\", "/")
$wslRepo = "/mnt/$drive$tail"
$python = "/home/lee/anaconda3/envs/tc_cu128/bin/python"
$runner = "$wslRepo/scripts/run_b22_screen_sidecar_v3.py"
$command = "cd -- '$wslRepo' && SUMO_HOME=/usr/share/sumo '$python' -u '$runner' --target '$Target'"
& wsl.exe -d $Distro -- bash -lc $command
exit $LASTEXITCODE
