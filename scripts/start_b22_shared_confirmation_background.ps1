param(
    [string]$Distro = "Ubuntu-20.04",
    [ValidateRange(1, 3)]
    [int]$MaxParallel = 3,
    [switch]$Resume
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$drive = $repoRoot.Substring(0, 1).ToLowerInvariant()
$tail = $repoRoot.Substring(2).Replace("\", "/")
$wslRepo = "/mnt/$drive$tail"
$python = "/home/lee/anaconda3/envs/tc_cu128/bin/python"
$runner = "$wslRepo/scripts/run_b22_shared_confirmation.py"
$resumeArgument = if ($Resume) { " --resume" } else { "" }
$command = "cd -- '$wslRepo' && SUMO_HOME=/usr/share/sumo '$python' -u '$runner' --all$resumeArgument --max-parallel $MaxParallel"
& wsl.exe -d $Distro -- bash -lc $command
exit $LASTEXITCODE
