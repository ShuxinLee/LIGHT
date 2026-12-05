$ErrorActionPreference = "Continue"

$RepoRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Python = "D:\Anconda\envs\libsignal_bha_gpu\python.exe"
$Interface = "traci"
$Network = "changsha4x4"
$ThreadNum = 1
$RunRoot = Join-Path $RepoRoot "outputs\behavior_signal_formal_gpu\changsha"
$LogRoot = Join-Path $RunRoot "gpu_smoke_logs"
New-Item -ItemType Directory -Force -Path $RunRoot, $LogRoot | Out-Null

Push-Location $RepoRoot
Write-Host "[GPU Smoke] Checking CUDA in libsignal_bha_gpu..."
& $Python -c "import torch; print('torch_version=' + str(torch.__version__)); print('cuda_available=' + str(torch.cuda.is_available())); print('gpu_name=' + (torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA')); raise SystemExit(0 if torch.cuda.is_available() else 2)"
if ($LASTEXITCODE -ne 0) {
    Write-Host "[GPU Smoke] CUDA is not available. GPU smoke is skipped/blocked."
    Pop-Location
    exit 2
}

$runs = @(
    [pscustomobject]@{ name = "DQN"; config = "exp_changsha_gpu_smoke_3_dqn"; prefix = "gpu_smoke_changsha_3_dqn" },
    [pscustomobject]@{ name = "BHA-DDQN"; config = "exp_changsha_gpu_smoke_6_bha_ddqn"; prefix = "gpu_smoke_changsha_6_bha_ddqn" }
)

$failed = New-Object System.Collections.Generic.List[object]
foreach ($run in $runs) {
    $logPath = Join-Path $LogRoot "$($run.prefix).log"
    Write-Host "[GPU Smoke] Running $($run.name) config=$($run.config) prefix=$($run.prefix)"
    & $Python run.py -t tsc -a $run.config -w sumo -n $Network --interface $Interface --thread_num $ThreadNum --prefix $run.prefix --seed 42 --debug True *> $logPath
    $exitCode = $LASTEXITCODE
    $sourceOutput = Join-Path $RepoRoot "data\output_data\tsc\sumo_$($run.config)\$Network\$($run.prefix)"
    $mirrorOutput = Join-Path $RunRoot $run.prefix
    if (Test-Path $sourceOutput) {
        Copy-Item -Path $sourceOutput -Destination $mirrorOutput -Recurse -Force
    }
    if ($exitCode -ne 0) {
        $tail = if (Test-Path $logPath) { (Get-Content $logPath -Tail 60 -ErrorAction SilentlyContinue) -join " | " } else { "" }
        $failed.Add([pscustomobject]@{ name = $run.name; prefix = $run.prefix; log_path = $logPath; error = $tail })
        Write-Host "[GPU Smoke] FAILED $($run.prefix) log=$logPath"
    } else {
        Write-Host "[GPU Smoke] COMPLETED $($run.prefix) log=$logPath"
    }
}

if ($failed.Count -gt 0) {
    $failed | Format-Table name, prefix, log_path -AutoSize
    Pop-Location
    exit 1
}

Write-Host "[GPU Smoke] All GPU smoke runs completed."
Pop-Location
exit 0

