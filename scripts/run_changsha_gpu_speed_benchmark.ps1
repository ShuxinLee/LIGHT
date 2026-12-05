$ErrorActionPreference = "Continue"

$RepoRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Python = "D:\Anconda\envs\libsignal_bha_gpu\python.exe"
$Interface = "traci"
$Network = "changsha4x4"
$ThreadNum = 1
$RunRoot = Join-Path $RepoRoot "outputs\behavior_signal_formal_gpu\changsha"
$LogRoot = Join-Path $RunRoot "gpu_benchmark_logs"
$SummaryDir = Join-Path $RepoRoot "outputs\behavior_signal_summary"
$BenchmarkCsv = Join-Path $SummaryDir "changsha_gpu_speed_benchmark.csv"
New-Item -ItemType Directory -Force -Path $RunRoot, $LogRoot, $SummaryDir | Out-Null

function Get-GpuInfo {
    param([string]$PythonPath)
    $code = "import torch, json; print(json.dumps({'torch_version': str(torch.__version__), 'cuda_available': bool(torch.cuda.is_available()), 'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA'}))"
    try {
        $json = & $PythonPath -c $code
        return $json | ConvertFrom-Json
    } catch {
        return [pscustomobject]@{ torch_version = ""; cuda_available = $false; gpu_name = "NO CUDA" }
    }
}

Push-Location $RepoRoot
$gpuInfo = Get-GpuInfo -PythonPath $Python
$rows = New-Object System.Collections.Generic.List[object]
$runs = @(
    [pscustomobject]@{ experiment = "DQN"; config = "exp_changsha_gpu_benchmark_3_dqn"; prefix = "gpu_benchmark_changsha_3_dqn"; episodes = 5; steps = 3600 },
    [pscustomobject]@{ experiment = "BHA-DDQN"; config = "exp_changsha_gpu_benchmark_6_bha_ddqn"; prefix = "gpu_benchmark_changsha_6_bha_ddqn"; episodes = 5; steps = 3600 }
)

if (-not $gpuInfo.cuda_available) {
    foreach ($run in $runs) {
        $rows.Add([pscustomobject]@{
            experiment = $run.experiment
            episodes = $run.episodes
            steps = $run.steps
            device = "cpu_fallback"
            runtime_seconds = ""
            seconds_per_episode = ""
            seconds_per_step = ""
            cuda_available = $false
            gpu_name = $gpuInfo.gpu_name
            status = "SKIPPED_CUDA_UNAVAILABLE"
            log_path = ""
        })
    }
    $rows | Export-Csv -Path $BenchmarkCsv -NoTypeInformation -Encoding UTF8
    Write-Host "[GPU Benchmark] CUDA unavailable; wrote skipped benchmark rows to $BenchmarkCsv"
    Pop-Location
    exit 2
}

foreach ($run in $runs) {
    $logPath = Join-Path $LogRoot "$($run.prefix).log"
    $start = Get-Date
    Write-Host "[GPU Benchmark] Running $($run.experiment) config=$($run.config) prefix=$($run.prefix)"
    & $Python run.py -t tsc -a $run.config -w sumo -n $Network --interface $Interface --thread_num $ThreadNum --prefix $run.prefix --seed 42 --debug True *> $logPath
    $exitCode = $LASTEXITCODE
    $end = Get-Date
    $runtime = [math]::Round(($end - $start).TotalSeconds, 3)
    $sourceOutput = Join-Path $RepoRoot "data\output_data\tsc\sumo_$($run.config)\$Network\$($run.prefix)"
    $mirrorOutput = Join-Path $RunRoot $run.prefix
    if (Test-Path $sourceOutput) {
        Copy-Item -Path $sourceOutput -Destination $mirrorOutput -Recurse -Force
    }
    $rows.Add([pscustomobject]@{
        experiment = $run.experiment
        episodes = $run.episodes
        steps = $run.steps
        device = "cuda"
        runtime_seconds = $runtime
        seconds_per_episode = [math]::Round($runtime / [double]$run.episodes, 6)
        seconds_per_step = [math]::Round($runtime / ([double]$run.episodes * [double]$run.steps), 9)
        cuda_available = $true
        gpu_name = $gpuInfo.gpu_name
        status = if ($exitCode -eq 0) { "COMPLETED" } else { "FAILED" }
        log_path = $logPath
    })
}

$rows | Export-Csv -Path $BenchmarkCsv -NoTypeInformation -Encoding UTF8
Write-Host "[GPU Benchmark] Wrote $BenchmarkCsv"
$failed = @($rows | Where-Object { $_.status -ne "COMPLETED" })
Pop-Location
$exitCode = if ($failed.Count -eq 0) { 0 } else { 1 }
exit $exitCode
