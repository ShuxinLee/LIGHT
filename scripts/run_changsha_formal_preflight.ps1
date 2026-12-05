$ErrorActionPreference = "Continue"

$RepoRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Python = "D:\Anconda\envs\libsignal_bha\python.exe"
$Interface = "traci"
$Network = "changsha4x4"
$Seed = 42
$ThreadNum = 1
$StatusDir = Join-Path $RepoRoot "outputs\behavior_signal_summary"
$RunRoot = Join-Path $RepoRoot "outputs\behavior_signal_formal\changsha"
$LogRoot = Join-Path $RunRoot "preflight_logs"
$StatusPath = Join-Path $StatusDir "changsha_preflight_status.csv"

New-Item -ItemType Directory -Force -Path $StatusDir, $RunRoot, $LogRoot | Out-Null

$experiments = @(
    [pscustomobject]@{ experiment_id = "1"; experiment_name = "FixedTime"; config = "preflight_changsha_1_fixedtime_signal_only"; prefix = "preflight_changsha_1_fixedtime" },
    [pscustomobject]@{ experiment_id = "2"; experiment_name = "MaxPressure"; config = "preflight_changsha_2_maxpressure_signal_only"; prefix = "preflight_changsha_2_maxpressure" },
    [pscustomobject]@{ experiment_id = "3"; experiment_name = "DQN"; config = "preflight_changsha_3_dqn_signal_only"; prefix = "preflight_changsha_3_dqn" },
    [pscustomobject]@{ experiment_id = "4"; experiment_name = "DQN + Behavior State"; config = "preflight_changsha_4_dqn_behavior_state"; prefix = "preflight_changsha_4_dqn_behavior_state" },
    [pscustomobject]@{ experiment_id = "5"; experiment_name = "DQN + Behavior State + Reward"; config = "preflight_changsha_5_dqn_behavior_state_reward"; prefix = "preflight_changsha_5_dqn_behavior_state_reward" },
    [pscustomobject]@{ experiment_id = "6"; experiment_name = "BHA-DDQN full"; config = "preflight_changsha_6_bha_ddqn_full"; prefix = "preflight_changsha_6_bha_ddqn" }
)

$completedByPrefix = @{}
if (Test-Path $StatusPath) {
    Import-Csv $StatusPath | Where-Object { $_.status -eq "COMPLETED" } | ForEach-Object {
        $completedByPrefix[$_.prefix] = $_
    }
}

function Get-ErrorSummary {
    param([string]$Path)
    if (-not (Test-Path $Path)) { return "" }
    $lines = Get-Content -Path $Path -Tail 60 -ErrorAction SilentlyContinue
    $matches = $lines | Where-Object { $_ -match "Traceback|Error|Exception|KeyError|IndexError|shape|action space|reroute|guidance" }
    if ($matches.Count -eq 0) { return "" }
    return (($matches | Select-Object -Last 8) -join " | ")
}

Push-Location $RepoRoot
Write-Host "[Preflight] Running Changsha readiness check..."
& $Python scripts\check_behavior_data_ready.py --city changsha --network changsha4x4
if ($LASTEXITCODE -ne 0) {
    throw "Readiness check failed. Preflight is not allowed to start."
}

$rows = New-Object System.Collections.Generic.List[object]
foreach ($exp in $experiments) {
    if ($completedByPrefix.ContainsKey($exp.prefix)) {
        Write-Host "[Preflight] Skipping completed run prefix=$($exp.prefix)"
        $rows.Add($completedByPrefix[$exp.prefix])
        continue
    }
    $start = Get-Date
    $logPath = Join-Path $LogRoot "$($exp.prefix).log"
    Write-Host "[Preflight] experiment_id=$($exp.experiment_id) config=$($exp.config) seed=$Seed prefix=$($exp.prefix) start=$($start.ToString('s'))"
    & $Python run.py -t tsc -a $exp.config -w sumo -n $Network --interface $Interface --thread_num $ThreadNum --prefix $exp.prefix --seed $Seed --debug True *> $logPath
    $exitCode = $LASTEXITCODE
    $end = Get-Date
    $runtime = [math]::Round(($end - $start).TotalSeconds, 3)
    $status = if ($exitCode -eq 0) { "COMPLETED" } else { "FAILED" }
    $errorSummary = if ($exitCode -eq 0) { "" } else { Get-ErrorSummary -Path $logPath }
    $sourceOutput = Join-Path $RepoRoot "data\output_data\tsc\sumo_$($exp.config)\$Network\$($exp.prefix)"
    $mirrorOutput = Join-Path $RunRoot $exp.prefix
    if (Test-Path $sourceOutput) {
        Copy-Item -Path $sourceOutput -Destination $mirrorOutput -Recurse -Force
    }
    $rows.Add([pscustomobject]@{
        experiment_id = $exp.experiment_id
        experiment_name = $exp.experiment_name
        config = $exp.config
        seed = $Seed
        prefix = $exp.prefix
        status = $status
        start_time = $start.ToString("s")
        end_time = $end.ToString("s")
        runtime_seconds = $runtime
        log_path = $logPath
        error_summary = $errorSummary
    })
    Write-Host "[Preflight] $($exp.prefix) => $status runtime=${runtime}s log=$logPath"
}

$rows | Export-Csv -Path $StatusPath -NoTypeInformation -Encoding UTF8
Write-Host "[Preflight] Status written to $StatusPath"

$failed = @($rows | Where-Object { $_.status -ne "COMPLETED" })
if ($failed.Count -gt 0) {
    Write-Host "[Preflight] Failed experiments:"
    $failed | Format-Table experiment_id, experiment_name, prefix, error_summary -AutoSize
    Pop-Location
    exit 1
}

Write-Host "[Preflight] All 6 Changsha preflight runs completed."
Pop-Location
exit 0
