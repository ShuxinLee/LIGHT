$ErrorActionPreference = "Continue"

$RepoRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Python = "D:\Anconda\envs\libsignal_bha\python.exe"
$Interface = "traci"
$Network = "changsha4x4"
$Seeds = @(42, 43, 44)
$ThreadNum = 1
$StatusDir = Join-Path $RepoRoot "outputs\behavior_signal_summary"
$RunRoot = Join-Path $RepoRoot "outputs\behavior_signal_formal\changsha"
$LogRoot = Join-Path $RunRoot "formal_logs"
$StatusPath = Join-Path $StatusDir "formal_changsha_run_status.csv"

New-Item -ItemType Directory -Force -Path $StatusDir, $RunRoot, $LogRoot | Out-Null

$experiments = @(
    [pscustomobject]@{ experiment_id = "1"; experiment_name = "FixedTime"; config = "exp_changsha_1_fixedtime_signal_only"; prefix_base = "formal_changsha_1_fixedtime" },
    [pscustomobject]@{ experiment_id = "2"; experiment_name = "MaxPressure"; config = "exp_changsha_2_maxpressure_signal_only"; prefix_base = "formal_changsha_2_maxpressure" },
    [pscustomobject]@{ experiment_id = "3"; experiment_name = "DQN"; config = "exp_changsha_3_dqn_signal_only"; prefix_base = "formal_changsha_3_dqn" },
    [pscustomobject]@{ experiment_id = "4"; experiment_name = "DQN + Behavior State"; config = "exp_changsha_4_dqn_behavior_state"; prefix_base = "formal_changsha_4_dqn_behavior_state" },
    [pscustomobject]@{ experiment_id = "5"; experiment_name = "DQN + Behavior State + Reward"; config = "exp_changsha_5_dqn_behavior_state_reward"; prefix_base = "formal_changsha_5_dqn_behavior_state_reward" },
    [pscustomobject]@{ experiment_id = "6"; experiment_name = "BHA-DDQN full"; config = "exp_changsha_6_bha_ddqn_full"; prefix_base = "formal_changsha_6_bha_ddqn" }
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
    $lines = Get-Content -Path $Path -Tail 80 -ErrorAction SilentlyContinue
    $matches = $lines | Where-Object { $_ -match "Traceback|Error|Exception|KeyError|IndexError|shape|action space|reroute|guidance" }
    if ($matches.Count -eq 0) { return "" }
    return (($matches | Select-Object -Last 10) -join " | ")
}

Push-Location $RepoRoot
Write-Host "[Formal] Running Changsha readiness check..."
& $Python scripts\check_behavior_data_ready.py --city changsha --network changsha4x4
if ($LASTEXITCODE -ne 0) {
    throw "Readiness check failed. Formal Changsha training is not allowed to start."
}

$rows = New-Object System.Collections.Generic.List[object]
foreach ($seed in $Seeds) {
    foreach ($exp in $experiments) {
        $prefix = "$($exp.prefix_base)_seed$seed"
        if ($completedByPrefix.ContainsKey($prefix)) {
            Write-Host "[Formal] Skipping completed run prefix=$prefix"
            $rows.Add($completedByPrefix[$prefix])
            continue
        }
        $start = Get-Date
        $logPath = Join-Path $LogRoot "$prefix.log"
        Write-Host "[Formal] experiment_id=$($exp.experiment_id) config=$($exp.config) seed=$seed prefix=$prefix start=$($start.ToString('s'))"
        & $Python run.py -t tsc -a $exp.config -w sumo -n $Network --interface $Interface --thread_num $ThreadNum --prefix $prefix --seed $seed --debug True *> $logPath
        $exitCode = $LASTEXITCODE
        $end = Get-Date
        $runtime = [math]::Round(($end - $start).TotalSeconds, 3)
        $status = if ($exitCode -eq 0) { "COMPLETED" } else { "FAILED" }
        $errorSummary = if ($exitCode -eq 0) { "" } else { Get-ErrorSummary -Path $logPath }
        $sourceOutput = Join-Path $RepoRoot "data\output_data\tsc\sumo_$($exp.config)\$Network\$prefix"
        $mirrorOutput = Join-Path $RunRoot $prefix
        if (Test-Path $sourceOutput) {
            Copy-Item -Path $sourceOutput -Destination $mirrorOutput -Recurse -Force
        }
        $rows.Add([pscustomobject]@{
            experiment_id = $exp.experiment_id
            experiment_name = $exp.experiment_name
            config = $exp.config
            seed = $seed
            prefix = $prefix
            status = $status
            start_time = $start.ToString("s")
            end_time = $end.ToString("s")
            runtime_seconds = $runtime
            log_path = $logPath
            error_summary = $errorSummary
        })
        Write-Host "[Formal] $prefix => $status runtime=${runtime}s log=$logPath"
    }
}

$rows | Export-Csv -Path $StatusPath -NoTypeInformation -Encoding UTF8
Write-Host "[Formal] Status written to $StatusPath"

$failed = @($rows | Where-Object { $_.status -ne "COMPLETED" })
if ($failed.Count -gt 0) {
    Write-Host "[Formal] Failed experiments:"
    $failed | Format-Table experiment_id, experiment_name, prefix, error_summary -AutoSize
    Pop-Location
    exit 1
}

Write-Host "[Formal] All 18 Changsha formal runs completed."
Pop-Location
exit 0
