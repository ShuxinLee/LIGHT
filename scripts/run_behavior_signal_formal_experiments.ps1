param(
    [string]$Python = "D:\Anconda\envs\libsignal_bha\python.exe",
    [string]$Task = "tsc",
    [string]$World = "sumo",
    [string]$Network = "sumo1x1",
    [string]$Interface = "traci",
    [int]$ThreadNum = 1,
    [int[]]$Seeds = @(42, 43, 44),
    [string]$Debug = "True",
    [string]$FormalOutputDir = "outputs\behavior_signal_formal"
)

$ErrorActionPreference = "Continue"

if ($Interface -ne "traci") {
    Write-Host "[WARN] Formal behavior-signal experiments are frozen for traci by default. Requested Interface=$Interface"
}

if (-not (Test-Path $Python)) {
    Write-Host "[FAIL] Required libsignal_bha Python was not found: $Python"
    exit 1
}

New-Item -ItemType Directory -Force -Path $FormalOutputDir | Out-Null

Write-Host "Checking behavior data readiness before formal experiments..."
& $Python "scripts/check_behavior_data_ready.py"
if ($LASTEXITCODE -ne 0) {
    Write-Host "[FAIL] Behavior data is not ready. Formal training is blocked."
    Write-Host "See outputs\behavior_signal_summary\behavior_data_check_report.txt"
    exit 1
}

$experiments = @(
    @{ Name = "1_fixedtime_signal_only"; Agent = "exp_1_fixedtime_signal_only"; PrefixTemplate = "formal_1_fixedtime_seed{0}"; Entry = "scripts/run_tsc_drop_load_test.py" },
    @{ Name = "2_maxpressure_signal_only"; Agent = "exp_2_maxpressure_signal_only"; PrefixTemplate = "formal_2_maxpressure_seed{0}"; Entry = "scripts/run_tsc_drop_load_test.py" },
    @{ Name = "3_dqn_signal_only"; Agent = "exp_3_dqn_signal_only"; PrefixTemplate = "formal_3_dqn_seed{0}"; Entry = "run.py" },
    @{ Name = "4_dqn_behavior_state"; Agent = "exp_4_dqn_behavior_state"; PrefixTemplate = "formal_4_dqn_behavior_state_seed{0}"; Entry = "run.py" },
    @{ Name = "5_dqn_behavior_state_reward"; Agent = "exp_5_dqn_behavior_state_reward"; PrefixTemplate = "formal_5_dqn_behavior_state_reward_seed{0}"; Entry = "run.py" },
    @{ Name = "6_bha_ddqn_full"; Agent = "exp_6_bha_ddqn_full"; PrefixTemplate = "formal_6_bha_ddqn_seed{0}"; Entry = "run.py" }
)

$successes = New-Object System.Collections.Generic.List[string]
$failures = New-Object System.Collections.Generic.List[string]

Write-Host "Running behavior signal formal experiments serially."
Write-Host "Python=$Python"
Write-Host "Interface=$Interface Network=$Network ThreadNum=$ThreadNum Seeds=$($Seeds -join ',')"

foreach ($seed in $Seeds) {
    foreach ($experiment in $experiments) {
        $prefix = [string]::Format($experiment.PrefixTemplate, $seed)
        $logFile = Join-Path $FormalOutputDir "$prefix.log"

        Write-Host "============================================================"
        Write-Host "Experiment: $($experiment.Name)"
        Write-Host "Agent key: $($experiment.Agent)"
        Write-Host "Seed: $seed"
        Write-Host "Prefix: $prefix"
        Write-Host "Log: $logFile"

        & $Python $experiment.Entry `
            -t $Task `
            -a $experiment.Agent `
            -w $World `
            -n $Network `
            --interface $Interface `
            --thread_num $ThreadNum `
            --prefix $prefix `
            --seed $seed `
            --debug $Debug *> $logFile

        if ($LASTEXITCODE -eq 0) {
            $successes.Add("$($experiment.Name) seed=$seed")
            Write-Host "[OK] $($experiment.Name) seed=$seed"
        } else {
            $message = "$($experiment.Name) seed=$seed exit_code=$LASTEXITCODE log=$logFile"
            $failures.Add($message)
            Write-Host "[FAIL] $message"
        }
    }
}

Write-Host "============================================================"
Write-Host "Successes:"
if ($successes.Count -eq 0) {
    Write-Host "  None"
} else {
    foreach ($item in $successes) {
        Write-Host "  $item"
    }
}

Write-Host "Failures:"
if ($failures.Count -eq 0) {
    Write-Host "  None"
} else {
    foreach ($item in $failures) {
        Write-Host "  $item"
    }
}

if ($failures.Count -gt 0) {
    exit 1
}
