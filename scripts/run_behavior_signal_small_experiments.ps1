param(
    [string]$Python = "python",
    [string]$Task = "tsc",
    [string]$World = "sumo",
    [string]$Network = "sumo1x1",
    [string]$Interface = "traci",
    [int]$ThreadNum = 1,
    [int]$Seed = 42,
    [string]$Debug = "True"
)

$ErrorActionPreference = "Continue"

$experiments = @(
    @{ Name = "1_fixedtime_signal_only"; Agent = "exp_1_fixedtime_signal_only"; Prefix = "small_1_fixedtime"; Config = "configs/tsc/exp_1_fixedtime_signal_only.yml"; Entry = "scripts/run_tsc_drop_load_test.py" },
    @{ Name = "2_maxpressure_signal_only"; Agent = "exp_2_maxpressure_signal_only"; Prefix = "small_2_maxpressure"; Config = "configs/tsc/exp_2_maxpressure_signal_only.yml"; Entry = "scripts/run_tsc_drop_load_test.py" },
    @{ Name = "3_dqn_signal_only"; Agent = "exp_3_dqn_signal_only"; Prefix = "small_3_dqn"; Config = "configs/tsc/exp_3_dqn_signal_only.yml"; Entry = "run.py" },
    @{ Name = "4_dqn_behavior_state"; Agent = "exp_4_dqn_behavior_state"; Prefix = "small_4_dqn_behavior_state"; Config = "configs/tsc/exp_4_dqn_behavior_state.yml"; Entry = "run.py" },
    @{ Name = "5_dqn_behavior_state_reward"; Agent = "exp_5_dqn_behavior_state_reward"; Prefix = "small_5_dqn_behavior_state_reward"; Config = "configs/tsc/exp_5_dqn_behavior_state_reward.yml"; Entry = "run.py" },
    @{ Name = "6_bha_ddqn_full"; Agent = "exp_6_bha_ddqn_full"; Prefix = "small_6_bha_ddqn"; Config = "configs/tsc/exp_6_bha_ddqn_full.yml"; Entry = "run.py" }
)

$successes = New-Object System.Collections.Generic.List[string]
$failures = New-Object System.Collections.Generic.List[string]

Write-Host "Running behavior signal small experiments serially."
Write-Host "Interface=$Interface Network=$Network ThreadNum=$ThreadNum Seed=$Seed"

foreach ($experiment in $experiments) {
    Write-Host "============================================================"
    Write-Host "Experiment: $($experiment.Name)"
    Write-Host "Config: $($experiment.Config)"
    Write-Host "Agent key: $($experiment.Agent)"
    Write-Host "Prefix: $($experiment.Prefix)"

    & $Python $experiment.Entry `
        -t $Task `
        -a $experiment.Agent `
        -w $World `
        -n $Network `
        --interface $Interface `
        --thread_num $ThreadNum `
        --prefix $experiment.Prefix `
        --seed $Seed `
        --debug $Debug

    if ($LASTEXITCODE -eq 0) {
        $successes.Add($experiment.Name)
        Write-Host "[OK] $($experiment.Name)"
    } else {
        $message = "$($experiment.Name) exit_code=$LASTEXITCODE"
        $failures.Add($message)
        Write-Host "[FAIL] $message"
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
