param(
    [string]$Python = "python",
    [string]$Task = "tsc",
    [string]$World = "sumo",
    [string]$Network = "sumo1x1",
    [string]$Interface = "traci",
    [int]$ThreadNum = 1,
    [int[]]$Seeds = @(42, 43, 44),
    [string]$PrefixRoot = "behavior_signal",
    [string]$Debug = "True"
)

$ErrorActionPreference = "Stop"

$experiments = @(
    @{ Name = "1_fixedtime_signal_only"; Agent = "exp_1_fixedtime_signal_only"; Config = "configs/experiments_behavior_signal/1_fixedtime_signal_only.yml" },
    @{ Name = "2_maxpressure_signal_only"; Agent = "exp_2_maxpressure_signal_only"; Config = "configs/experiments_behavior_signal/2_maxpressure_signal_only.yml" },
    @{ Name = "3_dqn_signal_only"; Agent = "exp_3_dqn_signal_only"; Config = "configs/experiments_behavior_signal/3_dqn_signal_only.yml" },
    @{ Name = "4_dqn_behavior_state"; Agent = "exp_4_dqn_behavior_state"; Config = "configs/experiments_behavior_signal/4_dqn_behavior_state.yml" },
    @{ Name = "5_dqn_behavior_state_reward"; Agent = "exp_5_dqn_behavior_state_reward"; Config = "configs/experiments_behavior_signal/5_dqn_behavior_state_reward.yml" },
    @{ Name = "6_bha_ddqn_full"; Agent = "exp_6_bha_ddqn_full"; Config = "configs/experiments_behavior_signal/6_bha_ddqn_full.yml" }
)

Write-Host "Behavior signal experiments will run serially."
Write-Host "Interface=$Interface Network=$Network ThreadNum=$ThreadNum"

foreach ($seed in $Seeds) {
    foreach ($experiment in $experiments) {
        $prefix = "$PrefixRoot`_$($experiment.Name)_seed$seed"
        Write-Host "============================================================"
        Write-Host "Experiment: $($experiment.Name)"
        Write-Host "Seed: $seed"
        Write-Host "Config: $($experiment.Config)"
        Write-Host "Agent key: $($experiment.Agent)"
        Write-Host "Prefix: $prefix"

        & $Python run.py `
            -t $Task `
            -a $experiment.Agent `
            -w $World `
            -n $Network `
            --interface $Interface `
            --thread_num $ThreadNum `
            --prefix $prefix `
            --seed $seed `
            --debug $Debug

        if ($LASTEXITCODE -ne 0) {
            throw "Experiment $($experiment.Name) with seed $seed failed with exit code $LASTEXITCODE"
        }
    }
}

Write-Host "All requested behavior signal experiments finished."

