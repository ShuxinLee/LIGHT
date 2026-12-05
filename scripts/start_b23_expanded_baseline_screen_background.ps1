param([int]$MaxParallel = 6)

$Repo = Split-Path -Parent $PSScriptRoot
$Out = Join-Path $Repo 'outputs\behavior_signal_summary\b23_expanded_baselines\screen_v1'
$ControllerLog = Join-Path $Out 'controller.log'
$ControllerErr = Join-Path $Out 'controller.err.log'
$Command = "cd '/mnt/e/OneDrive/博士工作/2.论文/驾驶行为异质性/信号控制/LibSignal-master' && source /home/lee/anaconda3/etc/profile.d/conda.sh && conda activate tc_cu128 && export SUMO_HOME=/usr/share/sumo && python -u scripts/run_b23_expanded_baseline_screen.py --resume --all --max-parallel $MaxParallel"

if (-not (Test-Path -LiteralPath $Out)) {
    throw "Prepare B23 screen before background launch: $Out"
}

$Existing = Get-CimInstance Win32_Process | Where-Object {
    $_.CommandLine -like '*run_b23_expanded_baseline_screen.py*' -and $_.Name -match 'wsl|python'
}
if ($Existing) {
    throw 'B23 screen controller already exists.'
}

$Process = Start-Process -FilePath 'wsl.exe' -ArgumentList @('-d','Ubuntu-20.04','--','bash','-lc',$Command) `
    -WindowStyle Hidden -RedirectStandardOutput $ControllerLog -RedirectStandardError $ControllerErr -PassThru
@{
    windows_pid = $Process.Id
    max_parallel = $MaxParallel
    controller_log = $ControllerLog
    started_at = (Get-Date).ToString('o')
} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $Out 'controller_launch.json')
$Process.Id

