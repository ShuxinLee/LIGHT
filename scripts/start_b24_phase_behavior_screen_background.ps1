param([int]$MaxParallel = 6)

$Repo = Split-Path -Parent $PSScriptRoot
$Out = Join-Path $Repo 'outputs\behavior_signal_summary\b24_phase_behavior_residual\screen_v1'
$Command = "cd '/mnt/e/OneDrive/博士工作/2.论文/驾驶行为异质性/信号控制/LibSignal-master' && source /home/lee/anaconda3/etc/profile.d/conda.sh && conda activate tc_cu128 && export SUMO_HOME=/usr/share/sumo && python -u scripts/run_b24_phase_behavior_screen.py --resume --all --max-parallel $MaxParallel"

if (-not (Test-Path -LiteralPath $Out)) { throw 'Prepare B24 screen first.' }
$Existing = Get-CimInstance Win32_Process | Where-Object {
    $_.CommandLine -like '*run_b24_phase_behavior_screen.py*' -and $_.Name -match 'wsl|python'
}
if ($Existing) { throw 'B24 screen controller already exists.' }
$Process = Start-Process -FilePath 'wsl.exe' -ArgumentList @('-d','Ubuntu-20.04','--','bash','-lc',$Command) `
    -WindowStyle Hidden -RedirectStandardOutput (Join-Path $Out 'controller.log') `
    -RedirectStandardError (Join-Path $Out 'controller.err.log') -PassThru
@{windows_pid=$Process.Id; max_parallel=$MaxParallel; started_at=(Get-Date).ToString('o')} |
    ConvertTo-Json | Set-Content -LiteralPath (Join-Path $Out 'controller_launch.json')
$Process.Id
