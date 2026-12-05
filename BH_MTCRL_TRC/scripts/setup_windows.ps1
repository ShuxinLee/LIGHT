param([string]$Python = "python")
$ErrorActionPreference = "Stop"
if (-not $env:SUMO_HOME) { throw "Set SUMO_HOME to your SUMO installation." }
$env:PYTHONPATH = (Join-Path $env:SUMO_HOME "tools") + [IO.Path]::PathSeparator + (Join-Path $PSScriptRoot "../src")
$env:PYTHONHASHSEED = "42"
& $Python (Join-Path $PSScriptRoot "preflight.py")
if ($LASTEXITCODE -ne 0) { throw "Preflight failed." }
