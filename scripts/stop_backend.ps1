<#
.SYNOPSIS
Safely stop ONLY the recorded MasriNLP localhost FastAPI server process.
#>
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$PidFile = Join-Path $ProjectRoot "logs\backend_server.pid.json"

if (-not (Test-Path -LiteralPath $PidFile)) {
    Write-Host "No MasriNLP backend PID file found at $PidFile. Nothing to stop." -ForegroundColor Yellow
    exit 0
}

$Meta = Get-Content -LiteralPath $PidFile -Raw | ConvertFrom-Json
$TargetPid = [int]$Meta.pid
$Proc = Get-Process -Id $TargetPid -ErrorAction SilentlyContinue

if (-not $Proc) {
    Write-Host "Recorded backend process (PID=$TargetPid) is already stopped. Cleaning PID file." -ForegroundColor Yellow
    Remove-Item -LiteralPath $PidFile -Force -ErrorAction SilentlyContinue
    exit 0
}

$CimProc = Get-CimInstance Win32_Process -Filter "ProcessId = $TargetPid" -ErrorAction SilentlyContinue
$CmdLine = if ($CimProc) { [string]$CimProc.CommandLine } else { "" }

if ($CmdLine -and ($CmdLine -notmatch "backend\.app\.main:app")) {
    throw "Process PID=$TargetPid command line does not match 'backend.app.main:app' ('$CmdLine'). Refusing to terminate unrelated process."
}

Stop-Process -Id $TargetPid -ErrorAction Stop
$WaitDeadline = (Get-Date).AddSeconds(10)
while ((Get-Date) -lt $WaitDeadline) {
    if (-not (Get-Process -Id $TargetPid -ErrorAction SilentlyContinue)) {
        break
    }
    Start-Sleep -Milliseconds 200
}
if (Get-Process -Id $TargetPid -ErrorAction SilentlyContinue) {
    Stop-Process -Id $TargetPid -Force -ErrorAction SilentlyContinue
}

Remove-Item -LiteralPath $PidFile -Force -ErrorAction SilentlyContinue
Write-Host "Stopped MasriNLP backend process cleanly (PID=$TargetPid, Port=$($Meta.port))." -ForegroundColor Green
