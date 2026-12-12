<#
.SYNOPSIS
Safely stop ONLY the verified MasriNLP localhost frontend server process.
#>
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$PidFile = Join-Path $ProjectRoot "logs\frontend_server.pid.json"

if (-not (Test-Path -LiteralPath $PidFile)) {
    Write-Host "No MasriNLP frontend PID file found at $PidFile. Nothing to stop." -ForegroundColor Yellow
    exit 0
}

$Meta = Get-Content -LiteralPath $PidFile -Raw | ConvertFrom-Json
$TargetPid = [int]$Meta.pid
$Proc = Get-Process -Id $TargetPid -ErrorAction SilentlyContinue

if (-not $Proc) {
    Write-Host "Recorded frontend process (PID=$TargetPid) already stopped. Cleaning PID file." -ForegroundColor Yellow
    Remove-Item -LiteralPath $PidFile -Force -ErrorAction SilentlyContinue
    exit 0
}

$CimProc = Get-CimInstance Win32_Process -Filter "ProcessId = $TargetPid" -ErrorAction SilentlyContinue
$CmdLine = if ($CimProc) { [string]$CimProc.CommandLine } else { "" }

if ($CmdLine -and ($CmdLine -notmatch "vite")) {
    throw "Process PID=$TargetPid command line does not match Vite frontend ('$CmdLine'). Refusing to stop unrelated process."
}

Stop-Process -Id $TargetPid -ErrorAction Stop
$WaitDeadline = (Get-Date).AddSeconds(8)
while ((Get-Date) -lt $WaitDeadline) {
    if (-not (Get-Process -Id $TargetPid -ErrorAction SilentlyContinue)) {
        break
    }
    Start-Sleep -Milliseconds 150
}
Remove-Item -LiteralPath $PidFile -Force -ErrorAction SilentlyContinue
Write-Host "Stopped MasriNLP frontend process cleanly (PID=$TargetPid, Port=$($Meta.port))." -ForegroundColor Green
