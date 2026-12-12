<#
.SYNOPSIS
Check MasriNLP localhost Vite frontend process and HTTP availability.
#>
param(
    [int]$Port = 5173
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$PidFile = Join-Path $ProjectRoot "logs\frontend_server.pid.json"
$BaseUrl = "http://localhost:${Port}"

if (Test-Path -LiteralPath $PidFile) {
    $Meta = Get-Content -LiteralPath $PidFile -Raw | ConvertFrom-Json
    $BaseUrl = $Meta.url
    $Proc = Get-Process -Id $Meta.pid -ErrorAction SilentlyContinue
    if ($Proc) {
        Write-Host "Process alive: PID=$($Meta.pid) (URL=$BaseUrl, started=$($Meta.started_at_utc))" -ForegroundColor Cyan
    } else {
        Write-Warning "PID file exists (PID=$($Meta.pid)), but process is not running."
    }
} else {
    Write-Host "No frontend PID file found at $PidFile; probing $BaseUrl directly..." -ForegroundColor Yellow
}

try {
    $Resp = Invoke-WebRequest -Uri $BaseUrl -UseBasicParsing -TimeoutSec 3
    Write-Host "Frontend HTTP $($Resp.StatusCode) reachable at $BaseUrl" -ForegroundColor Green
    exit 0
} catch {
    Write-Host "Frontend NOT reachable at $BaseUrl ($($_.Exception.Message))" -ForegroundColor Red
    exit 1
}
