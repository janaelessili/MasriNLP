<#
.SYNOPSIS
Check MasriNLP localhost backend process state, URL, health, and readiness.
#>
param(
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$PidFile = Join-Path $ProjectRoot "logs\backend_server.pid.json"
$BaseUrl = "http://${BindHost}:${Port}"
$RecordedPid = $null

if (Test-Path -LiteralPath $PidFile) {
    $Meta = Get-Content -LiteralPath $PidFile -Raw | ConvertFrom-Json
    $RecordedPid = $Meta.pid
    $BaseUrl = $Meta.url
    $Proc = Get-Process -Id $RecordedPid -ErrorAction SilentlyContinue
    if (-not $Proc) {
        Write-Warning "PID file exists (PID=$RecordedPid), but process is not running."
    } else {
        Write-Host "Process alive: PID=$RecordedPid (URL=$BaseUrl, started=$($Meta.started_at_utc))" -ForegroundColor Cyan
    }
} else {
    Write-Host "No PID file found at $PidFile; probing $BaseUrl directly..." -ForegroundColor Yellow
}

try {
    $Health = Invoke-RestMethod -Uri "$BaseUrl/api/v1/health" -TimeoutSec 3
    $Ready = Invoke-RestMethod -Uri "$BaseUrl/api/v1/ready" -TimeoutSec 5
    Write-Host "Health : $($Health | ConvertTo-Json -Compress)"
    Write-Host "Ready  : ready=$($Ready.ready), init=$($Ready.initialization_state), cuda=$($Ready.cuda_available), active=$($Ready.active_requests)/$($Ready.max_concurrent_requests)"
    foreach ($prop in $Ready.components.PSObject.Properties) {
        $c = $prop.Value
        Write-Host ("  - {0,-22} : state={1,-14} artifacts={2} device={3}" -f $prop.Name, $c.state, $c.artifacts_present, $c.device)
    }
    exit 0
} catch {
    Write-Host "Server is NOT reachable at $BaseUrl ($($_.Exception.Message))" -ForegroundColor Red
    exit 1
}
