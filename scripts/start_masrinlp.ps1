<#
.SYNOPSIS
Start the complete MasriNLP full-stack application locally (FastAPI backend + Vite React frontend).
#>
param(
    [ValidateSet("auto", "cpu", "cuda")]
    [string]$Device = "auto",
    [string]$BackendHost = "127.0.0.1",
    [int]$BackendPort = 8000,
    [string]$FrontendHost = "localhost",
    [int]$FrontendPort = 5173
)
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot

& (Join-Path $PSScriptRoot "start_backend.ps1") -BindHost $BackendHost -Port $BackendPort -Device $Device
if ($LASTEXITCODE -ne 0) {
    throw "Backend startup failed; aborting frontend startup."
}

& (Join-Path $PSScriptRoot "check_backend.ps1") -BindHost $BackendHost -Port $BackendPort
if ($LASTEXITCODE -ne 0) {
    throw "Backend health verification failed."
}

& (Join-Path $PSScriptRoot "start_frontend.ps1") -BindHost $FrontendHost -Port $FrontendPort
if ($LASTEXITCODE -ne 0) {
    throw "Frontend startup failed."
}

Write-Host ""
Write-Host "MasriNLP Full-Stack Platform Ready" -ForegroundColor Green
Write-Host "  Project Root : $ProjectRoot"
Write-Host "  Device Mode  : $Device"
Write-Host "  Frontend App : http://${FrontendHost}:${FrontendPort}"
Write-Host "  Backend API  : http://${BackendHost}:${BackendPort}"
Write-Host "  Swagger Docs : http://${BackendHost}:${BackendPort}/docs"
