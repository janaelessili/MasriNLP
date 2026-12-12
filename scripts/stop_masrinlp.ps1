<#
.SYNOPSIS
Safely stop both the MasriNLP frontend and backend localhost servers.
#>
$ErrorActionPreference = "Stop"

& (Join-Path $PSScriptRoot "stop_frontend.ps1")
& (Join-Path $PSScriptRoot "stop_backend.ps1")
Write-Host "MasriNLP full-stack services stopped cleanly." -ForegroundColor Green
