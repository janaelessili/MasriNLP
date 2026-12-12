<#
.SYNOPSIS
Launch the MasriNLP Vite frontend development server cleanly on 127.0.0.1:5173.
#>
param(
    [string]$BindHost = "localhost",
    [int]$Port = 5173,
    [int]$TimeoutSeconds = 30
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$FrontendDir = Join-Path $ProjectRoot "frontend"
$LogDir = Join-Path $ProjectRoot "logs"
$PidFile = Join-Path $LogDir "frontend_server.pid.json"
$StdoutLog = Join-Path $LogDir "frontend_stdout.log"
$StderrLog = Join-Path $LogDir "frontend_stderr.log"

$env:npm_config_cache = Join-Path $ProjectRoot ".cache\npm"
$env:TEMP = Join-Path $ProjectRoot ".tmp"
$env:TMP = Join-Path $ProjectRoot ".tmp"
foreach ($dir in @($env:npm_config_cache, $env:TEMP, $LogDir)) {
    if (-not (Test-Path -LiteralPath $dir)) {
        New-Item -ItemType Directory -Path $dir -Force | Out-Null
    }
}

$NodeCmd = Get-Command node -ErrorAction SilentlyContinue
if (-not $NodeCmd) {
    throw "Node.js executable ('node') not found on PATH. Install Node.js 18+ / 20+ and re-open PowerShell. See docs\INSTALLATION_GUIDE.md."
}
$NodeExe = $NodeCmd.Source
$ViteBin = Join-Path $FrontendDir "node_modules\vite\bin\vite.js"
if (-not (Test-Path -LiteralPath $ViteBin)) {
    throw "Frontend dependencies missing (expected $ViteBin). Run 'npm ci' (or 'npm install') inside '$FrontendDir' first."
}

if (Test-Path -LiteralPath $PidFile) {
    try {
        $prev = Get-Content -LiteralPath $PidFile -Raw | ConvertFrom-Json
        $existingProc = Get-Process -Id $prev.pid -ErrorAction SilentlyContinue
        if ($existingProc) {
            Write-Host "MasriNLP frontend already running (PID=$($prev.pid), URL=$($prev.url)). Stop it first with scripts\stop_frontend.ps1." -ForegroundColor Yellow
            exit 0
        }
    } catch { }
    Remove-Item -LiteralPath $PidFile -Force -ErrorAction SilentlyContinue
}

$PortInUse = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($PortInUse) {
    $OwningPid = ($PortInUse | Select-Object -First 1).OwningProcess
    throw "Port $Port is already occupied by an unrelated process (PID=$OwningPid). Refusing to terminate unrelated processes."
}

$ArgsList = @("node_modules\vite\bin\vite.js", "--host", $BindHost, "--port", "$Port", "--strictPort")
$Proc = Start-Process -FilePath $NodeExe -ArgumentList $ArgsList -WorkingDirectory $FrontendDir -RedirectStandardOutput $StdoutLog -RedirectStandardError $StderrLog -PassThru -WindowStyle Hidden

$BaseUrl = "http://localhost:${Port}"
$Meta = [ordered]@{
    pid = $Proc.Id
    host = $BindHost
    port = $Port
    url = $BaseUrl
    started_at_utc = (Get-Date).ToUniversalTime().ToString("o")
    command = "$NodeExe $($ArgsList -join ' ')"
}
$Meta | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $PidFile -Encoding UTF8

$Deadline = (Get-Date).AddSeconds($TimeoutSeconds)
$Ready = $false
while ((Get-Date) -lt $Deadline) {
    if ($Proc.HasExited) {
        $ErrText = if (Test-Path -LiteralPath $StderrLog) { (Get-Content -LiteralPath $StderrLog -Tail 20) -join "`n" } else { "" }
        Remove-Item -LiteralPath $PidFile -Force -ErrorAction SilentlyContinue
        throw "Frontend process exited prematurely (code=$($Proc.ExitCode)). Last stderr:`n$ErrText"
    }
    try {
        $Resp = Invoke-WebRequest -Uri $BaseUrl -UseBasicParsing -TimeoutSec 2
        if ($Resp.StatusCode -eq 200) {
            $Ready = $true
            break
        }
    } catch {
        Start-Sleep -Milliseconds 300
    }
}

if (-not $Ready) {
    try { Stop-Process -Id $Proc.Id -Force -ErrorAction SilentlyContinue } catch { }
    Remove-Item -LiteralPath $PidFile -Force -ErrorAction SilentlyContinue
    throw "Frontend failed to respond at $BaseUrl within $TimeoutSeconds seconds."
}

Write-Host "MasriNLP frontend started cleanly." -ForegroundColor Green
Write-Host "URL    : $BaseUrl (Bound: http://${BindHost}:${Port})"
Write-Host "PID    : $($Proc.Id)"
