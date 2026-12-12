<#
.SYNOPSIS
Launch the MasriNLP FastAPI server on 127.0.0.1 using a single GPU/CPU worker cleanly.
#>
param(
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8000,
    [ValidateSet("auto", "cpu", "cuda")]
    [string]$Device = "auto",
    [int]$TimeoutSeconds = 30
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

. (Join-Path $PSScriptRoot "activate_env.ps1")
$env:PYTHONUTF8 = "1"
$env:MASRINLP_API_HOST = $BindHost
$env:MASRINLP_API_PORT = "$Port"
$env:MASRINLP_API_DEFAULT_DEVICE = $Device

$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$LogDir = Join-Path $ProjectRoot "logs"
$PidFile = Join-Path $LogDir "backend_server.pid.json"
$StdoutLog = Join-Path $LogDir "backend_stdout.log"
$StderrLog = Join-Path $LogDir "backend_stderr.log"

if (-not (Test-Path -LiteralPath $VenvPython)) {
    throw "Virtual environment Python not found at '$VenvPython'. Create it cleanly on your target drive (py -3.11 -m venv .venv; . .\scripts\activate_env.ps1; pip install -r requirements.txt). See docs\INSTALLATION_GUIDE.md."
}
if (-not (Test-Path -LiteralPath $LogDir)) {
    New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
}

# 1. Dependency verification
& $VenvPython -c "import fastapi, uvicorn, pydantic, pydantic_settings, httpx, torch, transformers, safetensors, rapidfuzz, sklearn, joblib"
if ($LASTEXITCODE -ne 0) {
    throw "Required backend/ML dependencies failed import check inside .venv. Activate .venv and run 'pip install -r requirements.txt'. See docs\INSTALLATION_GUIDE.md."
}

# 2. Local model artifact verification (filesystem only, zero eager loading)
$RequiredArtifacts = @(
    "models\byt5_short_expanded_v1\config.json",
    "models\byt5_short_expanded_v1\generation_config.json",
    "models\byt5_short_expanded_v1\model.safetensors",
    "models\byt5_short_expanded_v1\tokenizer_config.json",
    "models\byt5_short_expanded_v1\special_tokens_map.json",
    "models\sentiment\arabert_twitter\config.json",
    "models\sentiment\arabert_twitter\model.safetensors",
    "models\sentiment\arabert_twitter\label_mapping.json",
    "models\sentiment\arabert_twitter\tokenizer_config.json",
    "models\intent\arabert_intent\config.json",
    "models\intent\arabert_intent\model.safetensors",
    "models\intent\arabert_intent\label_mapping.json",
    "models\intent\arabert_intent\tokenizer_config.json"
)
$MissingArtifacts = @()
foreach ($rel in $RequiredArtifacts) {
    $full = Join-Path $ProjectRoot $rel
    if (-not (Test-Path -LiteralPath $full)) {
        $MissingArtifacts += $rel
    }
}
if ($MissingArtifacts.Count -gt 0) {
    $MissingList = ($MissingArtifacts | ForEach-Object { "  - $_" }) -join "`n"
    throw "Required trained model artifact(s) missing under '$ProjectRoot':`n$MissingList`nAcquire or restore the trained weights per docs\MODEL_ARTIFACT_MANIFEST.md before launching."
}

# 3. Check existing PID file and port availability without terminating unrelated processes
if (Test-Path -LiteralPath $PidFile) {
    try {
        $prev = Get-Content -LiteralPath $PidFile -Raw | ConvertFrom-Json
        $existingProc = Get-Process -Id $prev.pid -ErrorAction SilentlyContinue
        if ($existingProc) {
            Write-Host "MasriNLP backend already running (PID=$($prev.pid), URL=$($prev.url)). Stop it first with scripts\stop_backend.ps1." -ForegroundColor Yellow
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

# 4. Launch single-worker uvicorn cleanly without --reload
$ArgsList = @("-m", "uvicorn", "backend.app.main:app", "--host", $BindHost, "--port", "$Port", "--workers", "1", "--log-level", "info")
$Proc = Start-Process -FilePath $VenvPython -ArgumentList $ArgsList -WorkingDirectory $ProjectRoot -RedirectStandardOutput $StdoutLog -RedirectStandardError $StderrLog -PassThru -WindowStyle Hidden

$BaseUrl = "http://${BindHost}:${Port}"
$Meta = [ordered]@{
    pid = $Proc.Id
    host = $BindHost
    port = $Port
    url = $BaseUrl
    started_at_utc = (Get-Date).ToUniversalTime().ToString("o")
    command = "$VenvPython $($ArgsList -join ' ')"
}
$Meta | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $PidFile -Encoding UTF8

# 5. Wait for live /api/v1/health & /api/v1/ready
$Deadline = (Get-Date).AddSeconds($TimeoutSeconds)
$Healthy = $false
while ((Get-Date) -lt $Deadline) {
    if ($Proc.HasExited) {
        $ErrText = if (Test-Path -LiteralPath $StderrLog) { (Get-Content -LiteralPath $StderrLog -Tail 20) -join "`n" } else { "" }
        Remove-Item -LiteralPath $PidFile -Force -ErrorAction SilentlyContinue
        throw "Backend process exited prematurely (code=$($Proc.ExitCode)). Last stderr:`n$ErrText"
    }
    try {
        $HealthResp = Invoke-RestMethod -Uri "$BaseUrl/api/v1/health" -TimeoutSec 2
        if ($HealthResp.status -eq "ok") {
            $Healthy = $true
            break
        }
    } catch {
        Start-Sleep -Milliseconds 350
    }
}

if (-not $Healthy) {
    try { Stop-Process -Id $Proc.Id -Force -ErrorAction SilentlyContinue } catch { }
    Remove-Item -LiteralPath $PidFile -Force -ErrorAction SilentlyContinue
    throw "Backend failed to respond to $BaseUrl/api/v1/health within $TimeoutSeconds seconds."
}

$ReadyResp = Invoke-RestMethod -Uri "$BaseUrl/api/v1/ready" -TimeoutSec 5
Write-Host "MasriNLP backend started cleanly." -ForegroundColor Green
Write-Host "URL    : $BaseUrl (Docs: $BaseUrl/docs)"
Write-Host "PID    : $($Proc.Id)"
Write-Host "Health : $($HealthResp.status) (schema v$($HealthResp.schema_version))"
Write-Host "Ready  : $($ReadyResp.ready) (state=$($ReadyResp.initialization_state), CUDA=$($ReadyResp.cuda_available))"
