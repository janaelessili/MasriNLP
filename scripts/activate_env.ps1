# Project-local PowerShell environment setup for MasriNLP.
# Keeps all Python virtualenvs, pip/HF/PyTorch caches, and temp files on Drive F.

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$VenvActivate = Join-Path $ProjectRoot ".venv\Scripts\Activate.ps1"

$env:MASRINLP_ROOT = $ProjectRoot
$env:HF_HOME = Join-Path $ProjectRoot ".cache\huggingface"
$env:TORCH_HOME = Join-Path $ProjectRoot ".cache\torch"
$env:PIP_CACHE_DIR = Join-Path $ProjectRoot ".cache\pip"
$env:TEMP = Join-Path $ProjectRoot ".tmp"
$env:TMP = Join-Path $ProjectRoot ".tmp"

foreach ($dir in @($env:HF_HOME, $env:TORCH_HOME, $env:PIP_CACHE_DIR, $env:TEMP)) {
    if (-not (Test-Path -LiteralPath $dir)) {
        New-Item -ItemType Directory -Path $dir -Force | Out-Null
    }
}

if (Test-Path -LiteralPath $VenvActivate) {
    & $VenvActivate
} else {
    Write-Warning "Virtual environment not found at $VenvActivate"
}
