# CuratorAI Windows Installer (PowerShell)
# Installs Python 3.11 environment (.venv via uv or python), CUDA/CPU ML stacks,
# scrapers (gallery-dl, yt-dlp, Playwright Firefox), and builds the React frontend.
$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

Write-Host "==> CuratorAI Windows Installer" -ForegroundColor Cyan

# 1. Resolve uv or Python 3.11+
$uvCmd = Get-Command uv -ErrorAction SilentlyContinue
if (-not $uvCmd) {
    Write-Host "==> 'uv' not found. Attempting to install uv (fast Python package manager)..." -ForegroundColor Yellow
    try {
        irm https://astral.sh/uv/install.ps1 | iex
        $env:Path = "$env:USERPROFILE\.local\bin;$env:USERPROFILE\.cargo\bin;$env:Path"
        $uvCmd = Get-Command uv -ErrorAction SilentlyContinue
    } catch {
        Write-Warning "Could not auto-install uv; falling back to system Python if available."
    }
}

$venvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPy)) {
    if ($uvCmd) {
        Write-Host "==> Creating Python 3.11 virtual environment via uv..."
        & uv venv .venv --python 3.11 --seed
    } else {
        $pyCmd = Get-Command python -ErrorAction SilentlyContinue
        if (-not $pyCmd) {
            Write-Error "Neither 'uv' nor 'python' (3.11+) was found in PATH. Install Python 3.11+ or uv first."
            exit 1
        }
        Write-Host "==> Creating virtual environment via python -m venv .venv..."
        & python -m venv .venv
    }
}

if (-not (Test-Path $venvPy)) {
    Write-Error "Virtual environment creation failed (.venv\Scripts\python.exe missing)."
    exit 1
}

# 2. Bootstrap Python backend, ML stacks, and Playwright Firefox
$env:PYTHONPATH = Join-Path $PSScriptRoot "backend"
if ($uvCmd) {
    $env:CURATOR_ACTIVE_BACKEND = "uv"
}

Write-Host "==> Running scripts/bootstrap.py install..." -ForegroundColor Cyan
& $venvPy scripts/bootstrap.py install
if ($LASTEXITCODE -ne 0) {
    Write-Error "bootstrap.py install failed with exit code $LASTEXITCODE"
    exit $LASTEXITCODE
}

# 3. Install editable CLI entrypoint (`curator`)
if ($uvCmd) {
    & uv pip install --no-build-isolation --python $venvPy --no-deps -e .
} else {
    & $venvPy -m pip install --no-build-isolation --no-deps -e .
}

# 4. Build Frontend SPA if Node.js / npm is installed
$npmCmd = Get-Command npm -ErrorAction SilentlyContinue
if ($npmCmd) {
    Write-Host "==> Building React frontend (frontend/dist)..." -ForegroundColor Cyan
    Push-Location (Join-Path $PSScriptRoot "frontend")
    try {
        & npm install --no-audit --no-fund
        & npm run build
    } finally {
        Pop-Location
    }
} else {
    Write-Warning "Node.js / npm not found in PATH. Install Node.js 20+ and run 'cd frontend && npm install && npm run build' for the Web UI."
}

# 5. Hardware summary
& $venvPy -m curator.hardware
Write-Host ""
Write-Host "==> Environment ready!" -ForegroundColor Green
Write-Host "    Start Web UI / REST API : .\run.bat"
Write-Host "    Start CuratorAI MCP     : .\mcp.bat"
