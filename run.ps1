param(
    [ValidateSet("setup", "run", "test", "lint", "docker")]
    [string]$Command = "run"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $root
$python = Join-Path $root ".venv\Scripts\python.exe"

switch ($Command) {
    "setup" {
        py -3.12 -m venv .venv
        if ($LASTEXITCODE -ne 0) { throw "Could not create the Python 3.12 virtual environment." }
        & $python -m pip install --upgrade pip
        if ($LASTEXITCODE -ne 0) { throw "Could not upgrade pip." }
        & $python -m pip install -r requirements-dev.txt -e .
        if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed." }
    }
    "run" {
        if (-not (Test-Path -LiteralPath $python)) { throw "Run .\run.ps1 setup first." }
        $port = if ($env:PORT) { $env:PORT } else { "8000" }
        & $python -m uvicorn disaster_response.server.app:app --host 0.0.0.0 --port $port
    }
    "test" {
        if (-not (Test-Path -LiteralPath $python)) { throw "Run .\run.ps1 setup first." }
        & $python -m pytest -q
    }
    "lint" {
        if (-not (Test-Path -LiteralPath $python)) { throw "Run .\run.ps1 setup first." }
        & $python -m ruff check .
    }
    "docker" {
        docker compose up --build
    }
}

if ($LASTEXITCODE -ne 0) { throw "$Command failed with exit code $LASTEXITCODE." }
