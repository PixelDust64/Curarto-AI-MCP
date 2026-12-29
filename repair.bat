@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] .venv\Scripts\python.exe not found. Run install.bat first.>&2
    exit /b 1
)

set "PYTHONPATH=%~dp0backend;%PYTHONPATH%"
set "PATH=%~dp0workspace\tools\bin;%PATH%"

set "TARGET=%~1"
if "%TARGET%"=="" set "TARGET=all"

if /I "%TARGET%"=="all" (
    ".venv\Scripts\python.exe" scripts\bootstrap.py repair-all
) else if /I "%TARGET%"=="status" (
    ".venv\Scripts\python.exe" scripts\bootstrap.py status
) else if /I "%TARGET%"=="torch" (
    ".venv\Scripts\python.exe" scripts\bootstrap.py repair-torch
) else if /I "%TARGET%"=="onnx" (
    ".venv\Scripts\python.exe" scripts\bootstrap.py repair-onnx
) else if /I "%TARGET%"=="hydra" (
    ".venv\Scripts\python.exe" scripts\bootstrap.py repair-hydra
) else if /I "%TARGET%"=="db" (
    ".venv\Scripts\python.exe" scripts\bootstrap.py repair-db
) else if /I "%TARGET%"=="scrapers" (
    ".venv\Scripts\python.exe" scripts\bootstrap.py repair-scrapers
) else if /I "%TARGET%"=="gpu" (
    ".venv\Scripts\python.exe" -m curator.hardware --benchmark
) else if /I "%TARGET%"=="test" (
    ".venv\Scripts\python.exe" -m pytest tests -v
) else (
    echo Usage: repair.bat [all^|status^|torch^|onnx^|hydra^|db^|scrapers^|gpu^|test]
    exit /b 2
)
endlocal
