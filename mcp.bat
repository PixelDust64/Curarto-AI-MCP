@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] .venv\Scripts\python.exe not found. Run install.bat first.>&2
    exit /b 1
)
set "PYTHONPATH=%~dp0backend;%PYTHONPATH%"
set "PATH=%~dp0workspace\tools\bin;%PATH%"
set "CURATOR_SKIP_TOOL_UPDATE=1"
".venv\Scripts\python.exe" -m curator mcp %*
endlocal
