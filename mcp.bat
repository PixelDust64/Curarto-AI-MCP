@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%~dp0backend;%PYTHONPATH%"
set "PATH=%~dp0workspace\tools\bin;%PATH%"
set "CURATOR_SKIP_TOOL_UPDATE=1"
".venv\Scripts\python.exe" -m curator mcp %*
endlocal
