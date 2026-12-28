@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo ==^> First-run detected: running install.bat...
    call "%~dp0install.bat"
    if errorlevel 1 exit /b 1
)

set "PYTHONPATH=%~dp0backend;%PYTHONPATH%"
set "PATH=%~dp0workspace\tools\bin;%PATH%"

if not "%CURATOR_SKIP_BOOTSTRAP%"=="1" (
    ".venv\Scripts\python.exe" scripts\bootstrap.py ensure
)

if not exist "frontend\dist\index.html" (
    where npm >nul 2>nul
    if %errorlevel%==0 (
        pushd frontend
        call npm install --no-audit --no-fund
        call npm run build
        popd
    )
)

if "%CURATOR_PORT%"=="" set "CURATOR_PORT=7870"
if "%CURATOR_HOST%"=="" set "CURATOR_HOST=0.0.0.0"

".venv\Scripts\python.exe" -m curator --host "%CURATOR_HOST%" --port "%CURATOR_PORT%" %*
endlocal
