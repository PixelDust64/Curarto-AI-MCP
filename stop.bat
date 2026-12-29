@echo off
setlocal
set "PORT=%~1"
if "%PORT%"=="" set "PORT=%CURATOR_PORT%"
if "%PORT%"=="" set "PORT=7870"

powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$port = [int]'%PORT%';" ^
  "$conns = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue;" ^
  "$pids = $conns | Select-Object -ExpandProperty OwningProcess -Unique;" ^
  "if (-not $pids) { Write-Output ('No curator process listening on port ' + $port + '.'); exit 0 };" ^
  "$killed = $false;" ^
  "foreach ($p in $pids) {" ^
  "  $proc = Get-CimInstance Win32_Process -Filter ('ProcessId=' + $p) -ErrorAction SilentlyContinue;" ^
  "  $cmd = if ($proc) { $proc.CommandLine } else { '' };" ^
  "  if ($cmd -match '(?i)(^|[ \\/])curator(\b|$)|-m\s+curator|curator\.app:app') {" ^
  "    Stop-Process -Id $p -Force -ErrorAction SilentlyContinue;" ^
  "    $killed = $true;" ^
  "  } else {" ^
  "    [Console]::Error.WriteLine('Skipping PID ' + $p + ' on port ' + $port + ' (not a curator process: ' + $cmd + ').');" ^
  "  }" ^
  "};" ^
  "if ($killed) { Write-Output 'curator stopped.' } else { Write-Output ('No curator process listening on port ' + $port + '.') }"
endlocal
