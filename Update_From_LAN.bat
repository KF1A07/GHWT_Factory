@echo off
setlocal EnableExtensions
title GHWT_Factory - Update From LAN or ZIP
cd /d "%~dp0"
echo ============================================================
echo   GHWT_Factory - Safe In-Place App Updater
echo ============================================================
echo.
echo Preserves: inbox/, work/, ready_to_edit/, exports/, .venv/,
echo            .cache/ AI models, and your config.yaml overrides.
echo Only runs pip if requirements.txt actually changed!
echo.
set "PY_EXE=.venv\Scripts\python.exe"
if not exist "%PY_EXE%" set "PY_EXE=python"
set "UPD_ARG=%~1"

if not exist "scripts\update_app.py" (
    call :bootstrap_updater
    if errorlevel 1 (
        set "UPD_RC=1"
        goto :finish
    )
)

if not "%~1"=="" (
    "%PY_EXE%" scripts\update_app.py %*
) else if defined UPD_ARG (
    "%PY_EXE%" scripts\update_app.py "%UPD_ARG%"
) else (
    "%PY_EXE%" scripts\update_app.py
)
set "UPD_RC=%ERRORLEVEL%"

:finish
echo.
if not defined GHWT_NO_PAUSE pause
exit /b %UPD_RC%

:bootstrap_updater
echo [INFO] scripts\update_app.py not found (older installation) - bootstrapping updater...
set "GHWT_BOOT_SRC=%UPD_ARG%"
if not defined GHWT_BOOT_SRC if exist ".update_source" (
    for /f "usebackq eol=# tokens=* delims=" %%L in (".update_source") do (
        if not defined GHWT_BOOT_SRC set "GHWT_BOOT_SRC=%%L"
    )
)
if not defined GHWT_BOOT_SRC (
    set /p "GHWT_BOOT_SRC=Enter host LAN URL (e.g. http://192.168.1.42:7860) or path to .zip: "
)
if not defined GHWT_BOOT_SRC (
    echo [ERROR] No host URL or ZIP path provided.
    exit /b 1
)
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; $s=($env:GHWT_BOOT_SRC).Trim().Trim([char]34); $tmp=Join-Path $env:TEMP ('ghwt_boot_' + [guid]::NewGuid().ToString('N')); New-Item -ItemType Directory -Path $tmp | Out-Null; try { if (Test-Path -LiteralPath $s) { $zip=$s } else { if ($s -notmatch '^https?://') { $s='http://' + $s }; $s=$s.TrimEnd('/'); $hp=($s -split '://',2)[1].Split('/')[0]; if ($hp -notmatch ':') { $s=$s + ':7860' }; $zip=Join-Path $tmp 'bundle.zip'; Write-Host ('Downloading updater from ' + $s + '/api/lan_update/bundle.zip ...'); Invoke-WebRequest -UseBasicParsing -Uri ($s + '/api/lan_update/bundle.zip') -OutFile $zip }; $ex=Join-Path $tmp 'ex'; Expand-Archive -LiteralPath $zip -DestinationPath $ex -Force; $found=Get-ChildItem -Path $ex -Recurse -Filter 'update_app.py' | Select-Object -First 1; if (-not $found) { throw 'scripts/update_app.py not found inside update bundle' }; New-Item -ItemType Directory -Path 'scripts' -Force | Out-Null; Copy-Item -LiteralPath $found.FullName -Destination 'scripts\update_app.py' -Force; Write-Host '[OK] Bootstrapped scripts\update_app.py!' } finally { Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue }"
if errorlevel 1 (
    echo [ERROR] Failed to bootstrap scripts\update_app.py.
    exit /b 1
)
if "%UPD_ARG%"=="" set "UPD_ARG=%GHWT_BOOT_SRC%"
exit /b 0
