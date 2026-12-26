@echo off
setlocal EnableExtensions
title GHWT_Factory - Update From GitHub (KF1A07/GHWT_Factory)
cd /d "%~dp0"
echo ============================================================
echo   GHWT_Factory - Safe GitHub Updater (KF1A07/GHWT_Factory)
echo ============================================================
echo.
echo Preserves: inbox/, work/, ready_to_edit/, exports/, .venv/,
echo            .cache/ AI models, .env, and config.yaml overrides.
echo Only runs pip if requirements.txt actually changed!
echo.
set "GH_REPO=KF1A07/GHWT_Factory"
set "GH_BRANCH=main"
set "PY_EXE=.venv\Scripts\python.exe"
if not exist "%PY_EXE%" set "PY_EXE=python"

if not exist "scripts\update_app.py" (
    echo [INFO] Bootstrapping scripts\update_app.py from GitHub...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; New-Item -ItemType Directory -Path 'scripts' -Force | Out-Null; Invoke-WebRequest -UseBasicParsing -Uri 'https://raw.githubusercontent.com/KF1A07/GHWT_Factory/main/scripts/update_app.py' -OutFile 'scripts\update_app.py'; Write-Host '[OK] Downloaded scripts\update_app.py'"
    if errorlevel 1 (
        echo [ERROR] Could not download updater from GitHub.
        if not defined GHWT_NO_PAUSE pause
        exit /b 1
    )
)

"%PY_EXE%" scripts\update_app.py --github "%GH_REPO%" --branch "%GH_BRANCH%" %*
set "UPD_RC=%ERRORLEVEL%"
echo.
if not defined GHWT_NO_PAUSE pause
exit /b %UPD_RC%
