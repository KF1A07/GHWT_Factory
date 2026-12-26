@echo off
title GHWT_Factory - Update From Offline ZIP
cd /d "%~dp0"
echo ============================================================
echo   GHWT_Factory - Offline / USB / Shared Folder ZIP Updater
echo ============================================================
echo.
echo Preserves: inbox/, work/, ready_to_edit/, exports/, .venv/,
echo            .cache/ AI models, and your config.yaml overrides.
echo Only runs pip if requirements.txt actually changed!
echo.
set "PY_EXE=.venv\Scripts\python.exe"
if not exist "%PY_EXE%" set "PY_EXE=python"
set "ZIP_ARG=%~1"
if "%ZIP_ARG%"=="" (
    echo Tip: You can drag-and-drop GHWT_Factory_Light.zip onto this .bat file!
    for /f "usebackq delims=" %%F in (`powershell -NoProfile -Command "Add-Type -AssemblyName System.Windows.Forms; $d = New-Object System.Windows.Forms.OpenFileDialog; $d.Filter = 'ZIP bundles (*.zip)|*.zip|All files (*.*)|*.*'; $d.Title = 'Select GHWT_Factory_Light.zip update bundle'; if ($d.ShowDialog() -eq 'OK') { Write-Output $d.FileName }"`) do set "ZIP_ARG=%%F"
)
if "%ZIP_ARG%"=="" (
    set /p "ZIP_ARG=Paste path to GHWT_Factory_Light.zip: "
)
if "%ZIP_ARG%"=="" (
    echo Cancelled.
    pause
    exit /b 1
)
"%PY_EXE%" scripts\update_app.py --zip "%ZIP_ARG%" & echo. & pause & exit /b
