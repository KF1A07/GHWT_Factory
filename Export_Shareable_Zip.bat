@echo off
title GHWT_Factory - Export Shareable ZIP
cd /d "%~dp0"
echo ============================================================
echo   GHWT_Factory - Package Clean ZIP to Send to a Friend
echo ============================================================
echo.
echo Choose package size:
echo   [1] LIGHT ZIP (~110 KB) - RECOMMENDED! Best for Discord / Email / Chat
echo       (Friend's PC downloads AI models automatically once on first song)
echo   [2] FULL ZIP  (large)   - Includes local .cache/ weights for USB Drive
echo.
set /p CHOICE="Enter 1 or 2 [default 1]: "

if "%CHOICE%"=="2" (
    echo.
    echo Packaging FULL offline ZIP - this takes ~15-30 seconds...
    ".venv\Scripts\python.exe" scripts\export_bundle.py --include-models
) else (
    echo.
    echo Packaging LIGHT shareable ZIP...
    ".venv\Scripts\python.exe" scripts\export_bundle.py
)

if errorlevel 1 (
    echo.
    echo [ERROR] Packaging failed. See message above.
    pause
    exit /b 1
)

echo.
echo Done! ZIP saved in: %~dp0
echo Send that .zip file to your friend.
echo All they have to do:
echo   1. Unzip the folder
echo   2. Double-click Setup_First_Time.bat (one time only)
echo   3. Double-click Launch_GHWT_Factory.bat
echo.
pause
