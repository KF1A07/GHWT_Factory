@echo off
title GHWT_Factory - Hardware Deck
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo.
    echo [ERROR] Python environment ^(.venv^) not found in %~dp0
    echo Please make sure you kept the full GHWT_Factory folder intact.
    echo.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" launch_gui.py
if errorlevel 1 (
    echo.
    echo GHWT_Factory exited with an error. Press any key to close.
    pause
)
