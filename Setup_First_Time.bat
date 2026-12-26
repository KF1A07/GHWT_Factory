@echo off
title GHWT_Factory - First Time Setup
cd /d "%~dp0"
echo ============================================================
echo   GHWT_Factory - First-Time Setup (100%% Local, No Tokens)
echo ============================================================
echo.

REM 1. Find Python 3.12 or 3.11 (rejecting Windows Store stub and Python 3.13+)
call :find_python
if "%PY_CMD%"=="" (
    echo [!] Python 3.12 was not found on this PC.
    where winget >nul 2>&1
    if errorlevel 1 (
        echo [ERROR] winget is not available on this PC.
        echo Please install Python 3.12 manually from:
        echo   https://www.python.org/downloads/release/python-31210/
        echo Make sure to check "Add python.exe to PATH", then run Setup_First_Time.bat again.
        pause
        exit /b 1
    )
    echo Attempting to install Python 3.12 via Windows winget...
    winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
    call :find_python
)

if "%PY_CMD%"=="" (
    echo.
    echo [!] Python 3.12 was just installed, or installation did not finish yet.
    echo Please CLOSE this window and double-click Setup_First_Time.bat ONE MORE TIME.
    pause
    exit /b 1
)

echo Using Python: %PY_CMD%
echo.

REM 2. Check FFmpeg and 7-Zip
where ffmpeg >nul 2>&1
if errorlevel 1 (
    echo [!] FFmpeg was not found on PATH. Installing via Windows winget...
    winget install -e --id Gyan.FFmpeg --accept-package-agreements --accept-source-agreements
    echo [!] FFmpeg installed.
)
where 7z >nul 2>&1
if errorlevel 1 (
    echo [!] 7-Zip was not found on PATH - needed once to extract GHWT:DE Honeycomb-CLI. Installing via winget...
    winget install -e --id 7zip.7zip --accept-package-agreements --accept-source-agreements
)

echo [1/4] Creating local Python environment (.venv)...
if exist ".venv" rmdir /s /q ".venv"
%PY_CMD% -m venv .venv
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Failed to create .venv using %PY_CMD%.
    pause
    exit /b 1
)

echo [2/4] Updating pip and setuptools...
".venv\Scripts\python.exe" -m pip install --upgrade pip wheel "setuptools<81"
if errorlevel 1 (
    echo [ERROR] Failed to update pip inside .venv.
    pause
    exit /b 1
)

echo [3/4] Installing PyTorch - auto-detecting NVIDIA GPU...
set "HAS_GPU=0"
where nvidia-smi >nul 2>&1
if not errorlevel 1 set "HAS_GPU=1"

if "%HAS_GPU%"=="1" (
    echo NVIDIA GPU detected! Installing CUDA 12.4 PyTorch - compatible with GTX 10-series through RTX 40-series...
    ".venv\Scripts\python.exe" -m pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
) else (
    echo No NVIDIA GPU detected. Installing CPU-mode PyTorch...
    ".venv\Scripts\python.exe" -m pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0
)
if errorlevel 1 (
    echo [ERROR] PyTorch install failed.
    pause
    exit /b 1
)

echo [4/4] Installing Demucs, Faster-Whisper, and GHWT_Factory packages...
if "%HAS_GPU%"=="1" (
    ".venv\Scripts\python.exe" -m pip install -c constraints.txt --extra-index-url https://download.pytorch.org/whl/cu124 -r requirements.txt
) else (
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt "torch==2.6.0" "torchvision==0.21.0" "torchaudio==2.6.0" "setuptools<81" "ctranslate2==4.5.0"
)
if errorlevel 1 (
    echo [ERROR] Package installation failed.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo   SETUP COMPLETE!
echo   Double-click Launch_GHWT_Factory.bat to start the app.
echo   (Optional: double-click Create_Desktop_Shortcut.bat for a Desktop icon.)
echo ============================================================
pause
exit /b 0

:find_python
set "PY_CMD="
py -3.12 -c "import sys; raise SystemExit(0)" >nul 2>&1
if not errorlevel 1 (
    set "PY_CMD=py -3.12"
    goto :eof
)
if exist "%LocalAppData%\Programs\Python\Python312\python.exe" (
    set "PY_CMD="%LocalAppData%\Programs\Python\Python312\python.exe""
    goto :eof
)
if exist "C:\Program Files\Python312\python.exe" (
    set "PY_CMD="C:\Program Files\Python312\python.exe""
    goto :eof
)
py -3.11 -c "import sys; raise SystemExit(0)" >nul 2>&1
if not errorlevel 1 (
    set "PY_CMD=py -3.11"
    goto :eof
)
if exist "%LocalAppData%\Programs\Python\Python311\python.exe" (
    set "PY_CMD="%LocalAppData%\Programs\Python\Python311\python.exe""
    goto :eof
)
python -c "import sys; raise SystemExit(0 if (3,11)<=sys.version_info[:2]<=(3,12) else 1)" >nul 2>&1
if not errorlevel 1 (
    set "PY_CMD=python"
    goto :eof
)
goto :eof
