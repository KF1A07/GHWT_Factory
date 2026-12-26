@echo off
setlocal EnableExtensions
title GHWT_Factory - Publish Update To GitHub (KF1A07/GHWT_Factory)
cd /d "%~dp0"
echo ============================================================
echo   GHWT_Factory - Publish Code Update to GitHub
echo   Repo: https://github.com/KF1A07/GHWT_Factory (main)
echo ============================================================
echo.
where git >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Git is not installed on this PC.
    if not defined GHWT_NO_PAUSE pause
    exit /b 1
)
if not exist ".git" (
    echo [ERROR] This folder is not a git checkout yet.
    if not defined GHWT_NO_PAUSE pause
    exit /b 1
)

echo Checking changed code files (songs, .env, .venv, .cache, .zip are ignored):
git status -s
echo.
set "COMMIT_MSG=%~1"
if not defined COMMIT_MSG (
    set /p "COMMIT_MSG=Commit message (leave blank for auto-timestamp): "
)
if not defined COMMIT_MSG (
    for /f "tokens=1-3 delims= " %%a in ('powershell -NoProfile -Command "Get-Date -Format 'yyyy-MM-dd HH:mm'"') do set "COMMIT_MSG=Update GHWT_Factory (%%a %%b)"
)

git add -A
git diff --cached --quiet
if not errorlevel 1 (
    echo [INFO] No new code changes to commit. Pushing any unpushed commits...
) else (
    git commit -m "%COMMIT_MSG%"
    if errorlevel 1 (
        echo [ERROR] git commit failed.
        if not defined GHWT_NO_PAUSE pause
        exit /b 1
    )
)

git push origin main
set "PUSH_RC=%ERRORLEVEL%"
echo.
if "%PUSH_RC%"=="0" (
    echo [OK] Published! Other PCs can now double-click Update_From_GitHub.bat or click UPDATE FROM GITHUB in the GUI.
) else (
    echo [ERROR] git push failed (exit %PUSH_RC%).
)
if not defined GHWT_NO_PAUSE pause
exit /b %PUSH_RC%
