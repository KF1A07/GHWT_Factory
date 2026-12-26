@echo off
title Create GHWT_Factory Desktop Shortcut
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ws = New-Object -ComObject WScript.Shell; $desk = [Environment]::GetFolderPath('Desktop'); $sc = $ws.CreateShortcut((Join-Path $desk 'GHWT Factory.lnk')); $sc.TargetPath = (Join-Path '%~dp0' 'Launch_GHWT_Factory.bat'); $sc.WorkingDirectory = '%~dp0'; $sc.Description = 'Launch GHWT_Factory Hardware Deck'; $sc.Save(); Write-Host 'Desktop shortcut created: GHWT Factory.lnk'"
echo.
echo Done! You can now launch GHWT_Factory anytime from your Desktop.
pause
