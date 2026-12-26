@echo off
title GHWT_Factory - Share LAN Update (Host PC)
cd /d "%~dp0"
echo ============================================================
echo   GHWT_Factory - Share Code Updates on Same WiFi / LAN
echo ============================================================
echo.
echo SAFETY NOTE:
echo   - Only use on a trusted home WiFi / LAN network.
echo   - Update endpoints are READ-ONLY and serve CODE ONLY.
echo   - NEVER shares inbox/, work/, ready_to_edit/, exports/,
echo     .venv/, or .cache/ AI models.
echo   - If Windows Firewall prompts, allow "Private networks".
echo.
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Python environment ^(.venv^) not found in %~dp0
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -c "from scripts.update_app import get_local_lan_ips; ips=get_local_lan_ips(); print('  Host LAN URL(s):'); [print(f'    http://{ip}:7860') for ip in ips] if ips else print('    (no LAN IPv4 detected)')"
echo.
echo On your SECOND PC, simply double-click: Update_From_LAN.bat
echo (Or open the GUI "SYNC / UPDATE OTHER PC" panel to copy the URL.)
echo.
".venv\Scripts\python.exe" launch_gui.py --host 0.0.0.0 --port 7860
if errorlevel 1 (
    echo.
    echo GHWT_Factory exited with an error. Press any key to close.
    pause
)
