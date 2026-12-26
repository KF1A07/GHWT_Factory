"""One-click launcher for GHWT_Factory Skeuomorphic Hardware Deck GUI.

Non-tech-friendly behavior:
- If an up-to-date GHWT_Factory server is already running on localhost:7860,
  simply opens the GUI window without throwing a port-in-use error.
- If a stale/older server is running on port 7860, cleanly asks it to shut down
  via `/api/shutdown` and starts the fresh server automatically.
- Opens in Firefox when installed (falling back to the system default browser)
  so both the workstation window and external lyrics/chord lookup tabs stay in Firefox.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path
from typing import Optional

from gui_server import compute_backend_code_mtime, create_server


def _get_running_status(url: str) -> Optional[dict]:
    try:
        with urllib.request.urlopen(f"{url}/api/status", timeout=1.2) as resp:
            if resp.status == 200:
                return json.loads(resp.read().decode("utf-8"))
    except Exception:
        pass
    return None


def _request_shutdown(url: str) -> None:
    try:
        req = urllib.request.Request(f"{url}/api/shutdown", data=b"{}", method="POST")
        with urllib.request.urlopen(req, timeout=2.0):
            pass
    except Exception:
        pass


def find_firefox_executable() -> Optional[str]:
    """Locate Mozilla Firefox executable on Windows/Linux/macOS."""
    candidates = [
        shutil.which("firefox"),
        r"C:\Program Files\Mozilla Firefox\firefox.exe",
        r"C:\Program Files (x86)\Mozilla Firefox\firefox.exe",
        str(Path.home() / "AppData" / "Local" / "Mozilla Firefox" / "firefox.exe"),
    ]
    for exe in candidates:
        if exe and Path(exe).exists():
            return str(Path(exe))
    return None


def _open_desktop_window(url: str, delay: float = 0.55) -> None:
    if delay > 0:
        time.sleep(delay)
    firefox_exe = find_firefox_executable()
    if firefox_exe:
        try:
            subprocess.Popen(
                [firefox_exe, "-new-window", url],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return
        except Exception:
            pass
    webbrowser.open(url)


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch GHWT_Factory Hardware Deck GUI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-browser", action="store_true", help="Start server without opening a window")
    args = parser.parse_args()

    local_host = "127.0.0.1" if args.host in ("0.0.0.0", "::", "") else args.host
    url = f"http://{local_host}:{args.port}"
    running = _get_running_status(url)
    if running is not None:
        disk_mtime = compute_backend_code_mtime(Path(__file__).resolve().parent)
        live_mtime = float(running.get("server_code_mtime") or 0.0)
        has_v2_queue = isinstance(running.get("queue"), dict)
        needs_lan_rebind = (args.host in ("0.0.0.0", "::", "")) and not bool(running.get("lan_enabled"))
        if has_v2_queue and abs(disk_mtime - live_mtime) < 1.0 and not needs_lan_rebind:
            print(f"GHWT_Factory is already running at {url} — opening the window...")
            if not args.no_browser:
                _open_desktop_window(url, delay=0.0)
            return 0
        if needs_lan_rebind:
            print("Restarting GHWT_Factory server bound to 0.0.0.0 to enable LAN update sharing...")
        else:
            print("Detected an older GHWT_Factory server on port 7860 — upgrading seamlessly...")
        _request_shutdown(url)
        for _ in range(25):
            time.sleep(0.2)
            if _get_running_status(url) is None:
                break

    httpd, app = create_server(host=args.host, port=args.port)
    print("============================================================")
    print("  GHWT_Factory is running!")
    print(f"  Window URL: {url}")
    if args.host in ("0.0.0.0", "::", ""):
        net = app.get_lan_network_info()
        print("  LAN Update Sharing: ACTIVE (read-only code-only bundle)")
        for lu in net["lan_urls"]:
            print(f"  Second PC URL: {lu}")
    print("  Keep this window open while using the app.")
    print("  Close this window (or press Ctrl+C) when you are done.")
    print("============================================================")

    if not args.no_browser:
        threading.Thread(target=_open_desktop_window, args=(url, 0.55), daemon=True).start()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nGHWT_Factory stopped.")
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
