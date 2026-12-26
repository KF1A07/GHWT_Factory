"""Tests for GHWT_Factory LAN / offline update system and /api/lan_update/* endpoints."""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import threading
import urllib.request
import zipfile
from pathlib import Path
from typing import List, Tuple

import pytest
import yaml

from gui_server import create_server
from scripts.export_bundle import (
    INCLUDE_ROOT_FILES,
    build_bundle_manifest,
    build_shareable_zip_bytes,
    collect_bundle_files,
)
from scripts.update_app import (
    BACKUP_ROOT_DIR,
    UPDATE_SOURCE_FILE,
    apply_update_zip,
    download_lan_bundle,
    fetch_lan_update_info,
    load_saved_update_source,
    normalize_server_url,
    save_update_source,
)


def _seed_fake_app(root: Path, *, app_ver: str = "v1", req_text: str = "numpy==1.26.4\n", extra_cfg: dict | None = None) -> None:
    """Create a minimal realistic GHWT_Factory workspace with personal/cache data."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "gui").mkdir(exist_ok=True)
    (root / "scripts").mkdir(exist_ok=True)
    (root / "tests").mkdir(exist_ok=True)
    (root / ".agents").mkdir(exist_ok=True)

    (root / "gui_server.py").write_text(f"# server {app_ver}\n", encoding="utf-8")
    (root / "launch_gui.py").write_text(f"# launch {app_ver}\n", encoding="utf-8")
    (root / "run_pipeline.py").write_text(f"# pipe {app_ver}\n", encoding="utf-8")
    (root / "Launch_GHWT_Factory.bat").write_text("@echo off\n", encoding="utf-8")
    (root / "Share_LAN_Update.bat").write_text("@echo off\n", encoding="utf-8")
    (root / "Update_From_LAN.bat").write_text("@echo off\n", encoding="utf-8")
    (root / "Update_From_Zip.bat").write_text("@echo off\n", encoding="utf-8")
    (root / "requirements.txt").write_text(req_text, encoding="utf-8")
    (root / "constraints.txt").write_text("torch==2.6.0+cu124\n", encoding="utf-8")
    (root / ".env").write_text("HF_HOME=.cache/huggingface\n", encoding="utf-8")
    (root / "gui" / "index.html").write_text(f"<html>{app_ver}</html>\n", encoding="utf-8")
    (root / "gui" / "app.js").write_text(f"// {app_ver}\n", encoding="utf-8")
    (root / "scripts" / "demo.py").write_text(f"VER = '{app_ver}'\n", encoding="utf-8")
    (root / "scripts" / "update_app.py").write_text("# updater\n", encoding="utf-8")
    (root / "scripts" / "__pycache__").mkdir(exist_ok=True)
    (root / "scripts" / "__pycache__" / "demo.cpython-312.pyc").write_bytes(b"\x00\x01")

    cfg = {
        "paths": {"inbox": "inbox", "work": "work", "ready_to_edit": "ready_to_edit", "exports": "exports", "cache_dir": ".cache"},
        "vocals": {"whisperx_model": "medium", "language": "auto"},
        "instruments": {"note_density": 1.0},
    }
    if extra_cfg:
        for k, v in extra_cfg.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    (root / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    # Sensitive/heavy local dirs that MUST NEVER be bundled or overwritten
    for rel, content in [
        ("inbox/my_song/audio.mp3", b"PRIVATE_AUDIO"),
        ("work/my_song/manifest.json", b'{"status":"done"}'),
        ("ready_to_edit/my_song/notes.mid", b"MThd_PRIVATE"),
        ("exports/GHWT_DE/mod/song.pak.xen", b"PAK"),
        (".venv/Scripts/python.exe", b"VENV_PY"),
        (".cache/huggingface/hub/model.bin", b"HUGE_MODEL"),
    ]:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content)


def test_export_bundle_includes_updater_files_and_excludes_private_data(tmp_path: Path) -> None:
    assert "Share_LAN_Update.bat" in INCLUDE_ROOT_FILES
    assert "Update_From_LAN.bat" in INCLUDE_ROOT_FILES
    assert "Update_From_Zip.bat" in INCLUDE_ROOT_FILES

    host = tmp_path / "host"
    _seed_fake_app(host, app_ver="v1")

    files = collect_bundle_files(root=host, include_models=False)
    rels = {f.relative_to(host).as_posix() for f in files}
    assert "Share_LAN_Update.bat" in rels
    assert "Update_From_LAN.bat" in rels
    assert "Update_From_Zip.bat" in rels
    assert "scripts/update_app.py" in rels
    assert "gui/app.js" in rels
    assert not any(r.startswith(("inbox/", "work/", "ready_to_edit/", "exports/", ".venv/", ".cache/")) for r in rels)
    assert not any("__pycache__" in r or r.endswith(".pyc") for r in rels)

    m1 = build_bundle_manifest(root=host, include_models=False)
    m2 = build_bundle_manifest(root=host, include_models=False)
    assert m1["version_hash"] == m2["version_hash"]
    assert m1["file_count"] == len(files)

    zip_bytes, zmeta = build_shareable_zip_bytes(root=host, include_models=False)
    assert zmeta["version_hash"] == m1["version_hash"]
    assert zmeta["zip_bytes"] == len(zip_bytes)
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        names = set(zf.namelist())
        assert "GHWT_Factory/update_manifest.json" in names
        assert "GHWT_Factory/gui/app.js" in names
        assert "GHWT_Factory/inbox/.gitkeep" in names
        assert not any("PRIVATE_AUDIO" in n or "my_song" in n or ".cache/" in n or ".venv/" in n for n in names)

    # Modifying a code file changes version_hash
    (host / "gui" / "app.js").write_text("// v2\n", encoding="utf-8")
    m3 = build_bundle_manifest(root=host, include_models=False)
    assert m3["version_hash"] != m1["version_hash"]


def test_update_app_preserves_songs_venv_cache_and_config_overrides(tmp_path: Path) -> None:
    host = tmp_path / "host"
    client = tmp_path / "client"
    _seed_fake_app(host, app_ver="v2", req_text="numpy==1.26.4\n", extra_cfg={"instruments": {"brand_new_knob": "turbo"}})
    _seed_fake_app(client, app_ver="v1", req_text="numpy==1.26.4\n", extra_cfg={"vocals": {"whisperx_model": "small"}})
    (client / ".env").write_text("HF_HOME=D:/custom_cache\n", encoding="utf-8")
    save_update_source("192.168.1.50", app_root=client)
    assert load_saved_update_source(app_root=client) == "http://192.168.1.50:7860"
    assert normalize_server_url("192.168.1.99/") == "http://192.168.1.99:7860"

    zip_bytes, _ = build_shareable_zip_bytes(root=host, include_models=False)
    zip_path = tmp_path / "patch_v2.zip"
    zip_path.write_bytes(zip_bytes)

    pip_calls: List[Tuple[Path, bool]] = []

    def _fake_pip(root: Path, use_gpu: bool) -> Tuple[bool, str]:
        pip_calls.append((root, use_gpu))
        return True, "ok"

    # Dry-run must make zero changes
    dry = apply_update_zip(zip_path, app_root=client, dry_run=True, pip_runner=_fake_pip)
    assert dry["dry_run"] is True
    assert "gui/app.js" in dry["updated_files"]
    assert (client / "gui" / "app.js").read_text(encoding="utf-8") == "// v1\n"
    assert not pip_calls

    # Real apply updates code, preserves local data/overrides, merges only new config key, skips pip
    res = apply_update_zip(zip_path, app_root=client, pip_runner=_fake_pip, source_label="test")
    assert res["ok"] is True
    assert res["requirements_changed"] is False
    assert res["pip_ran"] is False
    assert not pip_calls
    assert res["backup_dir"] is not None
    assert (client / "gui" / "app.js").read_text(encoding="utf-8") == "// v2\n"
    assert (Path(res["backup_dir"]) / "gui" / "app.js").read_text(encoding="utf-8") == "// v1\n"

    # Preserved private data & .env & .update_source
    assert (client / "inbox" / "my_song" / "audio.mp3").read_bytes() == b"PRIVATE_AUDIO"
    assert (client / "work" / "my_song" / "manifest.json").read_bytes() == b'{"status":"done"}'
    assert (client / "ready_to_edit" / "my_song" / "notes.mid").read_bytes() == b"MThd_PRIVATE"
    assert (client / "exports" / "GHWT_DE" / "mod" / "song.pak.xen").read_bytes() == b"PAK"
    assert (client / ".venv" / "Scripts" / "python.exe").read_bytes() == b"VENV_PY"
    assert (client / ".cache" / "huggingface" / "hub" / "model.bin").read_bytes() == b"HUGE_MODEL"
    assert (client / ".env").read_text(encoding="utf-8") == "HF_HOME=D:/custom_cache\n"
    assert (client / UPDATE_SOURCE_FILE).read_text(encoding="utf-8").strip() == "http://192.168.1.50:7860"

    # config.yaml keeps user override (`small`) AND receives new key (`brand_new_knob`)
    merged_cfg = yaml.safe_load((client / "config.yaml").read_text(encoding="utf-8"))
    assert merged_cfg["vocals"]["whisperx_model"] == "small"
    assert merged_cfg["instruments"]["brand_new_knob"] == "turbo"
    assert "instruments.brand_new_knob" in res["merged_config_keys"]
    assert (client / BACKUP_ROOT_DIR).is_dir()


def test_update_app_runs_pip_only_when_requirements_change(tmp_path: Path) -> None:
    host = tmp_path / "host"
    client = tmp_path / "client"
    _seed_fake_app(host, app_ver="v3", req_text="numpy==1.26.4\nscipy==1.14.0\n")
    _seed_fake_app(client, app_ver="v2", req_text="numpy==1.26.4\n")

    zip_bytes, _ = build_shareable_zip_bytes(root=host, include_models=False)
    zp = tmp_path / "patch_req.zip"
    zp.write_bytes(zip_bytes)

    calls: List[Tuple[Path, bool]] = []
    res = apply_update_zip(zp, app_root=client, pip_runner=lambda r, g: (calls.append((r, g)) or (True, "installed")))
    assert res["requirements_changed"] is True
    assert res["pip_ran"] is True
    assert res["pip_ok"] is True
    assert len(calls) == 1
    assert "scipy==1.14.0" in (client / "requirements.txt").read_text(encoding="utf-8")


def test_update_app_rejects_zip_slip_and_ignores_protected_entries(tmp_path: Path) -> None:
    client = tmp_path / "client"
    _seed_fake_app(client, app_ver="v1")

    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("GHWT_Factory/../escaped.txt", "boom")
    with pytest.raises(ValueError, match="traversal"):
        apply_update_zip(evil_zip, app_root=client, skip_pip=True)

    prot_zip = tmp_path / "prot.zip"
    with zipfile.ZipFile(prot_zip, "w") as zf:
        zf.writestr("GHWT_Factory/inbox/my_song/audio.mp3", b"OVERWRITTEN")
        zf.writestr("GHWT_Factory/.venv/Scripts/python.exe", b"OVERWRITTEN")
        zf.writestr("GHWT_Factory/.cache/huggingface/hub/model.bin", b"OVERWRITTEN")
        zf.writestr("GHWT_Factory/scripts/demo.py", "VER = 'safe'\n")
    res = apply_update_zip(prot_zip, app_root=client, skip_pip=True)
    assert res["updated_files"] == ["scripts/demo.py"]
    assert (client / "inbox" / "my_song" / "audio.mp3").read_bytes() == b"PRIVATE_AUDIO"
    assert (client / ".venv" / "Scripts" / "python.exe").read_bytes() == b"VENV_PY"
    assert (client / ".cache" / "huggingface" / "hub" / "model.bin").read_bytes() == b"HUGE_MODEL"


def test_update_app_leaves_config_yaml_untouched_when_no_new_keys(tmp_path: Path) -> None:
    host = tmp_path / "host"
    client = tmp_path / "client"
    _seed_fake_app(host, app_ver="v2")
    _seed_fake_app(client, app_ver="v1")
    commented = "# user comment\npaths:\n  inbox: inbox\n  work: work\n  ready_to_edit: ready_to_edit\n  exports: exports\n  cache_dir: .cache\nvocals:\n  whisperx_model: small\n  language: en\ninstruments:\n  note_density: 1.2\n"
    (client / "config.yaml").write_text(commented, encoding="utf-8")

    zip_bytes, _ = build_shareable_zip_bytes(root=host, include_models=False)
    zp = tmp_path / "patch.zip"
    zp.write_bytes(zip_bytes)

    res = apply_update_zip(zp, app_root=client, skip_pip=True)
    assert "config.yaml" in res["preserved_files"]
    assert not res["merged_config_keys"]
    assert (client / "config.yaml").read_text(encoding="utf-8") == commented


def test_gui_server_lan_update_endpoints_and_client_pull(tmp_path: Path) -> None:
    host = tmp_path / "host"
    client = tmp_path / "client"
    _seed_fake_app(host, app_ver="lan_v2")
    _seed_fake_app(client, app_ver="lan_v1")

    httpd, app = create_server(host="127.0.0.1", port=0, root=host, config_path=host / "config.yaml")
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    base_url = f"http://127.0.0.1:{port}"
    try:
        # /api/status reports bind state
        with urllib.request.urlopen(f"{base_url}/api/status", timeout=5) as resp:
            status = json.loads(resp.read().decode("utf-8"))
        assert status["bind_host"] == "127.0.0.1"
        assert status["lan_enabled"] is False
        assert isinstance(status["lan_urls"], list)

        # /api/lan_update/info returns clean manifest
        info = fetch_lan_update_info(base_url, timeout=5)
        assert info is not None
        assert info["app"] == "GHWT_Factory"
        assert info["bundle_url"] == "/api/lan_update/bundle.zip"
        assert info["zip_bytes"] > 0
        ver1 = info["version_hash"]

        # Cache hit & invalidation when a code file changes
        cached_bytes, _ = app.get_lan_update_bundle()
        assert len(cached_bytes) == info["zip_bytes"]
        (host / "scripts" / "demo.py").write_text("VER = 'lan_v3'\n", encoding="utf-8")
        info2 = fetch_lan_update_info(base_url, timeout=5)
        assert info2 is not None and info2["version_hash"] != ver1

        # Download bundle.zip and apply safely to second PC workspace
        dl_zip = tmp_path / "downloaded.zip"
        download_lan_bundle(base_url, dl_zip, timeout=10)
        with zipfile.ZipFile(dl_zip, "r") as zf:
            names = zf.namelist()
            assert not any("PRIVATE_AUDIO" in n or "my_song" in n or ".cache/" in n or ".venv/" in n for n in names)

        res = apply_update_zip(dl_zip, app_root=client, skip_pip=True, source_label=base_url)
        assert res["ok"] is True
        assert res["version_hash"] == info2["version_hash"]
        assert "VER = 'lan_v3'" in (client / "scripts" / "demo.py").read_text(encoding="utf-8")
        assert (client / "inbox" / "my_song" / "audio.mp3").read_bytes() == b"PRIVATE_AUDIO"
        assert (client / ".cache" / "huggingface" / "hub" / "model.bin").read_bytes() == b"HUGE_MODEL"

        # Check Content-Type & X-GHWT-Version-Hash headers directly
        with urllib.request.urlopen(f"{base_url}/api/lan_update/bundle.zip", timeout=5) as resp:
            assert resp.headers.get("Content-Type") == "application/zip"
            assert resp.headers.get("X-GHWT-Version-Hash") == info2["version_hash"]
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_gui_contains_nle_editor_and_lan_sync_controls() -> None:
    repo = Path(__file__).resolve().parent.parent
    html = (repo / "gui" / "index.html").read_text(encoding="utf-8")
    js = (repo / "gui" / "app.js").read_text(encoding="utf-8")
    for needle in [
        "btnLanSync",
        "lanSyncModal",
        "edKeymapSel",
        "edShuttleBadge",
        "btnEdToolBlade",
        "btnEdToolTrackFwd",
        "btnEdSnap",
        "btnEdShortcuts",
        "btnEdLoopIO",
        "btnEdLiftIO",
        "btnEdRippleIO",
        "shortcutsModal",
        "markerModal",
    ]:
        assert needle in html, f"Missing {needle} in gui/index.html"
    for needle in [
        "NLE_KEYMAPS",
        "davinci",
        "premiere",
        "shuttleForward",
        "shuttleReverse",
        "shuttlePause",
        "stepBySnap",
        "editorRazorAtPlayhead",
        "editorSplitNoteAt",
        "editorTrackSelectForward",
        "editorLiftInOut",
        "editorRippleDeleteInOut",
        "editorTrimSelectedToPlayhead",
        "editorMarkSelectionIO",
        "addOrEditMarkerAtPlayhead",
        "refreshLanSyncModal",
        "listUnsavedDraftsForSong",
        "flushUnsavedDraftsForSong",
        "UNSAVED TO MIDI* (BROWSER DRAFT)",
        "fmtLocalTimestamp",
    ]:
        assert needle in js, f"Missing {needle} in gui/app.js"


def test_update_from_lan_bat_bootstraps_missing_update_app(tmp_path: Path) -> None:
    """Copying ONLY Update_From_LAN.bat onto an older PC (missing scripts/update_app.py) must
    bootstrap scripts/update_app.py from the LAN host and apply the update safely."""
    repo = Path(__file__).resolve().parent.parent
    host = tmp_path / "host"
    client = tmp_path / "client"
    _seed_fake_app(host, app_ver="boot_v2")
    _seed_fake_app(client, app_ver="boot_v1")

    # Seed host with the real scripts/update_app.py so the served bundle runs real updater logic
    shutil.copy2(repo / "scripts" / "update_app.py", host / "scripts" / "update_app.py")
    shutil.copy2(repo / "Update_From_LAN.bat", host / "Update_From_LAN.bat")

    # Simulate an older PC: ONLY Update_From_LAN.bat copied over; no scripts/update_app.py and no fake .venv binary
    shutil.copy2(repo / "Update_From_LAN.bat", client / "Update_From_LAN.bat")
    (client / "scripts" / "update_app.py").unlink()
    shutil.rmtree(client / ".venv")

    httpd, _ = create_server(host="127.0.0.1", port=0, root=host, config_path=host / "config.yaml")
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    base_url = f"http://127.0.0.1:{port}"
    try:
        env = dict(os.environ)
        env["GHWT_NO_PAUSE"] = "1"
        env["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{env.get('PATH', '')}"
        proc = subprocess.run(
            ["cmd", "/c", str(client / "Update_From_LAN.bat"), base_url, "--skip-pip", "--non-interactive"],
            cwd=str(client),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode == 0, f"Bootstrap failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        assert (client / "scripts" / "update_app.py").is_file()
        assert (client / "gui" / "app.js").read_text(encoding="utf-8") == "// boot_v2\n"
        # Personal files & caches must remain untouched
        assert (client / "inbox" / "my_song" / "audio.mp3").read_bytes() == b"PRIVATE_AUDIO"
        assert (client / ".cache" / "huggingface" / "hub" / "model.bin").read_bytes() == b"HUGE_MODEL"
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_github_updater_strips_branch_prefix_tracks_sha_and_preserves_user_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scripts.update_app as upd

    assert upd.DEFAULT_GITHUB_REPO == "KF1A07/GHWT_Factory"
    assert upd.normalize_github_repo("https://github.com/KF1A07/GHWT_Factory.git") == "KF1A07/GHWT_Factory"
    assert upd.normalize_github_repo("KF1A07/GHWT_Factory") == "KF1A07/GHWT_Factory"

    client = tmp_path / "client"
    _seed_fake_app(client, app_ver="gh_v1")
    # Also simulate a local .git folder that must never be touched by ZIP updates
    (client / ".git").mkdir()
    (client / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")

    # Build a GitHub-style branch archive wrapped in `GHWT_Factory-main/`
    gh_zip = tmp_path / "GHWT_Factory-main.zip"
    with zipfile.ZipFile(gh_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("GHWT_Factory-main/gui/app.js", "// gh_v2_from_github\n")
        zf.writestr("GHWT_Factory-main/scripts/demo.py", "VER = 'gh_v2'\n")
        zf.writestr("GHWT_Factory-main/requirements.txt", "mido==1.3.3\n")
        zf.writestr("GHWT_Factory-main/constraints.txt", "torch==2.6.0+cu124\n")
        zf.writestr("GHWT_Factory-main/inbox/should_skip.mp3", b"BAD")

    fake_sha = "abcdef1234567890abcdef1234567890abcdef12"
    monkeypatch.setattr(
        upd,
        "fetch_github_latest_commit",
        lambda repo, branch, timeout=8.0, token=None: {
            "repo": repo,
            "branch": branch,
            "sha": fake_sha,
            "short_sha": fake_sha[:7],
            "message": "Two-flow charter + Clone Hero import",
            "committed_at": "2026-12-26T18:00:00Z",
            "html_url": f"https://github.com/{repo}/commit/{fake_sha}",
            "repo_url": f"https://github.com/{repo}",
            "zip_url": f"https://codeload.github.com/{repo}/zip/refs/heads/{branch}",
        },
    )

    def _fake_download(repo, branch, dest_zip, timeout=60.0, token=None):
        shutil.copy2(gh_zip, dest_zip)
        return dest_zip

    monkeypatch.setattr(upd, "download_github_archive", _fake_download)

    # First run: applies update cleanly, preserves personal files & .git
    res1 = upd.update_from_github(app_root=client, skip_pip=True)
    assert res1["ok"] is True
    assert res1["already_up_to_date"] is False
    assert res1["remote_short_sha"] == "abcdef1"
    assert (client / "gui" / "app.js").read_text(encoding="utf-8") == "// gh_v2_from_github\n"
    assert (client / "inbox" / "my_song" / "audio.mp3").read_bytes() == b"PRIVATE_AUDIO"
    assert not (client / "inbox" / "should_skip.mp3").exists()
    assert (client / ".git" / "HEAD").read_text(encoding="utf-8") == "ref: refs/heads/main\n"

    # Second run: detects saved installed_github_sha and reports already_up_to_date!
    res2 = upd.update_from_github(app_root=client, skip_pip=True)
    assert res2["ok"] is True and res2["already_up_to_date"] is True

    # Verify live HTTP endpoints GET /api/github_update/check and POST /api/github_update/apply
    httpd, _ = create_server(host="127.0.0.1", port=0, root=client, config_path=client / "config.yaml")
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    base_url = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base_url}/api/github_update/check", timeout=5) as resp:
            assert resp.status == 200
            chk = json.loads(resp.read().decode("utf-8"))
        assert chk["ok"] is True and chk["up_to_date"] is True and chk["remote_short_sha"] == "abcdef1"

        req = urllib.request.Request(
            f"{base_url}/api/github_update/apply",
            data=json.dumps({"force": False}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 200
            app_res = json.loads(resp.read().decode("utf-8"))
        assert app_res["ok"] is True and app_res["already_up_to_date"] is True
    finally:
        httpd.shutdown()
        httpd.server_close()

