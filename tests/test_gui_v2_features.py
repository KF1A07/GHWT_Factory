"""Integration tests for GHWT_Factory GUI v2 server features:
- Library state (`library_state.json`), tick-off, bulk state, diagnostics & category computation
- Unified exports discovery (`exports/GHWT_DE/`, `exports/Clone_Hero/`) & `/api/open_exports`
- Sequential Job Queue (`GET /api/queue`, `add`, `reorder`, `remove`, `clear`, `enqueue: true`)
- New config keys (`gameplay_enhancement`, `sustain_sensitivity`, `rhythm_fill`, `ghwt_accent_mode`)
  and `/api/syllabify` `ghwt_ascii` output
- Interactive MIDI Note Editor endpoints (`/api/chart/<slug>/edit`, `/api/chart/<slug>/undo`)
- Mocked online lookup & YouTube search/import endpoints (`/api/input/search`,
  `/api/input/import_youtube`, `/api/lookup/refresh`, `/api/lookup/chords`)
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Tuple

import numpy as np
import pytest
import soundfile as sf
import yaml

import gui_server
from gui_server import create_server
from scripts.common import SongBlueprint, SongMeta
from tests.test_midi_and_reaper import _make_minimal_valid_midi


@pytest.fixture()
def gui_v2_server(tmp_path: Path):
    """Spin up gui_server on an ephemeral localhost port backed by an isolated temp workspace."""
    cfg_path = tmp_path / "config.yaml"
    cfg_data = {
        "paths": {
            "inbox": str(tmp_path / "inbox"),
            "work": str(tmp_path / "work"),
            "ready_to_edit": str(tmp_path / "ready_to_edit"),
            "exports": str(tmp_path / "exports"),
            "cache_dir": str(tmp_path / ".cache"),
        },
        "audio": {"target_sample_rate": 44100, "peak_normalize_db": -1.0},
        "stems": {"demucs_model": "htdemucs_6s", "demucs_segment": 7},
        "instruments": {
            "generate_star_power": True,
            "guitar_source": "auto",
            "gameplay_enhancement": "balanced",
            "sustain_sensitivity": "auto",
            "rhythm_fill": "auto",
        },
        "vocals": {
            "language": "auto",
            "whisperx_model": "medium",
            "compute_type": "int8",
            "phrase_gap_seconds": 1.5,
            "sanitize_hungarian_fonts": True,
            "ghwt_accent_mode": "creative",
        },
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")

    httpd, app = create_server(host="127.0.0.1", port=0, root=tmp_path, config_path=cfg_path)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", tmp_path, app
    finally:
        httpd.shutdown()
        httpd.server_close()


def _http_json(url: str, payload: Any = None) -> Tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(
        url,
        data=data,
        headers=headers,
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _write_stereo_wav(path: Path, mono: np.ndarray, sr: int = 22050) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    stereo = np.stack([mono, mono], axis=1).astype(np.float32)
    sf.write(str(path), stereo, sr, subtype="PCM_16")
    return path


def _seed_clean_song(
    root: Path,
    slug: str,
    artist: str = "Kispál",
    title: str = "Teszt Dal",
    year: int | None = 1998,
    genre: str = "Alternative Rock",
    with_lyrics: bool = True,
    with_notes_mid: bool = True,
) -> None:
    in_dir = root / "inbox" / slug
    wk_dir = root / "work" / slug
    rd_dir = root / "ready_to_edit" / slug
    in_dir.mkdir(parents=True, exist_ok=True)
    wk_dir.mkdir(parents=True, exist_ok=True)
    rd_dir.mkdir(parents=True, exist_ok=True)

    meta = {"artist": artist, "title": title, "genre": genre, "language": "hu"}
    if year is not None:
        meta["year"] = year
    (in_dir / "meta.yaml").write_text(yaml.safe_dump(meta, allow_unicode=True), encoding="utf-8")
    if with_lyrics:
        (in_dir / "lyrics.txt").write_text("Őszi világvége\n", encoding="utf-8")

    bp = SongBlueprint(
        meta=SongMeta(
            slug=slug,
            artist=artist,
            title=title,
            year=year,
            genre=genre,
            language="hu",
            source_audio="audio.wav",
            has_lyrics=with_lyrics,
        )
    )
    (wk_dir / "blueprint.json").write_text(bp.model_dump_json(indent=2), encoding="utf-8")
    if with_notes_mid:
        _make_minimal_valid_midi(rd_dir / "notes.mid", tpb=480)
        (wk_dir / "qa_report.json").write_text(
            json.dumps({"valid": True, "error_count": 0, "warning_count": 0, "findings": []}),
            encoding="utf-8",
        )


def test_song_state_tick_bulk_and_category_computation(gui_v2_server) -> None:
    base, root, _ = gui_v2_server

    # 1. Active (no notes.mid, has year & lyrics -> 0 warnings -> active)
    _seed_clean_song(root, "song_active", year=2001, with_lyrics=True, with_notes_mid=False)
    # 2. Ready to export (has notes.mid, clean diagnostics, no build yet)
    _seed_clean_song(root, "song_ready", year=2002, with_lyrics=True, with_notes_mid=True)
    # 3. Needs attention (missing year + missing lyrics -> warnings > 0)
    _seed_clean_song(root, "song_attn", year=None, with_lyrics=False, with_notes_mid=True)
    # 4. Exported (has notes.mid + fresh unified Clone Hero build)
    _seed_clean_song(root, "song_exported", artist="Pál Utcai", title="Utcán", year=1995, with_lyrics=True, with_notes_mid=True)
    ch_dir = root / "exports" / "Clone_Hero" / "Pál Utcai - Utcán"
    ch_dir.mkdir(parents=True, exist_ok=True)
    (ch_dir / "song.ini").write_text("[song]\nname = Utcán\nartist = Pál Utcai\n", encoding="utf-8")
    os.utime(root / "ready_to_edit" / "song_exported" / "notes.mid", (1000, 1000))
    os.utime(ch_dir / "song.ini", (2000, 2000))

    st, listing = _http_json(f"{base}/api/songs")
    assert st == 200
    by_slug = {s["slug"]: s for s in listing["songs"]}

    assert by_slug["song_active"]["category"] == "active"
    assert by_slug["song_ready"]["category"] == "ready_to_export"
    assert by_slug["song_ready"]["year"] == 2002
    assert by_slug["song_ready"]["genre"] == "Alternative Rock"
    assert by_slug["song_attn"]["category"] == "needs_attention"
    assert by_slug["song_attn"]["diagnostic_count"] >= 2
    assert by_slug["song_exported"]["category"] == "exported"
    assert by_slug["song_exported"]["builds"]["clone_hero"]["name"] == "Pál Utcai - Utcán"
    assert by_slug["song_exported"]["builds"]["clone_hero"]["outdated"] is False

    # Tick-off song_attn -> category becomes "ticked", persisted to work/library_state.json
    st_s, state_res = _http_json(
        f"{base}/api/songs/song_attn/state",
        {"ticked": True, "pinned": True, "notes": "Verified in REAPER"},
    )
    assert st_s == 200
    assert state_res["ok"] is True
    assert state_res["song"]["ticked"] is True
    assert state_res["song"]["ticked_at"] is not None
    assert state_res["song"]["pinned"] is True
    assert state_res["song"]["user_notes"] == "Verified in REAPER"
    assert state_res["song"]["category"] == "ticked"
    assert (root / "work" / "library_state.json").is_file()

    # Untick song_attn -> reverts to needs_attention
    _, untick = _http_json(f"{base}/api/songs/song_attn/state", {"ticked": False})
    assert untick["song"]["ticked"] is False
    assert untick["song"]["ticked_at"] is None
    assert untick["song"]["category"] == "needs_attention"

    # Bulk tick multiple songs
    st_b, bulk_res = _http_json(
        f"{base}/api/songs/bulk_state",
        {"slugs": ["song_active", "song_ready", "../bad_slug"], "ticked": True, "pinned": True},
    )
    assert st_b == 200
    assert bulk_res["ok"] is True
    assert bulk_res["updated"] == 2

    _, s_ready = _http_json(f"{base}/api/songs/song_ready")
    assert s_ready["ticked"] is True
    assert s_ready["pinned"] is True
    assert s_ready["category"] == "ticked"


def test_unified_exports_discovery_in_files_summary_and_open_exports(gui_v2_server, monkeypatch) -> None:
    base, root, _ = gui_v2_server
    slug = "queen_bohemian"
    _seed_clean_song(root, slug, artist="Queen", title="Bohemian Rhapsody", year=1975)

    # Place unified exports in exports/GHWT_DE/<checksum>/ and exports/Clone_Hero/<Artist - Title>/
    ghwt_dir = root / "exports" / "GHWT_DE" / "queenbohemianrhapsody"
    ch_dir = root / "exports" / "Clone_Hero" / "Queen - Bohemian Rhapsody"
    ghwt_dir.mkdir(parents=True, exist_ok=True)
    ch_dir.mkdir(parents=True, exist_ok=True)
    (ghwt_dir / "song.ini").write_text("[ModInfo]\nName=Bohemian Rhapsody\n", encoding="utf-8")
    (ch_dir / "song.ini").write_text("[song]\nname = Bohemian Rhapsody\nartist = Queen\n", encoding="utf-8")
    (ch_dir / "notes.mid").write_bytes(b"MThd")

    os.utime(root / "ready_to_edit" / slug / "notes.mid", (2000, 2000))
    os.utime(ghwt_dir / "song.ini", (1000, 1000))  # outdated
    os.utime(ch_dir / "song.ini", (3000, 3000))    # up to date

    st_f, files_res = _http_json(f"{base}/api/files/{slug}")
    assert st_f == 200
    assert files_res["exports_dir"] == str((root / "exports").resolve())
    assert files_res["ghwt_checksum"] == "queenbohemianrhapsody"
    assert Path(files_res["ghwt_mod_dir"]).resolve() == ghwt_dir.resolve()
    assert isinstance(files_res.get("ghwt_updated"), (int, float))
    assert files_res["clone_hero_folder"] == "Queen - Bohemian Rhapsody"
    assert Path(files_res["clone_hero_dir"]).resolve() == ch_dir.resolve()
    assert isinstance(files_res.get("clone_hero_updated"), (int, float))

    _, detail = _http_json(f"{base}/api/songs/{slug}")
    assert detail["builds"]["ghwt"]["outdated"] is True
    assert detail["builds"]["ghwt"]["name"] == "queenbohemianrhapsody"
    assert detail["builds"]["clone_hero"]["outdated"] is False
    assert detail["builds"]["clone_hero"]["name"] == "Queen - Bohemian Rhapsody"

    # Mock explorer Popen so /api/open_exports doesn't pop windows during tests
    opened_cmds = []
    monkeypatch.setattr(gui_server.subprocess, "Popen", lambda cmd, **kw: opened_cmds.append(cmd))
    st_oe, oe_res = _http_json(f"{base}/api/open_exports", {"subdir": "Clone_Hero"})
    assert st_oe == 200
    assert oe_res["ok"] is True
    assert Path(oe_res["opened"]).resolve() == (root / "exports" / "Clone_Hero").resolve()

    # Invalid subdir -> 400
    req_bad = urllib.request.Request(
        f"{base}/api/open_exports",
        data=json.dumps({"subdir": "../evil"}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(req_bad, timeout=5)
    assert exc_info.value.code == 400


def test_sequential_job_queue_execution_and_management(gui_v2_server, monkeypatch) -> None:
    base, root, app = gui_v2_server

    # 1. Verify /api/status exposes queue snapshot
    st_stat, stat = _http_json(f"{base}/api/status")
    assert st_stat == 200
    assert "queue" in stat
    assert stat["queue"]["running"] is False

    # 2. Seed a real song with stems so queued `export_clone_hero` executes end-to-end
    slug = "queue_ch_demo"
    _seed_clean_song(root, slug, artist="Tame Impala", title="Queue Song", year=2015)
    sr = 22050
    t = np.arange(int(2.0 * sr), dtype=np.float64) / sr
    tone = (0.20 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    for sname in ("vocals", "guitar", "other", "bass", "drums", "song"):
        _write_stereo_wav(root / "ready_to_edit" / slug / "stems" / f"{sname}.wav", tone, sr=sr)

    # Enqueue export_clone_hero via /api/queue/add (single-dict form)
    st_add, add_res = _http_json(
        f"{base}/api/queue/add",
        {"type": "export_clone_hero", "slug": slug, "audio_format": "wav"},
    )
    assert st_add == 200
    assert add_res["ok"] is True
    assert len(add_res["added"]) == 1
    job_id = add_res["added"][0]["id"]

    # Wait for sequential worker to finish
    deadline = time.time() + 15.0
    final_q = {}
    while time.time() < deadline:
        _, final_q = _http_json(f"{base}/api/queue")
        if any(h["id"] == job_id for h in final_q["history"]):
            break
        time.sleep(0.05)

    hist_item = next((h for h in final_q["history"] if h["id"] == job_id), None)
    assert hist_item is not None
    assert hist_item["status"] == "done", f"Queue job failed: {hist_item}"
    assert (root / "exports" / "Clone_Hero" / "Tame Impala - Queue Song" / "song.ini").is_file()

    # 3. Test pending queue reorder, remove, and clear deterministically using a gated dummy job
    gate = threading.Event()
    started = threading.Event()
    orig_exec = app.jobs._execute_queued_job

    def _gated_exec(job):
        if job.get("slug") == "gate_blocker":
            started.set()
            gate.wait(timeout=5.0)
            return True, {"blocked": True}, None, 0
        return orig_exec(job)

    monkeypatch.setattr(app.jobs, "_execute_queued_job", _gated_exec)
    try:
        st_m, m_res = _http_json(
            f"{base}/api/queue/add",
            {
                "items": [
                    {"type": "convert", "slug": "gate_blocker"},
                    {"type": "convert", "slug": "song_a"},
                    {"type": "convert", "slug": "song_b"},
                    {"type": "convert", "slug": "song_c"},
                ]
            },
        )
        assert st_m == 200
        assert len(m_res["added"]) == 4
        id_a = m_res["added"][1]["id"]
        id_b = m_res["added"][2]["id"]
        id_c = m_res["added"][3]["id"]

        assert started.wait(timeout=3.0)

        # Reorder song_b UP -> [song_b, song_a, song_c]
        _, reord = _http_json(f"{base}/api/queue/reorder", {"id": id_b, "direction": "up"})
        assert reord["ok"] is True
        assert [p["id"] for p in reord["queue"]["pending"]] == [id_b, id_a, id_c]

        # Remove song_a -> [song_b, song_c]
        _, rem = _http_json(f"{base}/api/queue/remove", {"id": id_a})
        assert rem["ok"] is True
        assert [p["id"] for p in rem["queue"]["pending"]] == [id_b, id_c]

        # Clear remaining pending -> []
        _, clr = _http_json(f"{base}/api/queue/clear", {})
        assert clr["ok"] is True
        assert clr["cleared"] == 2
        assert clr["queue"]["pending"] == []
    finally:
        gate.set()
        # Wait for blocker job to finish cleanly before teardown
        deadline2 = time.time() + 5.0
        while time.time() < deadline2:
            if not app.jobs.get_queue_snapshot()["running"]:
                break
            time.sleep(0.05)


def test_config_v2_keys_and_syllabify_ghwt_ascii(gui_v2_server) -> None:
    base, _, _ = gui_v2_server

    st, res = _http_json(
        f"{base}/api/config",
        {
            "gameplay_enhancement": "hero",
            "sustain_sensitivity": "long",
            "rhythm_fill": "full",
            "ghwt_accent_mode": "digraph",
        },
    )
    assert st == 200
    cfg = res["config"]
    assert cfg["instruments"]["gameplay_enhancement"] == "hero"
    assert cfg["instruments"]["sustain_sensitivity"] == "long"
    assert cfg["instruments"]["rhythm_fill"] == "full"
    assert cfg["vocals"]["ghwt_accent_mode"] == "digraph"

    # Invalid values must be ignored cleanly
    _, res_inv = _http_json(
        f"{base}/api/config",
        {
            "gameplay_enhancement": "invalid_preset",
            "sustain_sensitivity": "bogus",
            "rhythm_fill": "bogus",
            "ghwt_accent_mode": "bogus",
        },
    )
    assert res_inv["config"]["instruments"]["gameplay_enhancement"] == "hero"
    assert res_inv["config"]["vocals"]["ghwt_accent_mode"] == "digraph"

    # /api/syllabify uses config default accent_mode ("digraph")
    st_s1, syl1 = _http_json(
        f"{base}/api/syllabify",
        {"text": "Őszi világvége", "sanitize": True, "language": "hu"},
    )
    assert st_s1 == 200
    assert syl1["accent_mode"] == "digraph"
    assert syl1["lines"][0]["syllables"] == ["Ö-", "szi", "vi-", "lág-", "vé-", "ge"]
    assert syl1["lines"][0]["ghwt_ascii"] == ["Oe-", "szi", "vi-", "la'g-", "ve'-", "ge"]

    # Explicit override to "creative" and "plain"
    _, syl2 = _http_json(
        f"{base}/api/syllabify",
        {"text": "Őszi világvége", "sanitize": False, "language": "hu", "accent_mode": "creative"},
    )
    assert syl2["accent_mode"] == "creative"
    assert syl2["lines"][0]["ghwt_ascii"] == ["O''-", "szi", "vi-", "la'g-", "ve'-", "ge"]

    _, syl3 = _http_json(
        f"{base}/api/syllabify",
        {"text": "Őszi világvége", "sanitize": True, "language": "hu", "accent_mode": "plain"},
    )
    assert syl3["accent_mode"] == "plain"
    assert syl3["lines"][0]["ghwt_ascii"] == ["O-", "szi", "vi-", "lag-", "ve-", "ge"]


def test_chart_note_editor_edit_and_undo(gui_v2_server) -> None:
    base, root, _ = gui_v2_server
    slug = "editor_demo"
    _seed_clean_song(root, slug, artist="Test Band", title="Edit Song", year=2020)

    # Initial GET /api/chart/<slug> shows 1 expert guitar note & 0 backups
    st0, ch0 = _http_json(f"{base}/api/chart/{slug}")
    assert st0 == 200
    assert ch0["backup_count"] == 0
    assert len(ch0["guitar"]["difficulties"]["expert"]) == 1

    # Edit PART GUITAR Expert -> replace with 3 notes
    st_e, edit_res = _http_json(
        f"{base}/api/chart/{slug}/edit",
        {
            "part": "guitar",
            "difficulty": "expert",
            "cascade_difficulties": True,
            "notes": [
                {"tick": 480, "end_tick": 600, "lane": 0},
                {"tick": 960, "end_tick": 1080, "lane": 2},
                {"tick": 1440, "end_tick": 1680, "lane": 4},
            ],
        },
    )
    assert st_e == 200
    assert edit_res["ok"] is True
    assert edit_res["backups_remaining"] == 1
    assert edit_res["qa"]["valid"] is True
    assert len(edit_res["chart"]["guitar"]["difficulties"]["expert"]) == 3

    # Verify GET /api/chart/<slug> reports backup_count == 1
    _, ch1 = _http_json(f"{base}/api/chart/{slug}")
    assert ch1["backup_count"] == 1
    assert len(ch1["guitar"]["difficulties"]["expert"]) == 3

    # Undo restores original 1-note guitar chart & 0 backups remaining
    st_u, undo_res = _http_json(f"{base}/api/chart/{slug}/undo", {})
    assert st_u == 200
    assert undo_res["ok"] is True
    assert undo_res["backups_remaining"] == 0
    assert len(undo_res["chart"]["guitar"]["difficulties"]["expert"]) == 1

    # Second undo with 0 backups returns 404
    req_u2 = urllib.request.Request(
        f"{base}/api/chart/{slug}/undo",
        data=b"{}",
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(req_u2, timeout=5)
    assert exc_info.value.code == 404


def test_mocked_online_search_import_refresh_and_chords(gui_v2_server, monkeypatch) -> None:
    base, root, _ = gui_v2_server

    # 1. Mocked /api/input/search (happy path + partial failure isolation)
    monkeypatch.setattr(
        gui_server,
        "search_youtube",
        lambda q, limit=5: [
            {
                "id": "abc123XYZ90",
                "url": "https://www.youtube.com/watch?v=abc123XYZ90",
                "title": "30Y - Bogozd ki",
                "uploader": "30Y Official",
                "duration_sec": 212.0,
                "upload_year": 2006,
                "parsed_artist": "30Y",
                "parsed_title": "Bogozd ki",
                "thumbnail": "https://i.ytimg.com/vi/abc123XYZ90/hqdefault.jpg",
                "warnings": [],
            }
        ],
    )
    monkeypatch.setattr(
        gui_server,
        "lookup_song_metadata",
        lambda artist="", title="", query="", duration_sec=None: {
            "artist": "30Y",
            "title": "Bogozd ki",
            "year": 2006,
            "genre": "Alternative",
            "album": "Csészényi tér",
            "duration_sec": 212.0,
            "plain_lyrics": "Bogozd ki a csomót\n",
            "lyrics_source": "lrclib.net",
            "matched_sources": ["itunes", "lrclib"],
            "confidence": 0.94,
            "candidates": [],
            "warnings": [],
        },
    )

    st_s, s_res = _http_json(f"{base}/api/input/search", {"query": "30Y Bogozd ki", "limit": 3})
    assert st_s == 200
    assert s_res["ok"] is True
    assert s_res["is_url"] is False
    assert len(s_res["youtube_results"]) == 1
    assert s_res["metadata"]["year"] == 2006

    # Partial failure: search_youtube raises, metadata still succeeds!
    def _boom_yt(q, limit=5):
        raise RuntimeError("yt-dlp not installed")

    monkeypatch.setattr(gui_server, "search_youtube", _boom_yt)
    st_p, p_res = _http_json(
        f"{base}/api/input/search",
        {"query": "https://www.youtube.com/watch?v=abc123XYZ90"},
    )
    assert st_p == 200
    assert p_res["ok"] is True
    assert p_res["is_url"] is True
    assert p_res["youtube_results"] == []
    assert p_res["metadata"]["artist"] == "30Y"
    assert any("yt-dlp" in w for w in p_res["warnings"])

    # 2. Mocked /api/lookup/chords & /api/lookup/refresh
    monkeypatch.setattr(
        gui_server,
        "search_lrclib_lyrics",
        lambda artist="", title="", query="": [
            {"artist": "30Y", "title": "Bogozd ki", "plain_lyrics": "Bogozd ki a csomót\n"}
        ],
    )
    monkeypatch.setattr(
        gui_server,
        "find_and_verify_chords",
        lambda artist, title, stems_dir=None, audio_path=None, bpm=120.0, existing_chords="": {
            "status": "verified_online",
            "chords_text": "[Verse 1]\nAm F C G\n",
            "online_chords_text": "[Verse 1]\nAm F C G\n",
            "audio_analysis": None,
            "verification": {"match_ratio": 0.9, "match_percent": 90, "suggested_capo": 0},
            "source": "gitartab.hu",
            "source_url": "https://www.gitartab.hu/tab/1",
            "songsterr_url": "",
            "warnings": [],
        },
    )

    st_r, r_res = _http_json(
        f"{base}/api/lookup/refresh",
        {"artist": "30Y", "title": "Bogozd ki", "fetch_lyrics": True, "fetch_chords": True},
    )
    assert st_r == 200
    assert r_res["ok"] is True
    assert r_res["year"] == 2006
    assert r_res["genre"] == "Alternative"
    assert "Bogozd ki" in r_res["lyrics"]
    assert len(r_res["lyrics_results"]) == 1
    assert r_res["chords"]["status"] == "verified_online"

    st_c, c_res = _http_json(
        f"{base}/api/lookup/chords",
        {"artist": "30Y", "title": "Bogozd ki", "existing_chords": "Am F C G"},
    )
    assert st_c == 200
    assert c_res["ok"] is True
    assert c_res["source"] == "gitartab.hu"

    # 3. Mocked /api/input/import_youtube
    def _fake_download(url, dest_dir, **kw):
        audio_f = Path(dest_dir) / "audio.m4a"
        audio_f.write_bytes(b"FAKE-M4A-DATA")
        return {
            "audio_path": str(audio_f.resolve()),
            "filename": "audio.m4a",
            "artist": "30Y",
            "title": "Bogozd ki",
            "year": 2006,
            "duration_sec": 212.0,
            "youtube_url": url,
            "warnings": [],
        }

    monkeypatch.setattr(gui_server, "download_youtube_audio", _fake_download)
    st_imp, imp_res = _http_json(
        f"{base}/api/input/import_youtube",
        {
            "url": "https://www.youtube.com/watch?v=abc123XYZ90",
            "auto_lyrics": True,
            "auto_chords": True,
            "auto_convert": False,
        },
    )
    assert st_imp == 200
    assert imp_res["ok"] is True
    slug = imp_res["slug"]
    assert (root / "inbox" / slug / "audio.m4a").is_file()
    assert (root / "inbox" / slug / "meta.yaml").is_file()
    assert (root / "inbox" / slug / "lyrics.txt").is_file()
    assert (root / "inbox" / slug / "chords.txt").is_file()
    assert imp_res["song"]["year"] == 2006


def test_waveform_endpoint_and_chart_updated_sync(gui_v2_server) -> None:
    base, root, _ = gui_v2_server
    slug = "waveform_demo"
    _seed_clean_song(root, slug, artist="Cage the Elephant", title="Demo Wave", year=2013)
    sr = 22050
    t = np.arange(int(3.0 * sr), dtype=np.float64) / sr
    # Loud burst in the middle (1.0s..2.0s), quiet elsewhere
    env = np.where((t >= 1.0) & (t <= 2.0), 0.7, 0.02)
    tone = (env * np.sin(2 * np.pi * 330 * t)).astype(np.float32)
    _write_stereo_wav(root / "ready_to_edit" / slug / "stems" / "guitar.wav", tone, sr=sr)

    st_w, w_res = _http_json(f"{base}/api/waveform/{slug}?stem=guitar&hz=50")
    assert st_w == 200
    assert w_res["ok"] is True
    assert w_res["stem"] == "guitar"
    assert w_res["bins"] >= 140
    assert len(w_res["peaks"]) == w_res["bins"]
    assert len(w_res["rms"]) == w_res["bins"]
    # Middle loud section must have much higher peak amplitude than quiet start
    quiet_avg = sum(w_res["peaks"][:30]) / 30.0
    loud_avg = sum(w_res["peaks"][60:90]) / 30.0
    assert loud_avg > quiet_avg * 4.0

    # Invalid stem name -> 400
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(f"{base}/api/waveform/{slug}?stem=../secret", timeout=5)
    assert exc_info.value.code == 400

    # Chart endpoint exposes chart_updated so the Note Editor stays in sync across polls
    st_c, c_res = _http_json(f"{base}/api/chart/{slug}")
    assert st_c == 200
    assert isinstance(c_res.get("chart_updated"), (int, float))


def test_duplicate_song_creates_independent_copy_leaving_original_untouched(gui_v2_server) -> None:
    base, root, _ = gui_v2_server
    slug = "orig_song"
    _seed_clean_song(root, slug, artist="Test Band", title="My Track", year=2020)
    # Seed a stem + a backup dir (which should be skipped on duplicate!)
    sr = 22050
    tone = (0.2 * np.sin(2 * np.pi * 220 * np.arange(sr) / sr)).astype(np.float32)
    _write_stereo_wav(root / "ready_to_edit" / slug / "stems" / "guitar.wav", tone, sr=sr)
    (root / "work" / slug / "notes_mid_backups").mkdir(parents=True, exist_ok=True)
    (root / "work" / slug / "notes_mid_backups" / "old.mid").write_bytes(b"backup")

    orig_mid_bytes = (root / "ready_to_edit" / slug / "notes.mid").read_bytes()

    # 1. Duplicate with default title & auto-generated slug
    st_d, d_res = _http_json(f"{base}/api/songs/{slug}/duplicate", {})
    assert st_d == 200 and d_res["ok"] is True
    dup_slug = d_res["slug"]
    assert dup_slug == "orig_song_copy"
    assert d_res["title"] == "My Track (Copy)"
    assert d_res["song"]["title"] == "My Track (Copy)"
    assert (root / "ready_to_edit" / dup_slug / "stems" / "guitar.wav").is_file()
    assert not (root / "work" / dup_slug / "notes_mid_backups").exists()

    # Blueprint slug & paths rewritten to dup_slug (never pointing back to orig_song!)
    dup_bp = json.loads((root / "work" / dup_slug / "blueprint.json").read_text(encoding="utf-8"))
    assert dup_bp["meta"]["slug"] == dup_slug
    assert dup_bp["meta"]["title"] == "My Track (Copy)"
    assert slug not in dup_bp["meta"]["source_audio"] or dup_slug in dup_bp["meta"]["source_audio"]

    # Editing notes on the duplicate MUST NOT touch the original song's notes.mid!
    st_e, e_res = _http_json(
        f"{base}/api/chart/{dup_slug}/edit",
        {
            "part": "guitar",
            "difficulty": "hard",
            "notes": [{"tick": 480, "end_tick": 960, "lane": 2}],
            "cascade_difficulties": True,
        },
    )
    assert st_e == 200 and e_res["ok"] is True
    assert (root / "ready_to_edit" / slug / "notes.mid").read_bytes() == orig_mid_bytes
    assert (root / "ready_to_edit" / dup_slug / "notes.mid").read_bytes() != orig_mid_bytes

    # 2. Second duplicate auto-increments slug (`orig_song_copy2`) & accepts custom title
    st_d2, d2_res = _http_json(f"{base}/api/songs/{slug}/duplicate", {"title": "My Track (Acoustic)"})
    assert st_d2 == 200 and d2_res["slug"] == "orig_song_copy2" and d2_res["title"] == "My Track (Acoustic)"

    # 3. Duplicate with explicit colliding slug -> 409; missing source -> 404
    with pytest.raises(urllib.error.HTTPError) as exc_dup:
        _http_json(f"{base}/api/songs/{slug}/duplicate", {"slug": dup_slug})
    assert exc_dup.value.code == 409

    with pytest.raises(urllib.error.HTTPError) as exc_404:
        _http_json(f"{base}/api/songs/no_such_song/duplicate", {})
    assert exc_404.value.code == 404

