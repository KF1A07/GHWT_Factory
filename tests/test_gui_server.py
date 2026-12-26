"""Integration tests for the GHWT_Factory skeuomorphic GUI HTTP server & APIs."""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path
from typing import Tuple

import pytest
import yaml

from gui_server import create_server


@pytest.fixture()
def gui_test_server(tmp_path: Path):
    """Spin up gui_server on an ephemeral localhost port backed by an isolated temp workspace."""
    cfg_path = tmp_path / "config.yaml"
    cfg_data = {
        "paths": {
            "inbox": str(tmp_path / "inbox"),
            "work": str(tmp_path / "work"),
            "ready_to_edit": str(tmp_path / "ready_to_edit"),
            "cache_dir": str(tmp_path / ".cache"),
        },
        "audio": {"target_sample_rate": 44100, "peak_normalize_db": -1.0},
        "stems": {"demucs_model": "htdemucs_6s", "demucs_segment": 7},
        "instruments": {"generate_star_power": True},
        "vocals": {
            "language": "hu",
            "whisperx_model": "medium",
            "compute_type": "int8",
            "phrase_gap_seconds": 1.5,
            "sanitize_hungarian_fonts": True,
        },
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")

    httpd, _ = create_server(host="127.0.0.1", port=0, root=tmp_path, config_path=cfg_path)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", tmp_path
    finally:
        httpd.shutdown()
        httpd.server_close()


def _http_json(url: str, payload: object | None = None) -> Tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=5) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def test_gui_serves_static_html_css_js(gui_test_server) -> None:
    base_url, _ = gui_test_server
    for path, needle in [
        ("/", "GHWT_FACTORY"),
        ("/styles.css", "data-theme=\"obsidian\""),
        ("/app.js", "STAGE_ORDER"),
    ]:
        with urllib.request.urlopen(f"{base_url}{path}", timeout=5) as resp:
            assert resp.status == 200
            body = resp.read().decode("utf-8")
            assert needle in body


def test_gui_status_and_live_hungarian_syllabifier(gui_test_server) -> None:
    base_url, _ = gui_test_server
    st, data = _http_json(f"{base_url}/api/status")
    assert st == 200
    assert "cuda" in data and "config" in data

    st2, syl = _http_json(
        f"{base_url}/api/syllabify",
        {"text": "Őszi világvége\n# Ne állj", "sanitize": True},
    )
    assert st2 == 200
    assert len(syl["lines"]) == 2
    assert syl["lines"][0]["syllables"] == ["Ö-", "szi", "vi-", "lág-", "vé-", "ge"]
    assert syl["lines"][1]["is_talkie"] is True
    assert syl["lines"][1]["syllables"] == ["Ne#", "állj#"]


def test_gui_inbox_create_upload_and_stem_range_stream(gui_test_server) -> None:
    base_url, root = gui_test_server

    # 1. Create song metadata + lyrics + chords
    st, res = _http_json(
        f"{base_url}/api/inbox/create",
        {
            "slug": "Kispál Teszt",
            "artist": "Kispál",
            "title": "Teszt Dal",
            "lyrics": "Világvége",
            "chords": "[Verse 1] Am F C G",
        },
    )
    assert st == 200
    slug = res["slug"]
    assert slug == "kispal_teszt"
    assert (root / "inbox" / slug / "lyrics.txt").exists()
    assert (root / "inbox" / slug / "chords.txt").exists()

    # 2. Upload binary audio payload
    fake_wav = b"RIFF" + b"\x00" * 100
    req = urllib.request.Request(
        f"{base_url}/api/inbox/{slug}/upload?filename=demo.wav",
        data=fake_wav,
        headers={"Content-Type": "application/octet-stream"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        assert resp.status == 200
        up_data = json.loads(resp.read().decode("utf-8"))
        assert up_data["saved_as"] == "audio.wav"
    assert (root / "inbox" / slug / "audio.wav").read_bytes() == fake_wav

    # 3. Verify byte-range stem streaming
    stem_dir = root / "ready_to_edit" / slug / "stems"
    stem_dir.mkdir(parents=True, exist_ok=True)
    (stem_dir / "vocals.wav").write_bytes(b"0123456789ABCDEF")
    range_req = urllib.request.Request(
        f"{base_url}/api/stems/{slug}/vocals.wav",
        headers={"Range": "bytes=4-9"},
    )
    with urllib.request.urlopen(range_req, timeout=5) as resp:
        assert resp.status == 206
        assert resp.read() == b"456789"


def test_gui_config_update_guards_pascal_compute_type(gui_test_server) -> None:
    base_url, _ = gui_test_server
    st, res = _http_json(
        f"{base_url}/api/config",
        {
            "demucs_segment": 5,
            "sanitize_hungarian_fonts": False,
            "compute_type": "float16",  # Must be ignored on Pascal!
        },
    )
    assert st == 200
    cfg = res["config"]
    assert cfg["stems"]["demucs_segment"] == 5
    assert cfg["vocals"]["sanitize_hungarian_fonts"] is False
    assert cfg["vocals"]["compute_type"] == "int8"


def test_gui_handles_options_head_and_rapid_posts_without_501(gui_test_server) -> None:
    base_url, _ = gui_test_server
    opt_req = urllib.request.Request(f"{base_url}/api/open/_smoke_test", method="OPTIONS")
    with urllib.request.urlopen(opt_req, timeout=5) as resp:
        assert resp.status == 204

    head_req = urllib.request.Request(f"{base_url}/api/status", method="HEAD")
    with urllib.request.urlopen(head_req, timeout=5) as resp:
        assert resp.status == 200

    # Rapid sequential POST calls must never desync keep-alive into HTTP 501
    for _ in range(5):
        st, syl = _http_json(f"{base_url}/api/syllabify", {"text": "világvége", "sanitize": True})
        assert st == 200
        assert syl["lines"][0]["syllables"] == ["vi-", "lág-", "vé-", "ge"]


def test_gui_output_files_listing_and_download(gui_test_server) -> None:
    base_url, root = gui_test_server
    rd = root / "ready_to_edit" / "demo_song"
    (rd / "stems").mkdir(parents=True, exist_ok=True)
    (rd / "notes.mid").write_bytes(b"MThd-demo")
    (rd / "stems" / "vocals.wav").write_bytes(b"RIFF-vox")

    st, data = _http_json(f"{base_url}/api/files/demo_song")
    assert st == 200
    names = {f["name"] for f in data["files"]}
    assert "notes.mid" in names
    assert "stems/vocals.wav" in names

    with urllib.request.urlopen(f"{base_url}/api/download/demo_song/notes.mid", timeout=5) as resp:
        assert resp.status == 200
        assert resp.read() == b"MThd-demo"


def test_gui_edit_existing_lyrics_keeps_stems_and_delete_song(gui_test_server) -> None:
    base_url, root = gui_test_server
    slug = "edit_del_demo"

    # Seed inbox, work manifest (with stage 01 done + stage 03 done), and ready_to_edit
    (root / "inbox" / slug).mkdir(parents=True, exist_ok=True)
    (root / "ready_to_edit" / slug).mkdir(parents=True, exist_ok=True)
    (root / "ready_to_edit" / slug / "notes.mid").write_bytes(b"MThd")

    from scripts.common import load_manifest, mark_stage_done

    mf = load_manifest(root / "work", slug)
    mark_stage_done(root / "work", mf, "01_stems_and_tempo", artifacts={})
    mark_stage_done(root / "work", mf, "03_chart_vocals", artifacts={})

    # Edit lyrics -> must preserve 01_stems_and_tempo == done and reset 03_chart_vocals == pending
    st, res = _http_json(
        f"{base_url}/api/inbox/{slug}/texts",
        {"artist": "Kiscsillag", "title": "Menetszél", "lyrics": "Fúj a menetszél"},
    )
    assert st == 200
    assert res["ok"] is True
    assert (root / "inbox" / slug / "lyrics.txt").read_text(encoding="utf-8") == "Fúj a menetszél"

    st_g, texts = _http_json(f"{base_url}/api/inbox/{slug}/texts")
    assert st_g == 200
    assert texts["artist"] == "Kiscsillag"
    assert texts["lyrics"] == "Fúj a menetszél"

    reloaded = load_manifest(root / "work", slug)
    assert reloaded.stages["01_stems_and_tempo"].status == "done"
    assert reloaded.stages["03_chart_vocals"].status == "pending"

    # Delete song -> removes inbox, work, and ready_to_edit folders cleanly
    st_d, del_res = _http_json(f"{base_url}/api/songs/{slug}/delete", {})
    assert st_d == 200
    assert del_res["ok"] is True
    assert not (root / "inbox" / slug).exists()
    assert not (root / "work" / slug).exists()
    assert not (root / "ready_to_edit" / slug).exists()


def test_gui_chart_preview_endpoint_returns_lanes_and_vocals(gui_test_server) -> None:
    base_url, root = gui_test_server
    from tests.test_midi_and_reaper import _make_minimal_valid_midi

    slug = "chart_prev_song"
    rd = root / "ready_to_edit" / slug
    rd.mkdir(parents=True, exist_ok=True)
    _make_minimal_valid_midi(rd / "notes.mid", tpb=480)

    st, data = _http_json(f"{base_url}/api/chart/{slug}")
    assert st == 200
    assert data["ok"] is True
    assert data["ticks_per_beat"] == 480
    assert len(data["guitar"]["difficulties"]["expert"]) == 1
    assert data["guitar"]["difficulties"]["expert"][0]["lane"] == 0
    assert len(data["vocals"]["notes"]) == 2
    assert data["vocals"]["notes"][0]["lyric"] == "vi-"
    assert len(data["vocals"]["phrases"]) == 1
    assert data["sections"][0]["name"] == "verse_1"


def test_gui_metadata_only_update_preserves_all_stages(gui_test_server) -> None:
    base_url, root = gui_test_server
    slug = "hiper_demo"
    (root / "inbox" / slug).mkdir(parents=True, exist_ok=True)
    (root / "inbox" / slug / "audio.wav").write_bytes(b"RIFF" + b"\x00" * 64)

    from scripts.common import load_manifest, mark_stage_done

    mf = load_manifest(root / "work", slug)
    mark_stage_done(root / "work", mf, "01_stems_and_tempo", artifacts={})
    mark_stage_done(root / "work", mf, "03_chart_vocals", artifacts={})

    st, res = _http_json(
        f"{base_url}/api/inbox/{slug}/texts",
        {"artist": "Hiperkarma", "title": "Lidocain", "year": 2000, "metadata_only": True},
    )
    assert st == 200
    assert res["ok"] is True
    assert res["song"]["artist"] == "Hiperkarma"
    assert res["song"]["title"] == "Lidocain"

    reloaded = load_manifest(root / "work", slug)
    # Neither Demucs stems nor synced vocals should be reset when saving metadata only!
    assert reloaded.stages["01_stems_and_tempo"].status == "done"
    assert reloaded.stages["03_chart_vocals"].status == "done"


def test_gui_config_persists_gameplay_controls_and_rechart_404(gui_test_server) -> None:
    import urllib.error

    base_url, _ = gui_test_server
    st, res = _http_json(
        f"{base_url}/api/config",
        {
            "chords_style": "high",
            "hopo_style": "hopos",
            "note_density": 1.3,
            "pattern_consistency": True,
            "mark_solos": False,
        },
    )
    assert st == 200
    inst = res["config"]["instruments"]
    assert inst["chords_style"] == "high"
    assert inst["hopo_style"] == "hopos"
    assert inst["note_density"] == 1.3
    assert inst["pattern_consistency"] is True
    assert inst["mark_solos"] is False

    # Re-charting a song without a manifest must cleanly return 404
    req = urllib.request.Request(
        f"{base_url}/api/pipeline/rechart/missing_song",
        data=b"{}",
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(req, timeout=5)
    assert exc_info.value.code == 404






