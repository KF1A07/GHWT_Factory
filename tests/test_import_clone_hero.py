"""Tests for Clone Hero .zip import (.chart & .mid, single-track & multi-stem, editor + GHWT:DE prep & GUI API)."""

from __future__ import annotations

import importlib
import io
import json
import threading
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import mido
import numpy as np
import soundfile as sf
import yaml

from gui_server import create_server
from scripts.import_clone_hero import import_clone_hero_zip, parse_clone_hero_song_ini
from scripts.midi_editor import apply_track_note_edits
from scripts.validate_midi import extract_chart_for_preview, validate_midi_file

ghwt_mod = importlib.import_module("scripts.06_compile_ghwt")
reaper_mod = importlib.import_module("scripts.05_build_reaper")


def _wav_bytes(freq: float = 220.0, dur_sec: float = 4.0, sr: int = 22050, amp: float = 0.25) -> bytes:
    t = np.arange(int(dur_sec * sr), dtype=np.float64) / sr
    mono = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    stereo = np.stack([mono, mono], axis=1)
    buf = io.BytesIO()
    sf.write(buf, stereo, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _make_cfg(root: Path) -> Path:
    cfg_path = root / "config.yaml"
    cfg_data = {
        "paths": {
            "inbox": str(root / "inbox"),
            "work": str(root / "work"),
            "ready_to_edit": str(root / "ready_to_edit"),
            "exports": str(root / "exports"),
            "cache_dir": str(root / ".cache"),
        },
        "instruments": {"ticks_per_beat": 480, "generate_star_power": True},
        "vocals": {"sanitize_hungarian_fonts": True, "ghwt_accent_mode": "creative"},
        "validation": {
            "ticks_per_beat": 480,
            "required_tracks": ["EVENTS", "PART GUITAR", "PART BASS", "PART DRUMS", "PART VOCALS"],
        },
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")
    return cfg_path


def _build_chart_clone_hero_zip(zip_path: Path) -> Path:
    """Create a realistic nested Clone Hero .zip with `notes.chart` (192 res, Expert-only), `song.ini`, and `song.wav`."""
    song_ini = """[song]
name = <color=#ffcc00>Neon Highway</color>
artist = The Synth Runners
album = Night Drive
genre = Synth Rock
year = 2024
delay = 500
charter = CommunityCharter
"""
    notes_chart = """[Song]
{
  Name = "Neon Highway"
  Artist = "The Synth Runners"
  Resolution = 192
  Offset = 0
}
[SyncTrack]
{
  0 = TS 4
  0 = B 120000
  1536 = B 130000
}
[Events]
{
  0 = E "section intro"
  768 = E "section chorus_1"
  192 = E "lyric neon"
  384 = E "lyric lights"
}
[ExpertSingle]
{
  0 = N 0 0
  0 = N 2 0
  192 = N 1 0
  288 = N 2 0
  288 = N 5 0
  384 = N 3 384
  768 = S 2 768
  768 = N 4 0
  960 = N 7 0
  1152 = N 0 192
  1536 = N 2 0
}
[ExpertDoubleBass]
{
  0 = N 0 192
  384 = N 1 0
  768 = N 2 192
  1152 = N 0 0
}
[ExpertDrums]
{
  0 = N 0 0
  0 = N 2 0
  192 = N 1 0
  384 = N 0 0
  576 = N 1 0
  768 = N 4 0
}
"""
    with zipfile.ZipFile(str(zip_path), "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("__MACOSX/._junk", b"ignore")
        zf.writestr("The Synth Runners - Neon Highway/song.ini", song_ini)
        zf.writestr("The Synth Runners - Neon Highway/notes.chart", notes_chart)
        zf.writestr("The Synth Runners - Neon Highway/song.wav", _wav_bytes(220.0, 5.0))
    return zip_path


def _build_multistem_mid_zip(zip_path: Path) -> Path:
    """Create a multi-stem 960 TPB `notes.mid` Clone Hero .zip with accented metadata."""
    song_ini = """[song]
name = Őszi Menetszél
artist = Kispál Teszt
genre = Alternative Rock
year = 1999
"""
    mid = mido.MidiFile(type=1, ticks_per_beat=960, charset="utf-8")
    t0 = mido.MidiTrack([
        mido.MetaMessage("track_name", name="TEMPO", time=0),
        mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0),
        mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120), time=0),
        mido.MetaMessage("end_of_track", time=0),
    ])
    gtr = mido.MidiTrack([
        mido.MetaMessage("track_name", name="PART GUITAR", time=0),
        mido.Message("note_on", note=96, velocity=100, time=960),
        mido.Message("note_off", note=96, velocity=0, time=480),
        mido.Message("note_on", note=98, velocity=100, time=480),
        mido.Message("note_off", note=98, velocity=0, time=960),
        mido.Message("note_on", note=100, velocity=100, time=960),
        mido.Message("note_off", note=100, velocity=0, time=480),
        mido.MetaMessage("end_of_track", time=0),
    ])
    bas = mido.MidiTrack([
        mido.MetaMessage("track_name", name="PART BASS", time=0),
        mido.Message("note_on", note=96, velocity=100, time=960),
        mido.Message("note_off", note=96, velocity=0, time=960),
        mido.MetaMessage("end_of_track", time=0),
    ])
    drm = mido.MidiTrack([
        mido.MetaMessage("track_name", name="PART DRUMS", time=0),
        mido.Message("note_on", note=96, velocity=100, time=960),
        mido.Message("note_off", note=96, velocity=0, time=240),
        mido.MetaMessage("end_of_track", time=0),
    ])
    voc = mido.MidiTrack([
        mido.MetaMessage("track_name", name="PART VOCALS", time=0),
        mido.MetaMessage("lyrics", text="Őszi", time=960),
        mido.Message("note_on", note=64, velocity=100, time=0),
        mido.Message("note_off", note=64, velocity=0, time=480),
        mido.MetaMessage("end_of_track", time=0),
    ])
    mid.tracks = [t0, gtr, bas, drm, voc]
    mbuf = io.BytesIO()
    mid.save(file=mbuf)

    with zipfile.ZipFile(str(zip_path), "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("song.ini", song_ini.encode("utf-8"))
        zf.writestr("notes.mid", mbuf.getvalue())
        zf.writestr("guitar.wav", _wav_bytes(330.0, 4.0))
        zf.writestr("bass.wav", _wav_bytes(82.4, 4.0))
        zf.writestr("drums_1.wav", _wav_bytes(60.0, 4.0))
        zf.writestr("drums_2.wav", _wav_bytes(180.0, 4.0))
        zf.writestr("vocals.wav", _wav_bytes(440.0, 4.0))
        zf.writestr("song.wav", _wav_bytes(150.0, 4.0))
    return zip_path


def test_import_clone_hero_chart_zip_autofills_difficulties_and_ghwt_ready(tmp_path: Path) -> None:
    cfg_path = _make_cfg(tmp_path)
    zip_path = _build_chart_clone_hero_zip(tmp_path / "neon_highway.zip")

    res = import_clone_hero_zip(zip_path, config_path=cfg_path)
    assert res["ok"] is True
    assert res["artist"] == "The Synth Runners"
    assert res["title"] == "Neon Highway"
    assert res["year"] == 2024
    assert res["chart_format"] == "chart"
    assert res["delay_ms"] == 500.0
    assert res["qa"]["valid"] is True and res["qa"]["error_count"] == 0

    slug = res["slug"]
    notes_mid = tmp_path / "ready_to_edit" / slug / "notes.mid"
    assert notes_mid.is_file()
    assert (tmp_path / "ready_to_edit" / slug / "stems" / "song.wav").is_file()
    assert (tmp_path / "ready_to_edit" / slug / "stems" / "other.wav").is_file()
    assert reaper_mod.validate_rpp_project(Path(res["reaper_rpp"]))["valid"] is True

    # Verify delay=500ms at 120 BPM shifted first note from tick 0 -> tick 480,
    # and Hard / Medium / Easy were automatically populated from Expert-only .chart!
    prev = extract_chart_for_preview(notes_mid)
    gtr = prev["guitar"]["difficulties"]
    assert gtr["expert"][0]["tick"] == 480
    assert len(gtr["hard"]) > 0
    assert len(gtr["medium"]) > 0
    assert len(gtr["easy"]) > 0
    assert len(prev["guitar"]["star_power"]) == 1
    assert len(prev["bass"]["difficulties"]["hard"]) > 0
    assert len(prev["drums"]["difficulties"]["hard"]) > 0

    # Verify GHWT:DE MIDI prep & pure-ASCII song.ini generation succeed cleanly
    staged_mid = tmp_path / "ghwt_staged.mid"
    pad_ticks, _, _ = ghwt_mod.compute_lead_in_padding(notes_mid)
    ghwt_mod.prepare_ghwt_midi(notes_mid, staged_mid, pad_ticks=pad_ticks, strip_accents=True)
    assert mido.MidiFile(str(staged_mid)).ticks_per_beat == 480


def test_import_multistem_mid_zip_edit_hard_cascade_and_ghwt_ascii(tmp_path: Path) -> None:
    cfg_path = _make_cfg(tmp_path)
    zip_path = _build_multistem_mid_zip(tmp_path / "kispal_ch.zip")

    res = import_clone_hero_zip(zip_path, config_path=cfg_path)
    assert res["ok"] is True
    assert res["chart_format"] == "mid"
    assert res["has_separated_stems"] is True
    assert set(res["stems"]) == {"guitar.wav", "bass.wav", "drums.wav", "vocals.wav", "other.wav", "song.wav"}
    assert res["qa"]["valid"] is True and res["qa"]["error_count"] == 0

    slug = res["slug"]
    notes_mid = tmp_path / "ready_to_edit" / slug / "notes.mid"
    # Rescaled 960 TPB -> 480 TPB (tick 960 -> tick 480)
    prev = extract_chart_for_preview(notes_mid)
    assert prev["guitar"]["difficulties"]["expert"][0]["tick"] == 480
    orig_expert = [(n["tick"], n["end_tick"], n["lane"]) for n in prev["guitar"]["difficulties"]["expert"]]

    # Edit Hard directly and cascade to Medium & Easy (leaving Expert untouched!)
    edit_res = apply_track_note_edits(
        slug=slug,
        part="guitar",
        difficulty="hard",
        notes=[
            {"tick": 480, "end_tick": 960, "lane": 0},
            {"tick": 1440, "end_tick": 1920, "lane": 2},
            {"tick": 2400, "end_tick": 2880, "lane": 4},
        ],
        cascade_difficulties=True,
        config_path=cfg_path,
    )
    assert edit_res["ok"] is True and edit_res["qa"]["valid"] is True and edit_res["qa"]["error_count"] == 0
    assert [(n["tick"], n["end_tick"], n["lane"]) for n in edit_res["chart"]["guitar"]["difficulties"]["expert"]] == orig_expert
    assert [n["tick"] for n in edit_res["chart"]["guitar"]["difficulties"]["easy"]] == [480, 1440, 2400]


def test_gui_server_import_clone_hero_zip_endpoint_and_security(tmp_path: Path) -> None:
    cfg_path = _make_cfg(tmp_path)
    httpd, app = create_server(host="127.0.0.1", port=0, root=tmp_path, config_path=cfg_path)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"

    try:
        zip_path = _build_chart_clone_hero_zip(tmp_path / "upload_test.zip")
        req = urllib.request.Request(
            f"{base}/api/input/import_clone_hero_zip?filename=upload_test.zip",
            data=zip_path.read_bytes(),
            headers={"Content-Type": "application/zip"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
        assert data["ok"] is True
        assert data["artist"] == "The Synth Runners"
        assert data["song"]["done_count"] == 6
        assert data["song"]["has_notes_mid"] is True
        assert data["song"]["qa_valid"] is True

        # Zip Slip archive must be rejected cleanly with HTTP 400
        evil_buf = io.BytesIO()
        with zipfile.ZipFile(evil_buf, "w") as zf:
            zf.writestr("../escape.txt", b"bad")
        bad_req = urllib.request.Request(
            f"{base}/api/input/import_clone_hero_zip?filename=evil.zip",
            data=evil_buf.getvalue(),
            headers={"Content-Type": "application/zip"},
            method="POST",
        )
        try:
            urllib.request.urlopen(bad_req, timeout=10)
            assert False, "Expected HTTP 400 for Zip Slip archive"
        except urllib.error.HTTPError as err:
            assert err.code == 400
    finally:
        httpd.shutdown()
        httpd.server_close()
