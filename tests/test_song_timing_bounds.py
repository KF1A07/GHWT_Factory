"""Tests for per-song before/after timing bounds in Note Editor, GHWT:DE compiler, Clone Hero exporter, and GUI API."""

from __future__ import annotations

import importlib
import json
import subprocess
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Tuple
from unittest.mock import patch

import mido
import numpy as np
import pytest
import soundfile as sf
import yaml

import gui_server
from scripts.common import SongBlueprint, SongMeta
from scripts.midi_editor import (
    DEFAULT_MIN_LEAD_IN_SECONDS,
    compute_song_timing_plan,
    get_song_timing,
    update_song_timing,
)
from scripts.validate_midi import _build_tick_to_sec_converter, validate_midi_file

ghwt_mod = importlib.import_module("scripts.06_compile_ghwt")
ch_mod = importlib.import_module("scripts.07_export_clone_hero")


def _make_timed_song_fixture(
    root: Path,
    slug: str = "tail_glitch_demo",
    *,
    audio_dur_sec: float = 24.0,
    bpm: float = 120.0,
    first_note_beat: float = 0.5,
    last_note_end_beat: float = 16.0,
    sr: int = 22050,
) -> Tuple[Path, Path, Path]:
    """Create a complete synthetic song with configurable audio length vs note span (e.g. a long glitch tail)."""
    work_slug = root / "work" / slug
    ready_slug = root / "ready_to_edit" / slug
    inbox_slug = root / "inbox" / slug
    stems_dir = ready_slug / "stems"
    work_slug.mkdir(parents=True, exist_ok=True)
    stems_dir.mkdir(parents=True, exist_ok=True)
    inbox_slug.mkdir(parents=True, exist_ok=True)

    cfg_path = root / "config.yaml"
    cfg_data = {
        "paths": {
            "inbox": str(root / "inbox"),
            "work": str(root / "work"),
            "ready_to_edit": str(root / "ready_to_edit"),
            "exports": str(root / "exports"),
            "cache_dir": str(root / ".cache"),
        },
        "instruments": {"guitar_source": "guitar"},
        "vocals": {"sanitize_hungarian_fonts": True, "ghwt_accent_mode": "creative"},
        "validation": {
            "ticks_per_beat": 480,
            "required_tracks": ["EVENTS", "PART GUITAR", "PART BASS", "PART DRUMS", "PART VOCALS"],
        },
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")

    # Stereo WAV stems of length `audio_dur_sec` (e.g., 24s audio while last note ends at 8s -> +16s tail!)
    t = np.arange(int(round(audio_dur_sec * sr)), dtype=np.float64) / float(sr)
    for sname, freq in (
        ("guitar", 220.0),
        ("bass", 110.0),
        ("drums", 90.0),
        ("vocals", 330.0),
        ("other", 440.0),
        ("song", 261.6),
    ):
        sig = (0.25 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
        sf.write(str(stems_dir / f"{sname}.wav"), np.stack([sig, sig], axis=1), sr, subtype="PCM_16")

    tpb = 480
    mid = mido.MidiFile(type=1, ticks_per_beat=tpb, charset="utf-8")
    t0 = mido.MidiTrack(
        [
            mido.MetaMessage("track_name", name="TEMPO", time=0),
            mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0),
            mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0),
            mido.MetaMessage("end_of_track", time=0),
        ]
    )
    mid.tracks.append(t0)

    end_tick = int(round(audio_dur_sec * (bpm / 60.0) * tpb))
    ev = mido.MidiTrack(
        [
            mido.MetaMessage("track_name", name="EVENTS", time=0),
            mido.MetaMessage("text", text="[music_start]", time=0),
            mido.MetaMessage("text", text="[section verse_1]", time=0),
            mido.MetaMessage("text", text="[music_end]", time=max(tpb, end_tick - tpb)),
            mido.MetaMessage("text", text="[end]", time=tpb),
            mido.MetaMessage("end_of_track", time=0),
        ]
    )
    mid.tracks.append(ev)

    first_tk = int(round(first_note_beat * tpb))
    last_end_tk = int(round(last_note_end_beat * tpb))
    last_start_tk = max(first_tk + tpb, last_end_tk - 240)

    for name in ("PART GUITAR", "PART BASS", "PART DRUMS"):
        tr = mido.MidiTrack()
        tr.append(mido.MetaMessage("track_name", name=name, time=0))
        tr.append(mido.Message("note_on", note=96, velocity=100, time=first_tk))
        tr.append(mido.Message("note_off", note=96, velocity=0, time=240))
        mid_tk = (first_tk + last_start_tk) // 2
        tr.append(mido.Message("note_on", note=97, velocity=100, time=max(60, mid_tk - (first_tk + 240))))
        tr.append(mido.Message("note_off", note=97, velocity=0, time=240))
        cur_t = max(first_tk + 240 + 60, mid_tk) + 240
        tr.append(mido.Message("note_on", note=98, velocity=100, time=max(60, last_start_tk - cur_t)))
        tr.append(mido.Message("note_off", note=98, velocity=0, time=max(60, last_end_tk - max(last_start_tk, cur_t + 60))))
        tr.append(mido.MetaMessage("end_of_track", time=0))
        mid.tracks.append(tr)

    voc = mido.MidiTrack(
        [
            mido.MetaMessage("track_name", name="PART VOCALS", time=0),
            mido.Message("note_on", note=105, velocity=100, time=first_tk + 480),
            mido.MetaMessage("lyrics", text="hel-", time=0),
            mido.Message("note_on", note=64, velocity=100, time=0),
            mido.Message("note_off", note=64, velocity=0, time=240),
            mido.MetaMessage("lyrics", text="lo", time=20),
            mido.Message("note_on", note=67, velocity=100, time=0),
            mido.Message("note_off", note=67, velocity=0, time=240),
            mido.Message("note_off", note=105, velocity=0, time=20),
            mido.MetaMessage("end_of_track", time=0),
        ]
    )
    mid.tracks.append(voc)

    notes_mid = ready_slug / "notes.mid"
    mid.save(str(notes_mid))

    tempo_meta = {
        "global_bpm": bpm,
        "duration_sec": audio_dur_sec,
        "beat_times": [i * (60.0 / bpm) for i in range(int(audio_dur_sec * bpm / 60.0) + 1)],
        "tempo_changes": [{"tick": 0, "time_sec": 0.0, "bpm": bpm}],
    }
    (work_slug / "tempo_meta.json").write_text(json.dumps(tempo_meta), encoding="utf-8")

    bp = SongBlueprint(
        meta=SongMeta(
            slug=slug,
            artist="Test Artist",
            title="Tail Glitch Song",
            year=2026,
            genre="Rock",
            guitar_source="guitar",
            source_audio=str(stems_dir / "song.wav"),
        )
    )
    (work_slug / "blueprint.json").write_text(bp.model_dump_json(indent=2), encoding="utf-8")
    (inbox_slug / "meta.yaml").write_text(
        yaml.safe_dump({"artist": "Test Artist", "title": "Tail Glitch Song", "year": 2026}),
        encoding="utf-8",
    )

    return cfg_path, notes_mid, work_slug


def test_default_timing_preserves_2_5s_bar_aligned_lead_in_and_flags_long_tail(tmp_path: Path) -> None:
    cfg_path, notes_mid, _ = _make_timed_song_fixture(
        tmp_path, audio_dur_sec=24.0, bpm=120.0, first_note_beat=0.5, last_note_end_beat=16.0
    )

    plan = get_song_timing("tail_glitch_demo", config_path=cfg_path)
    # 120 BPM -> 1 bar = 2.0s; first note at 0.25s; default rule >= 2.5s -> needs 2.25s -> 2 bars = 4.0s
    assert plan["lead_in_is_auto"] is True
    assert plan["default_min_lead_in_sec"] == DEFAULT_MIN_LEAD_IN_SECONDS
    assert plan["pad_bars"] == 2
    assert plan["pad_sec"] == pytest.approx(4.0, abs=0.01)
    assert plan["exported_first_note_sec"] == pytest.approx(4.25, abs=0.01)

    # Last note at 8.0s, audio is 24.0s -> +16.0s tail triggers warning!
    assert plan["last_note_sec"] == pytest.approx(8.0, abs=0.02)
    assert plan["raw_tail_sec"] == pytest.approx(16.0, abs=0.02)
    assert plan["tail_glitch_warning"] is True
    assert plan["end_mode"] == "auto"
    assert plan["target_audio_end_sec"] is None


def test_update_song_timing_overrides_lead_in_and_trims_glitch_tail_in_exports(tmp_path: Path) -> None:
    cfg_path, notes_mid, work_slug = _make_timed_song_fixture(
        tmp_path, audio_dur_sec=24.0, bpm=120.0, first_note_beat=0.5, last_note_end_beat=16.0
    )

    # 1. Override lead_in to 0.0s (overrides 2.5s rule!) and trim glitch tail to 3.0s after last note (8s + 3s = 11s)
    res = update_song_timing(
        "tail_glitch_demo",
        lead_in_sec=0.0,
        start_trim_sec=0.0,
        outro_sec=3.0,
        song_end_sec=None,
        config_path=cfg_path,
    )
    assert res["ok"] is True
    assert res["qa"]["valid"] is True
    tm = res["timing"]
    assert tm["lead_in_is_auto"] is False
    assert tm["pad_bars"] == 0
    assert tm["pad_sec"] == 0.0
    assert tm["exported_first_note_sec"] == pytest.approx(0.25, abs=0.02)
    assert tm["end_mode"] == "outro"
    assert tm["effective_end_sec"] == pytest.approx(11.0, abs=0.02)
    assert tm["tail_trimmed_sec"] == pytest.approx(13.0, abs=0.05)
    assert tm["tail_glitch_warning"] is False

    # Verify blueprint.json & inbox/meta.yaml persisted the timing cleanly
    bp = SongBlueprint.model_validate_json((work_slug / "blueprint.json").read_text(encoding="utf-8"))
    assert bp.meta.lead_in_sec == 0.0
    assert bp.meta.outro_sec == 3.0
    meta_yaml = yaml.safe_load((tmp_path / "inbox" / "tail_glitch_demo" / "meta.yaml").read_text(encoding="utf-8"))
    assert meta_yaml["lead_in_sec"] == 0.0
    assert meta_yaml["outro_sec"] == 3.0

    # Verify notes.mid EVENTS [end] was updated to ~11.0s (not stuck at 24.0s!)
    mid = mido.MidiFile(str(notes_mid))
    t2s = _build_tick_to_sec_converter(mid)
    ev_end_sec = None
    for tr in mid.tracks:
        abs_t = 0
        for m in tr:
            abs_t += m.time
            if m.is_meta and m.type == "text" and m.text.strip() == "[end]":
                ev_end_sec = t2s(abs_t)
    assert ev_end_sec == pytest.approx(11.0, abs=0.05)

    # 2. Clone Hero export (WAV for exact frame inspection) applies both lead_in=0s AND 11.0s end trim!
    ch_res = ch_mod.export_clone_hero_song("tail_glitch_demo", config_path=cfg_path, audio_format="wav")
    assert ch_res["valid"] is True
    assert ch_res["lead_in_added_sec"] == 0.0
    assert ch_res["exported_duration_sec"] == pytest.approx(11.0, abs=0.05)

    ch_dir = Path(str(ch_res["export_dir"]))
    gtr_info = sf.info(str(ch_dir / "guitar.wav"))
    assert (gtr_info.frames / gtr_info.samplerate) == pytest.approx(11.0, abs=0.05)
    # Check smooth fade-out at the very end of the trimmed WAV
    gtr_data, _ = sf.read(str(ch_dir / "guitar.wav"), dtype="float32")
    assert float(np.max(np.abs(gtr_data[-10:]))) < 0.01

    ch_ini = (ch_dir / "song.ini").read_text(encoding="utf-8")
    assert "song_length = 11000" in ch_ini
    ch_qa = validate_midi_file(ch_dir / "notes.mid", sanitize_hungarian_fonts=False)
    assert ch_qa.valid is True and ch_qa.error_count == 0

    # 3. GHWT:DE compile (mocked Honeycomb) stages 11.0s WAVs and valid MIDI!
    fake_hc = tmp_path / ".cache" / "tools" / "honeycomb-cli" / "Honeycomb.exe"
    fake_hc.parent.mkdir(parents=True, exist_ok=True)
    fake_hc.write_bytes(b"MZ")
    checksum = ghwt_mod.make_ghwt_checksum(bp.meta.artist, bp.meta.title, fallback=bp.meta.slug)
    staged_durations: Dict[str, float] = {}

    def _fake_run(cmd, **kwargs):
        stage_dir = Path(cmd[2])
        for w in stage_dir.glob("*.wav"):
            inf = sf.info(str(w))
            staged_durations[w.name] = inf.frames / inf.samplerate
        qa_staged = validate_midi_file(stage_dir / "notes.mid", sanitize_hungarian_fonts=False)
        assert qa_staged.valid is True and qa_staged.error_count == 0
        (stage_dir / f"{checksum}_song.pak.xen").write_bytes(b"PAK!" + b"\x00" * 2048)
        for suf in ("_1.fsb", "_2.fsb", "_3.fsb", "_preview.fsb"):
            (stage_dir / f"{checksum}{suf}").write_bytes(b"FSB4" + b"\x00" * 256)
        return subprocess.CompletedProcess(cmd, 0, stdout="OK", stderr="")

    with patch.object(ghwt_mod.subprocess, "run", side_effect=_fake_run), patch.object(
        ghwt_mod.shutil, "which", return_value="ffmpeg"
    ):
        ghwt_res = ghwt_mod.compile_ghwt_mod("tail_glitch_demo", config_path=cfg_path, allow_download=False)

    assert ghwt_res["valid"] is True
    assert ghwt_res["exported_duration_sec"] == pytest.approx(11.0, abs=0.05)
    assert staged_durations["guitar.wav"] == pytest.approx(11.0, abs=0.05)
    assert staged_durations["drums_4.wav"] == pytest.approx(11.0, abs=0.05)


def test_start_trim_plus_lead_in_and_outro_silence_extension(tmp_path: Path) -> None:
    # Song with a long 6s intro (first note at beat 12 = 6.0s), last note at beat 20 = 10.0s, audio = 10.5s
    cfg_path, _, _ = _make_timed_song_fixture(
        tmp_path,
        slug="trim_and_pad_demo",
        audio_dur_sec=10.5,
        bpm=120.0,
        first_note_beat=12.0,
        last_note_end_beat=20.0,
    )

    # Trim 5.5s off the intro (leaving first note at 0.5s), keep AUTO >= 2.5s lead-in (+1 bar = +2.0s -> 2.5s!),
    # and extend outro to 4.0s after last note (10.0 + 4.0 = 14.0s > 10.5s audio -> appends 3.5s silence!).
    res = update_song_timing(
        "trim_and_pad_demo",
        lead_in_sec=None,  # AUTO >= 2.5s rule
        start_trim_sec=5.5,
        outro_sec=4.0,
        song_end_sec=None,
        config_path=cfg_path,
    )
    assert res["ok"] is True
    tm = res["timing"]
    assert tm["start_trim_sec"] == pytest.approx(5.5, abs=0.02)
    assert tm["pad_bars"] == 1  # 0.5s + 2.0s (1 bar) = 2.5s >= 2.5s!
    assert tm["pad_sec"] == pytest.approx(2.0, abs=0.02)
    assert tm["exported_first_note_sec"] == pytest.approx(2.5, abs=0.02)
    assert tm["effective_end_sec"] == pytest.approx(14.0, abs=0.02)
    assert tm["tail_padded_sec"] == pytest.approx(3.5, abs=0.05)
    # Exported length = (14.0 - 5.5) + 2.0 = 10.5s
    assert tm["exported_duration_sec"] == pytest.approx(10.5, abs=0.05)

    ch_res = ch_mod.export_clone_hero_song("trim_and_pad_demo", config_path=cfg_path, audio_format="wav")
    ch_dir = Path(str(ch_res["export_dir"]))
    gtr_info = sf.info(str(ch_dir / "guitar.wav"))
    assert (gtr_info.frames / gtr_info.samplerate) == pytest.approx(10.5, abs=0.05)

    # Verify exported MIDI passes full validation with 0 errors
    qa = validate_midi_file(ch_dir / "notes.mid", sanitize_hungarian_fonts=False)
    assert qa.valid is True and qa.error_count == 0


def test_explicit_song_end_before_last_note_clips_midi_cleanly(tmp_path: Path) -> None:
    cfg_path, _, _ = _make_timed_song_fixture(
        tmp_path,
        slug="explicit_cut_demo",
        audio_dur_sec=20.0,
        bpm=120.0,
        first_note_beat=0.5,
        last_note_end_beat=24.0,  # last note at 12.0s
    )

    # Explicitly cut song at 5.0s (before the final note at 12s!)
    res = update_song_timing(
        "explicit_cut_demo",
        lead_in_sec=2.5,
        start_trim_sec=0.0,
        outro_sec=None,
        song_end_sec=5.0,
        config_path=cfg_path,
    )
    assert res["ok"] is True
    assert res["timing"]["end_mode"] == "explicit"
    assert res["timing"]["effective_end_sec"] == pytest.approx(5.0, abs=0.02)

    ch_res = ch_mod.export_clone_hero_song("explicit_cut_demo", config_path=cfg_path, audio_format="wav")
    ch_dir = Path(str(ch_res["export_dir"]))
    qa = validate_midi_file(ch_dir / "notes.mid", sanitize_hungarian_fonts=False)
    assert qa.valid is True and qa.error_count == 0


def test_gui_server_chart_timing_endpoints(tmp_path: Path) -> None:
    cfg_path, _, _ = _make_timed_song_fixture(
        tmp_path, slug="api_timing_demo", audio_dur_sec=22.0, bpm=120.0, first_note_beat=0.5, last_note_end_beat=12.0
    )

    app_state = gui_server.GHWTAppState(root=tmp_path, config_path=cfg_path)
    handler_cls = gui_server.make_handler(app_state)
    httpd = gui_server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"

    try:
        # GET /api/chart/<slug> includes `timing` object with warning for 16s tail
        with urllib.request.urlopen(f"{base}/api/chart/api_timing_demo", timeout=5) as resp:
            chart_payload = json.loads(resp.read().decode("utf-8"))
        assert chart_payload["ok"] is True
        assert chart_payload["timing"]["tail_glitch_warning"] is True
        assert chart_payload["timing"]["lead_in_is_auto"] is True

        # POST /api/chart/<slug>/timing applies custom lead_in & outro
        req = urllib.request.Request(
            f"{base}/api/chart/api_timing_demo/timing",
            data=json.dumps({"lead_in_sec": 4.0, "start_trim_sec": 0.0, "outro_sec": 2.5, "song_end_sec": None}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            upd = json.loads(resp.read().decode("utf-8"))
        assert upd["ok"] is True
        assert upd["timing"]["lead_in_sec"] == 4.0
        assert upd["timing"]["outro_sec"] == 2.5
        assert upd["timing"]["tail_glitch_warning"] is False
        assert upd["timing"]["effective_end_sec"] == pytest.approx(8.5, abs=0.05)

        # Invalid negative value returns 400
        bad_req = urllib.request.Request(
            f"{base}/api/chart/api_timing_demo/timing",
            data=json.dumps({"lead_in_sec": -2.0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(bad_req, timeout=5)
        assert exc_info.value.code == 400
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=3)
