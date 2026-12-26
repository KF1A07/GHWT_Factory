"""Sustains must follow the struck note, not the background; the manager must report build facts."""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path

import librosa
import mido
import numpy as np
import pytest

from gui_server import create_server
from scripts.common import TempoGrid
from scripts.sustain_tracker import SustainTracker, apply_sustains

inst_mod = importlib.import_module("scripts.02_chart_instruments")
SR = 22050
GRID = TempoGrid({"global_bpm": 120.0, "duration_sec": 24.0}, tpb=480)
# (start beat, MIDI pitch, held beats) at 120 BPM
PLAYED = [(4, 64, 4.0), (12, 67, 0.4), (16, 71, 2.0), (24, 62, 6.0), (36, 69, 0.4), (40, 66, 3.0)]


def _stem(pad_level: float) -> np.ndarray:
    t = np.arange(24 * SR) / SR
    y = np.random.default_rng(1).normal(0, 0.001, len(t))
    for midi in (45, 52, 57):  # a pad that never stops, so overall loudness never drops
        y += pad_level * np.sin(2 * np.pi * librosa.midi_to_hz(midi) * t) * (1 + 0.15 * np.sin(2 * np.pi * 0.4 * t))
    for beat, midi, held in PLAYED:
        s, n = int(beat * 0.5 * SR), int(held * 0.5 * SR)
        env = np.minimum(1, np.minimum(np.arange(n) / 200, np.arange(n)[::-1] / 800))
        for h in (1, 2, 3):
            y[s : s + n] += 0.12 / h * env * np.sin(2 * np.pi * librosa.midi_to_hz(midi) * h * t[:n])
    return y.astype(np.float32)


@pytest.mark.parametrize("pad_level", [0.0, 0.05, 0.12])
def test_sustain_lengths_match_known_notes_under_a_constant_pad(pad_level: float) -> None:
    mag = np.abs(librosa.cqt(_stem(pad_level), sr=SR, hop_length=512, fmin=librosa.note_to_hz("E2"), n_bins=60))
    ghost = 32  # charted here, but nothing is struck
    notes = [inst_mod.NoteEvent(b * 480, b * 480 + 960, 97) for b in sorted([p[0] for p in PLAYED] + [ghost])]
    got = {n.start_tick // 480: (n.end_tick - n.start_tick) / 480 for n in apply_sustains(notes, SustainTracker(mag, SR / 512), GRID)}
    for beat, _, held in PLAYED:
        if held < 1:
            assert got[beat] < 0.3, beat
        else:
            assert abs(got[beat] - held) <= 0.5, (beat, got[beat])
    assert got[ghost] < 0.3


def test_tick_to_sec_inverts_sec_to_tick() -> None:
    grid = TempoGrid({"duration_sec": 60, "tempo_changes": [{"tick": 0, "bpm": 100.0}, {"tick": 1920, "bpm": 130.0}]})
    for tick in (0, 700, 1920, 5000):
        assert abs(grid.sec_to_tick(grid.tick_to_sec(tick)) - tick) <= 1


def test_manager_reports_update_time_source_and_stale_builds(tmp_path: Path) -> None:
    cfg = tmp_path / "config.yaml"
    cfg.write_text(json.dumps({"paths": {k: str(tmp_path / k) for k in ("inbox", "work", "ready_to_edit")}}), encoding="utf-8")
    ready, work = tmp_path / "ready_to_edit" / "demo", tmp_path / "work" / "demo"
    for folder in ("GHWT_MOD", "CLONE_HERO"):
        (ready / folder / "x").mkdir(parents=True)
        (ready / folder / "x" / "song.ini").write_text("[song]", encoding="utf-8")
    work.mkdir(parents=True)
    (ready / "notes.mid").write_bytes(b"x")
    os.utime(ready / "notes.mid", (2000, 2000))
    os.utime(ready / "GHWT_MOD" / "x" / "song.ini", (1000, 1000))
    os.utime(ready / "CLONE_HERO" / "x" / "song.ini", (3000, 3000))
    inst_mod.write_guitar_source_info(work, {"guitar_rms": 0.012, "other_rms": 0.09}, "guitar", "guitar", 0.0)

    httpd, app = create_server(host="127.0.0.1", port=0, root=tmp_path, config_path=cfg)
    httpd.server_close()
    s = app.get_song_summary("demo")
    assert s["chart_updated"] == 2000
    assert s["builds"]["ghwt"]["outdated"] is True and s["builds"]["clone_hero"]["outdated"] is False
    assert s["guitar_source_info"]["used"] == "guitar" and s["guitar_source_info"]["recommended"] == "mix"
    assert s["guitar_source_info"]["setting_changed"] is True


def test_new_tempo_map_keeps_vocals_at_the_same_seconds(tmp_path: Path) -> None:
    stems_mod = importlib.import_module("scripts.01_stems_and_tempo")
    audit_mod = importlib.import_module("scripts.vocal_audit")
    old = stems_mod.write_tempo_midi({"global_bpm": 126.05}, tmp_path / "old.mid")
    changes = [{"tick": 0, "time_sec": 0, "bpm": 125.0}, {"tick": 1920, "time_sec": 3.84, "bpm": 118.0}]
    new = stems_mod.write_tempo_midi({"global_bpm": 125.0, "tempo_changes": changes}, tmp_path / "new.mid")
    mid = mido.MidiFile(str(old))
    mid.tracks.append(mido.MidiTrack([
        mido.MetaMessage("track_name", name="PART VOCALS", time=0),
        *[m for i in range(20) for m in (
            mido.MetaMessage("lyrics", text=f"w{i}", time=1200),
            mido.Message("note_on", note=60, velocity=100, time=0),
            mido.Message("note_off", note=60, velocity=0, time=400),
        )],
    ]))
    vocals = tmp_path / "vocals.mid"
    mid.save(str(vocals))
    before, _ = audit_mod.extract_vocal_midi_events(vocals)
    stems_mod.retime_vocals_to_tempo(vocals, new)
    after, _ = audit_mod.extract_vocal_midi_events(vocals)
    assert [n["lyric"] for n in after] == [n["lyric"] for n in before]
    assert max(abs(a["start_sec"] - b["start_sec"]) for a, b in zip(after, before)) < 0.003
