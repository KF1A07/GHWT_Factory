"""The self-check must find and repair damaged charts of generated songs, and leave good charts alone."""

from __future__ import annotations

import importlib
import json
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import mido
import numpy as np
import pytest
import soundfile as sf

from scripts import self_repair
from scripts.chart_quality import SR, SongEvidence, assess_instrument, assess_timing, read_part_notes
from scripts.common import CHART_VERSION, SongBlueprint, SongMeta, TempoGrid, load_quality, quality_state, resolve_paths

stage1 = importlib.import_module("scripts.01_stems_and_tempo")
stage2 = importlib.import_module("scripts.02_chart_instruments")
stage4 = importlib.import_module("scripts.04_merge_and_validate")
stage5 = importlib.import_module("scripts.05_build_reaper")

BPM, START, DURATION = 126.4, 0.31, 60.0
STEP = 60.0 / BPM / 4  # one 16th


def _pluck(midi: float, seconds: float, sr: int) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    f = 440.0 * 2 ** ((midi - 69) / 12)
    tone = sum(np.sin(2 * np.pi * f * h * t) / h for h in (1, 2, 3, 4, 5))
    return 0.16 * tone * np.exp(-5 * t) * np.minimum(1, t * 400)


def _add(y: np.ndarray, at: float, clip: np.ndarray, sr: int) -> None:
    i = int(at * sr)
    if 0 <= i < len(y):
        # Fade the end, or cutting the clip off would click like a second attack
        clip = (clip * np.minimum(1, np.arange(len(clip))[::-1] / (0.25 * len(clip))))[: len(y) - i]
        y[i : i + len(clip)] += clip


def _make_stems(folder: Path) -> Dict[str, List[float]]:
    """Write six stems; returns the true start times of every guitar, bass and drum hit."""
    sr, rng = 44100, np.random.default_rng(7)
    n = int(DURATION * sr)
    out = {k: rng.normal(0, 0.0005, n) for k in ("drums", "bass", "guitar", "vocals", "other")}
    truth: Dict[str, List[float]] = {"drums": [], "bass": [], "guitar": []}
    total = int((DURATION - START - 1.0) / STEP)
    riff = rng.random((4, 16)) < 0.42
    tune = rng.integers(52, 76, (4, 16))
    for k in range(total):
        at, beat16, bar = START + k * STEP, k % 16, (k // 16) % 4
        if beat16 % 2 == 0:
            truth["drums"].append(at)
            _add(out["drums"], at, 0.05 * rng.normal(size=1800) * np.exp(-np.arange(1800) / 350), sr)
        if beat16 in (0, 8, 10):
            t = np.arange(6000) / sr
            _add(out["drums"], at, 0.5 * np.sin(2 * np.pi * (55 * t + 2.2 * (1 - np.exp(-28 * t)))) * np.exp(-18 * t), sr)
        if beat16 in (4, 12):
            _add(out["drums"], at, 0.25 * rng.normal(size=4000) * np.exp(-np.arange(4000) / 900), sr)
        if beat16 in (0, 3, 6, 8, 12, 14):
            truth["bass"].append(at)
            _add(out["bass"], at, 1.6 * _pluck(33 + [0, 5, 3, 7][bar], 0.3, sr), sr)
        if riff[bar, beat16]:
            truth["guitar"].append(at)
            _add(out["guitar"], at, _pluck(tune[bar, beat16], 0.35, sr), sr)
    for k in range(3, 26, 4):  # a few sung notes, enough for stage 04
        _add(out["vocals"], START + k * 16 * STEP / 2, 1.2 * _pluck(64 + k % 5, 0.9, sr), sr)
    out["song"] = sum(out.values()) * 0.8
    folder.mkdir(parents=True)
    for name, y in out.items():
        sf.write(folder / f"{name}.wav", y.astype(np.float32), sr, subtype="PCM_16")
    return truth


def _paths(root: Path) -> Tuple[Path, Dict[str, Path]]:
    cfg = root / "config.yaml"
    data = {"paths": {k: str(root / k) for k in ("inbox", "work", "ready_to_edit")}, "instruments": {"guitar_source": "auto"}}
    cfg.write_text(json.dumps(data), encoding="utf-8")
    return cfg, resolve_paths(data)


def _finish(cfg: Path) -> None:
    stage4.run_merge_and_validate("demo", config_path=cfg)
    stage5.run_build_reaper("demo", config_path=cfg)


@pytest.fixture(scope="module")
def good_song(tmp_path_factory: pytest.TempPathFactory) -> Tuple[Path, Dict[str, List[float]]]:
    """A song charted by the normal stages (Demucs and Whisper replaced by known stems and a known melody)."""
    root = tmp_path_factory.mktemp("good")
    cfg, paths = _paths(root)
    work, stems = paths["work"] / "demo", paths["ready_to_edit"] / "demo" / "stems"
    truth = _make_stems(stems)
    work.mkdir(parents=True)
    meta = SongMeta(slug="demo", source_audio=str(stems / "song.wav"))
    (work / "blueprint.json").write_text(SongBlueprint(meta=meta).model_dump_json(), encoding="utf-8")
    stage1.recompute_tempo_from_stems("demo", config_path=cfg)
    stage2.run_chart_instruments("demo", config_path=cfg)
    grid = TempoGrid(json.loads((work / "tempo_meta.json").read_text(encoding="utf-8")))
    track, last = mido.MidiTrack([mido.MetaMessage("track_name", name="PART VOCALS")]), 0
    for k in range(3, 26, 4):
        a = grid.sec_to_tick(START + k * 8 * STEP)
        for tick, msgs in ((a, [("note_on", 105), ("lyric", 0), ("note_on", 64)]), (a + 480, [("note_off", 64), ("note_off", 105)])):
            for kind, note in msgs:
                msg = mido.MetaMessage("lyrics", text="la") if kind == "lyric" else mido.Message(kind, note=note, velocity=100)
                track.append(msg.copy(time=tick - last))
                last = tick
    mid = mido.MidiFile(type=1, ticks_per_beat=480)
    mid.tracks += [mido.MidiFile(str(work / "tempo.mid")).tracks[0], track]
    mid.save(str(work / "vocals.mid"))
    _finish(cfg)
    return root, truth


@pytest.fixture()
def song(good_song: Tuple[Path, Dict[str, List[float]]], tmp_path: Path) -> Tuple[Path, Dict[str, Path]]:
    shutil.copytree(good_song[0], tmp_path / "w")
    return _paths(tmp_path / "w")


def _hits(notes: List[float], truth: List[float], tol: float = 0.035) -> Tuple[float, float]:
    """Independent of the quality module: share of notes on a true hit, share of true hits with a note."""
    a, b = np.array(notes), np.array(truth)
    gap = np.abs(a[:, None] - b[None, :])
    return float((gap.min(axis=1) <= tol).mean()), float((gap.min(axis=0) <= tol).mean())


def _starts(paths: Dict[str, Path], part: str) -> List[float]:
    return [n[0] for n in read_part_notes(paths["ready_to_edit"] / "demo" / "notes.mid", part)]


def _set_version(paths: Dict[str, Path], version: object) -> None:
    for name in ("tempo_meta.json", "guitar_source.json"):
        p = paths["work"] / "demo" / name
        p.write_text(json.dumps({**json.loads(p.read_text(encoding="utf-8")), "chart_version": version}), encoding="utf-8")


def _scramble(paths: Dict[str, Path], part: str) -> None:
    """Give a part random note times: as many notes, none of them meant."""
    p = paths["work"] / "demo" / "instruments_charted.mid"
    mid = mido.MidiFile(str(p))
    at = next(i for i, t in enumerate(mid.tracks) if t.name == part)
    count = sum(m.type == "note_on" and m.velocity > 0 and 96 <= m.note <= 100 for m in mid.tracks[at])
    ticks = np.sort(np.random.default_rng(3).choice(np.arange(8, 480 * 120, 55), count, replace=False))
    track, last = mido.MidiTrack([mido.MetaMessage("track_name", name=part)]), 0
    for i, t in enumerate(ticks):
        track.append(mido.Message("note_on", note=96 + i % 5, velocity=100, time=int(t) - last))
        track.append(mido.Message("note_off", note=96 + i % 5, velocity=0, time=40))
        last = int(t) + 40
    mid.tracks[at] = track
    mid.save(str(p))


def test_good_song_is_left_alone(song) -> None:
    cfg, paths = song
    before = (paths["ready_to_edit"] / "demo" / "notes.mid").read_bytes()
    report = self_repair.check_song("demo", cfg, use_gpu=False)
    parts = report["parts"]
    assert parts["timing"]["verdict"] == parts["drums"]["verdict"] == "good"
    assert parts["guitar"]["verdict"] == parts["bass"]["verdict"] == "good"
    assert report["actions"] == []
    assert (paths["ready_to_edit"] / "demo" / "notes.mid").read_bytes() == before
    assert not list((paths["work"] / "demo").glob("backup_*"))
    assert quality_state(paths, "demo") == "current"


def test_old_song_with_wrong_beat_map_and_random_parts_is_repaired(song, good_song) -> None:
    cfg, paths = song
    work, truth = paths["work"] / "demo", good_song[1]
    bad = {"global_bpm": 124.0, "duration_sec": DURATION, "tempo_changes": [{"tick": 0, "time_sec": 0.0, "bpm": 124.0}]}
    (work / "tempo_meta.json").write_text(json.dumps(bad), encoding="utf-8")
    stage1.write_tempo_midi(bad, work / "tempo.mid")
    stage2.run_chart_instruments("demo", config_path=cfg)  # quantised to the wrong beats
    stage1.retime_vocals_to_tempo(work / "vocals.mid", work / "tempo.mid")
    _scramble(paths, "PART BASS")
    _set_version(paths, None)
    _finish(cfg)
    assert quality_state(paths, "demo") == "unchecked"
    old_notes = (paths["ready_to_edit"] / "demo" / "notes.mid").read_bytes()
    old_vocals = _starts_vocals(paths)
    assert _hits(_starts(paths, "PART DRUMS"), truth["drums"])[0] < 0.8

    report = self_repair.check_song("demo", cfg, use_gpu=False)

    assert report["before"]["timing"]["verdict"] == "poor" and report["before"]["bass"]["verdict"] == "poor"
    assert {a["part"] for a in report["actions"]} >= {"timing", "bass", "drums"}
    for part, name in (("drums", "PART DRUMS"), ("bass", "PART BASS"), ("guitar", "PART GUITAR")):
        placed, found = _hits(_starts(paths, name), truth[part])
        assert placed > 0.9 and found > 0.8, (part, placed, found)
        assert report["parts"][part]["score"] >= report["before"][part]["score"]
    # The singer did not move, only the beat map under the notes
    assert np.allclose(old_vocals, _starts_vocals(paths), atol=0.003)
    backup = next(work.glob("backup_before_selfcheck_*"))
    assert (backup / "ready" / "notes.mid").read_bytes() == old_notes
    assert quality_state(paths, "demo") == "current"
    assert report["summary"]["fixed"] and not (work / ".repair").exists()


def _starts_vocals(paths: Dict[str, Path]) -> List[float]:
    from scripts.vocal_audit import extract_vocal_midi_events

    return [n["start_sec"] for n in extract_vocal_midi_events(paths["ready_to_edit"] / "demo" / "notes.mid")[0]]


def test_failed_final_check_puts_the_old_song_back(song, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg, paths = song
    _scramble(paths, "PART BASS")
    _finish(cfg)
    work, ready = paths["work"] / "demo", paths["ready_to_edit"] / "demo"
    keep = {p: p.read_bytes() for p in (ready / "notes.mid", ready / "demo.rpp", work / "instruments_charted.mid", work / "manifest.json")}
    monkeypatch.setattr(self_repair.SongRepair, "_script", lambda self, name, *a, **k: name != "05_build_reaper.py")
    report = self_repair.check_song("demo", cfg, use_gpu=False)
    assert "put back" in report["note"] and report["actions"] == []
    assert all(p.read_bytes() == data for p, data in keep.items())
    assert not (work / "repair_unfinished.json").exists()


def test_hand_edited_chart_is_checked_but_not_changed(song) -> None:
    cfg, paths = song
    notes = paths["ready_to_edit"] / "demo" / "notes.mid"
    mid = mido.MidiFile(str(notes))
    track = next(t for t in mid.tracks if t.name == "PART BASS")
    del track[1 : len(track) // 2]
    mid.save(str(notes))
    before = notes.read_bytes()
    report = self_repair.check_song("demo", cfg, use_gpu=False)
    assert "edited" in report["note"] and notes.read_bytes() == before


def test_interrupted_repair_is_undone_on_the_next_run(song) -> None:
    cfg, paths = song
    notes = paths["ready_to_edit"] / "demo" / "notes.mid"
    before = notes.read_bytes()
    job = self_repair.SongRepair("demo", cfg, use_gpu=False)
    backup = job._backup()
    (paths["work"] / "demo" / "repair_unfinished.json").write_text(json.dumps({"backup": str(backup)}), encoding="utf-8")
    notes.write_bytes(b"half written")
    self_repair.SongRepair("demo", cfg, use_gpu=False).recover()
    assert notes.read_bytes() == before


def test_states_tell_which_songs_need_a_check(song) -> None:
    cfg, paths = song
    assert quality_state(paths, "demo") == "unchecked" and quality_state(paths, "nope") == "none"
    self_repair.check_song("demo", cfg, repair=False, use_gpu=False)
    assert quality_state(paths, "demo") == "current"
    report = paths["work"] / "demo" / "quality.json"
    report.write_text(json.dumps({**load_quality(paths["work"], "demo"), "version": CHART_VERSION - 1}), encoding="utf-8")
    assert quality_state(paths, "demo") == "old_version"
    self_repair.check_song("demo", cfg, repair=False, use_gpu=False)
    with (paths["ready_to_edit"] / "demo" / "notes.mid").open("ab") as f:
        f.write(b" ")
    assert quality_state(paths, "demo") == "changed"


# ---------------------------------------------------------------------------
# Measurements
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def evidence(good_song) -> SongEvidence:
    return SongEvidence(good_song[0] / "ready_to_edit" / "demo" / "stems")


def _grid(bpm: float) -> Dict[str, object]:
    """A constant beat map whose beats meet the generated drums (beat 1 begins at START)."""
    beat = 60.0 / bpm
    lead = START % beat
    changes = [{"tick": 0, "bpm": 60.0 / lead}, {"tick": 480, "bpm": bpm}]
    return {"global_bpm": bpm, "duration_sec": DURATION, "tempo_changes": changes}


def test_timing_score_knows_true_wrong_and_two_thirds_speed(evidence: SongEvidence) -> None:
    true = assess_timing(_grid(BPM), evidence)
    assert true["score"] >= 90 and true["confidence"] == "high"
    assert assess_timing(_grid(BPM * 1.01), evidence)["verdict"] == "poor"
    slow = assess_timing(_grid(BPM / 1.5), evidence)
    assert slow["verdict"] == "poor" and slow["triple_share"] >= 0.5


def test_beat_tracker_follows_the_known_tempo(good_song) -> None:
    meta = json.loads((good_song[0] / "work" / "demo" / "tempo_meta.json").read_text(encoding="utf-8"))
    assert abs(meta["global_bpm"] - BPM) < 0.15
    beats = np.array(meta["beat_times"])
    off = (beats - START) / (4 * STEP)
    assert np.median(np.abs(off - np.round(off))) * 4 * STEP < 0.008


def test_parts_without_evidence_are_reported_as_unverified(tmp_path: Path, good_song) -> None:
    t = np.arange(40 * SR) / SR
    pad = sum(0.05 * np.sin(2 * np.pi * f * t + 2 * np.sin(2 * np.pi * 0.2 * t)) for f in (220.0, 277.2, 329.6))
    sf.write(tmp_path / "guitar.wav", pad, SR)
    sf.write(tmp_path / "bass.wav", np.random.default_rng(0).normal(0, 0.0005, len(t)), SR)
    ev = SongEvidence(tmp_path)
    notes = good_song[0] / "ready_to_edit" / "demo" / "notes.mid"
    for part in ("guitar", "bass", "drums"):
        assert assess_instrument(part, notes, ev)["verdict"] == "unverified", part


def test_only_evidence_beats_the_present_chart() -> None:
    def got(score, confidence="high"):
        return {"score": score, "confidence": confidence}

    assert self_repair.is_better(got(60), got(50))
    assert not self_repair.is_better(got(52), got(50))
    assert not self_repair.is_better(got(54, "low"), got(50))
    assert not self_repair.is_better(got(None, "none"), got(10))
    assert not self_repair.is_better(got(90), got(None, "none"))


def test_player_who_steadily_leads_the_beat_is_not_charted_at_random() -> None:
    grid = TempoGrid({"duration_sec": 60, "tempo_changes": [{"tick": 0, "bpm": 100.0}]})
    ticks = np.arange(0, 480 * 60, 240)[4:]
    jitter = np.random.default_rng(0).normal(0, 0.006, len(ticks))
    played = [grid.tick_to_sec(t) - 0.055 + j for t, j in zip(ticks, jitter)]
    assert stage2.snap_onsets_to_grid(played, grid) == list(ticks)


# ---------------------------------------------------------------------------
# Command line and song manager
# ---------------------------------------------------------------------------


def test_manager_reports_the_check_and_starts_repairs(song, monkeypatch: pytest.MonkeyPatch) -> None:
    import threading
    import urllib.error
    import urllib.request

    from gui_server import create_server

    cfg, paths = song
    httpd, app = create_server(host="127.0.0.1", port=0, root=cfg.parent, config_path=cfg)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    started: List[dict] = []
    monkeypatch.setattr(app.jobs, "start_pipeline", lambda **kw: (started.append(kw), (True, "ok"))[1])

    def post(route: str, body: dict) -> int:
        req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}{route}", json.dumps(body).encode(), method="POST")
        try:
            return urllib.request.urlopen(req, timeout=10).status
        except urllib.error.HTTPError as err:
            return err.code

    try:
        assert app.get_song_summary("demo")["quality"]["state"] == "unchecked"
        self_repair.check_song("demo", cfg, repair=False, use_gpu=False)
        quality = app.get_song_summary("demo")["quality"]
        assert quality["state"] == "current" and set(quality["scores"]) == set(self_repair.PARTS)
        assert any(line.startswith("Drums") for line in quality["checked"]) and "doubts" in quality
        assert post("/api/pipeline/repair", {"song": "demo"}) == 200 and post("/api/pipeline/repair", {}) == 200
        assert [(s["song"], s["repair"]) for s in started] == [("demo", True), (None, True)]
        assert post("/api/pipeline/repair", {"song": "missing"}) == 404
        assert post("/api/pipeline/repair", {"song": "../x"}) == 400
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_repairing_all_songs_skips_the_ones_already_checked(song, monkeypatch: pytest.MonkeyPatch) -> None:
    import run_pipeline

    cfg, _ = song
    calls: List[str] = []
    monkeypatch.setattr(run_pipeline, "run_self_check", lambda slug, *a: calls.append(slug) or True)
    assert run_pipeline.run_self_checks(cfg) == 0 and calls == ["demo"]
    self_repair.check_song("demo", cfg, repair=False, use_gpu=False)
    assert run_pipeline.run_self_checks(cfg) == 0 and calls == ["demo"]
    # Asking for one song by name always checks it
    assert run_pipeline.run_self_checks(cfg, "demo") == 0 and calls == ["demo", "demo"]
    assert run_pipeline.run_self_checks(cfg, "missing") == 1


def test_unintelligible_vocals_are_reported_as_a_language_problem() -> None:
    good = {"score": 90, "verdict": "good", "confidence": "high", "spots": []}
    parts = {p: dict(good) for p in self_repair.PARTS}
    parts["vocals"].update(score=20, verdict="poor", lines_checked=40, lines_right=4, lines_wrong=25)
    doubts = self_repair.describe({"parts": parts, "actions": []})["doubts"]
    assert any("language setting" in d for d in doubts)
    parts["vocals"].update(lines_right=30, lines_wrong=2)
    assert not any("language setting" in d for d in self_repair.describe({"parts": parts, "actions": []})["doubts"])
