"""Unit and integration tests for MIDI validation, RPP parser, PrebuiltMidiAdapter, and pipeline."""

from __future__ import annotations

import importlib
from pathlib import Path

import mido
import pytest
import yaml

PrebuiltMidiAdapter = importlib.import_module("scripts.02_chart_instruments").PrebuiltMidiAdapter
_reaper_mod = importlib.import_module("scripts.05_build_reaper")
parse_rpp_text = _reaper_mod.parse_rpp_text
validate_rpp_project = _reaper_mod.validate_rpp_project
from scripts.common import SongBlueprint, SongMeta
from scripts.validate_midi import validate_midi_file
from tests.synthetic_fixture import generate_synthetic_song


def _make_minimal_valid_midi(path: Path, tpb: int = 480) -> Path:
    mid = mido.MidiFile(type=1, ticks_per_beat=tpb)

    t0 = mido.MidiTrack()
    t0.append(mido.MetaMessage("track_name", name="TEMPO", time=0))
    t0.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    t0.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120), time=0))
    t0.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(t0)

    ev = mido.MidiTrack()
    ev.append(mido.MetaMessage("track_name", name="EVENTS", time=0))
    ev.append(mido.MetaMessage("text", text="[section verse_1]", time=0))
    ev.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(ev)

    for name in ("PART GUITAR", "PART BASS", "PART DRUMS"):
        tr = mido.MidiTrack()
        tr.append(mido.MetaMessage("track_name", name=name, time=0))
        tr.append(mido.Message("note_on", note=96, velocity=100, time=0))
        tr.append(mido.Message("note_off", note=96, velocity=0, time=240))
        tr.append(mido.MetaMessage("end_of_track", time=0))
        mid.tracks.append(tr)

    voc = mido.MidiTrack()
    voc.append(mido.MetaMessage("track_name", name="PART VOCALS", time=0))
    voc.append(mido.Message("note_on", note=105, velocity=100, time=0))
    voc.append(mido.MetaMessage("lyrics", text="vi-", time=0))
    voc.append(mido.Message("note_on", note=69, velocity=100, time=0))
    voc.append(mido.Message("note_off", note=69, velocity=0, time=240))
    voc.append(mido.MetaMessage("lyrics", text="lág", time=20))
    voc.append(mido.Message("note_on", note=71, velocity=100, time=0))
    voc.append(mido.Message("note_off", note=71, velocity=0, time=240))
    voc.append(mido.Message("note_off", note=105, velocity=0, time=20))
    voc.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(voc)

    mid.save(str(path))
    return path


def test_midi_validator_passes_valid_file(tmp_path: Path) -> None:
    mid_path = _make_minimal_valid_midi(tmp_path / "valid.mid")
    report = validate_midi_file(mid_path)
    assert report.valid is True
    assert report.error_count == 0


def test_midi_validator_catches_errors(tmp_path: Path) -> None:
    mid = mido.MidiFile(type=1, ticks_per_beat=240, charset="utf-8")  # Wrong TPB!
    t0 = mido.MidiTrack()
    t0.append(mido.MetaMessage("track_name", name="TEMPO", time=0))
    t0.append(mido.MetaMessage("end_of_track", time=0))  # Missing set_tempo!
    mid.tracks.append(t0)

    # Overlapping notes on PART GUITAR
    gtr = mido.MidiTrack()
    gtr.append(mido.MetaMessage("track_name", name="PART GUITAR", time=0))
    gtr.append(mido.Message("note_on", note=96, velocity=100, time=0))
    gtr.append(mido.Message("note_on", note=96, velocity=100, time=60))
    gtr.append(mido.Message("note_off", note=96, velocity=0, time=60))
    gtr.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(gtr)

    # Vocal note out of range & outside Note 105 phrase
    voc = mido.MidiTrack()
    voc.append(mido.MetaMessage("track_name", name="PART VOCALS", time=0))
    voc.append(mido.MetaMessage("lyrics", text="erdő", time=0))
    voc.append(mido.Message("note_on", note=90, velocity=100, time=0))
    voc.append(mido.Message("note_off", note=90, velocity=0, time=120))
    voc.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(voc)

    bad_path = tmp_path / "bad.mid"
    mid.save(str(bad_path))
    report = validate_midi_file(bad_path, sanitize_hungarian_fonts=True)
    codes = {f.code for f in report.findings}
    assert report.valid is False
    assert "invalid_tpb" in codes
    assert "missing_tempo" in codes
    assert "missing_track" in codes
    assert "overlapping_note" in codes
    assert "vocal_pitch_out_of_range" in codes
    assert "vocal_note_outside_phrase" in codes
    assert "unsanitized_hu_glyph" in codes


def test_rpp_syntax_parser_validation(tmp_path: Path) -> None:
    good_rpp = """<REAPER_PROJECT 0.1 "7.0/win64" 1700000000
  TEMPO 120.0 4 4
  <TEMPOENVEX
    PT 0 120.0 1
  >
  <TRACK {11111111-1111-1111-1111-111111111111}
    NAME "AUDIO - Vocals"
    <ITEM
      <SOURCE WAVE
        FILE "stems/vocals.wav"
      >
    >
  >
  <TRACK {22222222-2222-2222-2222-222222222222}
    NAME "MIDI Source (notes.mid)"
    <ITEM
      <SOURCE MIDI
        FILE "notes.mid"
      >
    >
  >
>
"""
    root = parse_rpp_text(good_rpp)
    assert root.tag == "REAPER_PROJECT"
    assert len([c for c in root.children if c.tag == "TRACK"]) == 2

    (tmp_path / "stems").mkdir()
    (tmp_path / "stems" / "vocals.wav").write_bytes(b"RIFF")
    (tmp_path / "notes.mid").write_bytes(b"MThd")
    rpp_file = tmp_path / "test.rpp"
    rpp_file.write_text(good_rpp, encoding="utf-8")
    summary = validate_rpp_project(rpp_file)
    assert summary["valid"] is True

    # Unclosed block must raise ValueError
    with pytest.raises(ValueError, match="Unclosed"):
        parse_rpp_text('<REAPER_PROJECT 0.1 "7.0"\n  <TRACK\n')

    # Unmatched closing '>' must raise ValueError
    with pytest.raises(ValueError, match="Unmatched"):
        parse_rpp_text('<REAPER_PROJECT 0.1 "7.0"\n>\n>\n')


def test_prebuilt_midi_adapter_imports_external_chart(tmp_path: Path) -> None:
    ext_mid = _make_minimal_valid_midi(tmp_path / "instruments.mid", tpb=960)
    bp = SongBlueprint(
        meta=SongMeta(
            slug="ext_test",
            source_audio=str(tmp_path / "audio.wav"),
            has_instruments_midi=True,
            instruments_midi_path=str(ext_mid),
        )
    )
    adapter = PrebuiltMidiAdapter(ext_mid)
    tracks = adapter.chart(bp, tmp_path, {"global_bpm": 120.0, "duration_sec": 4.0}, {"instruments": {"ticks_per_beat": 480}})
    assert set(tracks.keys()) == {"PART GUITAR", "PART BASS", "PART DRUMS"}
    # Original 240 ticks at 960 TPB must rescale to 120 ticks at 480 TPB
    gtr_notes = [m for m in tracks["PART GUITAR"] if m.type in ("note_on", "note_off")]
    assert len(gtr_notes) == 2
    assert gtr_notes[1].time == 120


def test_end_to_end_pipeline_cpu_fallback_and_resume(tmp_path: Path) -> None:
    """Runs all 6 stages in an isolated temp workspace with --skip-gpu-models and verifies resume."""
    inbox = tmp_path / "inbox"
    work = tmp_path / "work"
    ready = tmp_path / "ready_to_edit"
    cache = tmp_path / ".cache"

    cfg_path = tmp_path / "config.yaml"
    cfg_data = {
        "paths": {
            "inbox": str(inbox),
            "work": str(work),
            "ready_to_edit": str(ready),
            "cache_dir": str(cache),
        },
        "audio": {"target_sample_rate": 44100, "target_bit_depth": 16, "target_channels": 2, "peak_normalize_db": -1.0},
        "stems": {"demucs_model": "htdemucs_6s", "demucs_fallback_model": "htdemucs_ft", "demucs_segment": 7},
        "tempo": {"min_bpm": 60.0, "max_bpm": 200.0, "drift_warn_percent": 4.0},
        "instruments": {"backend": "auto", "ticks_per_beat": 480, "grid_subdivision": 16, "generate_star_power": True},
        "vocals": {
            "language": "hu",
            "whisperx_model": "medium",
            "compute_type": "int8",
            "compute_type_fallback": "float32",
            "midi_min_pitch": 36,
            "midi_max_pitch": 84,
            "phrase_gap_seconds": 1.5,
            "pitch_slide_semitones": 2.0,
            "min_slide_duration_seconds": 0.16,
            "sanitize_hungarian_fonts": True,
        },
        "validation": {
            "ticks_per_beat": 480,
            "required_tracks": ["EVENTS", "PART GUITAR", "PART BASS", "PART DRUMS", "PART VOCALS"],
        },
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")

    slug = "_pytest_smoke"
    generate_synthetic_song(inbox / slug)

    from run_pipeline import run_song_pipeline

    ok = run_song_pipeline(slug=slug, config_path=cfg_path, force=False, skip_gpu_models=True, max_retries=0)
    assert ok is True

    out_dir = ready / slug
    assert (out_dir / f"{slug}.rpp").exists()
    assert (out_dir / "notes.mid").exists()
    assert (out_dir / "review_notes.md").exists()
    for sname in ("vocals.wav", "guitar.wav", "bass.wav", "drums.wav", "other.wav", "song.wav"):
        assert (out_dir / "stems" / sname).exists()

    report = validate_midi_file(out_dir / "notes.mid", sanitize_hungarian_fonts=True)
    assert report.valid is True
    assert report.error_count == 0

    rpp_summary = validate_rpp_project(out_dir / f"{slug}.rpp")
    assert rpp_summary["valid"] is True

    # Re-run without --force: must skip every stage cleanly and stay valid
    ok2 = run_song_pipeline(slug=slug, config_path=cfg_path, force=False, skip_gpu_models=True, max_retries=0)
    assert ok2 is True

    # Verify GHWT:DE song.ini was generated cleanly with font-safe Title, Artist & Checksum
    ini_path = out_dir / "song.ini"
    assert ini_path.exists()
    ini_text = ini_path.read_text(encoding="utf-8")
    assert "[SongInfo]" in ini_text
    assert "Checksum=teszt_zenekar_vilagvege_menetsze" in ini_text
    assert "Title=Világvége Menetszél" in ini_text
    assert "Artist=Teszt Zenekar" in ini_text


def test_build_ghwt_song_ini_sanitizes_hungarian_fonts_and_ytdlp_ids() -> None:
    build_ghwt_song_ini = _reaper_mod.build_ghwt_song_ini
    bp = SongBlueprint(
        meta=SongMeta(
            slug="erdoben_test",
            artist="Győri Űrhajósok",
            title="Őszi Tűzhely [u4GtXE6tMzs]",
            year=2019,
            genre="Alternative Rock",
            source_audio="audio.wav",
        )
    )
    ini = build_ghwt_song_ini(bp, sanitize_fonts=True)
    assert "Title=Öszi Tüzhely" in ini
    assert "Artist=Györi Ürhajósok" in ini
    assert "u4GtXE6tMzs" not in ini
    assert "Checksum=gyori_urhajosok_oszi_tuzhely" in ini
    assert "Year=2019" in ini


def test_map_pitches_to_5_frets_preserves_melodic_contour_across_octave() -> None:
    inst_mod = importlib.import_module("scripts.02_chart_instruments")
    # Ascending riff across B3 (59) -> C4 (60) -> D4 (62) -> E4 (64): MUST move UP, never wrap B->C down to Green!
    pitches = [57.0, 59.0, 60.0, 60.0, 62.0, 64.0, 60.0, 57.0]
    times = [0.0, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 1.75]
    lanes = inst_mod.map_pitches_to_5_frets(pitches, times)
    assert len(lanes) == len(pitches)
    # B3 (59) -> C4 (60) ascends (must NOT wrap backward!)
    assert lanes[2] > lanes[1]
    # Repeated C4 (60 -> 60) MUST stay on the exact same fret button
    assert lanes[3] == lanes[2]
    # Continuing up C4 -> D4 -> E4 rises monotonically
    assert lanes[4] >= lanes[3] and lanes[5] >= lanes[4]
    # Descending E4 -> C4 -> A3 moves strictly downward
    assert lanes[6] < lanes[5] and lanes[7] < lanes[6]


def test_multicue_onset_detector_catches_legato_bass_pitch_changes() -> None:
    import numpy as np

    inst_mod = importlib.import_module("scripts.02_chart_instruments")
    sr = 22050
    # Synthesize a 4-note PURE LEGATO bassline (constant amplitude, zero silence gap!)
    # A1 (55 Hz) -> C2 (65.4 Hz) -> D2 (73.4 Hz) -> E2 (82.4 Hz), 0.75s each
    freqs = [55.0, 65.41, 73.42, 82.41]
    segs = []
    phase = 0.0
    for f in freqs:
        n_samp = int(0.75 * sr)
        t = np.arange(n_samp, dtype=np.float64) / sr
        ph = phase + 2.0 * np.pi * f * t
        phase = float(ph[-1]) % (2.0 * np.pi)
        # Bass tone with subtle 2nd harmonic
        segs.append((0.45 * np.sin(ph) + 0.15 * np.sin(2.0 * ph)).astype(np.float32))
    y = np.concatenate([np.zeros(int(0.2 * sr), dtype=np.float32)] + segs + [np.zeros(int(0.2 * sr), dtype=np.float32)])

    onsets, _, _, _, _, _, _ = inst_mod.detect_multicue_note_onsets(
        y,
        sr,
        fmin_hz=41.2,
        n_bins=40,
        band_low_hz=35.0,
        band_high_hz=480.0,
        pitch_step_semitones=1.0,
        enable_rhythm_grid_fill=False,
    )
    # Must catch at least the initial entry + all 3 legato pitch changes (>= 4 notes)!
    assert len(onsets) >= 4
    # Must fire near each transition (0.20s, 0.95s, 1.70s, 2.45s)
    for target_t in (0.95, 1.70, 2.45):
        assert any(abs(t - target_t) <= 0.18 for t in onsets), f"Missed legato note change near {target_t}s (got {onsets})"


def test_build_song_chord_voicing_map_is_consistent_and_ergonomic() -> None:
    inst_mod = importlib.import_module("scripts.02_chart_instruments")
    from scripts.common import ChordItem

    chords = [
        ChordItem(symbol="Am", normalized_symbol="Am", root_midi=9, quality="min"),
        ChordItem(symbol="F", normalized_symbol="F", root_midi=5, quality="maj"),
        ChordItem(symbol="C", normalized_symbol="C", root_midi=0, quality="maj"),
        ChordItem(symbol="G", normalized_symbol="G", root_midi=7, quality="maj"),
        ChordItem(symbol="Dm", normalized_symbol="Dm", root_midi=2, quality="min"),
        ChordItem(symbol="E", normalized_symbol="E", root_midi=4, quality="maj"),
    ]
    bp = SongBlueprint(
        meta=SongMeta(slug="voicing_test", source_audio="audio.wav"),
        key="Am",
        chords_flat=chords,
    )
    detected = [(9, "min"), (5, "maj"), (0, "maj"), (7, "maj")] * 4
    vmap = inst_mod.build_song_chord_voicing_map(bp, detected)
    assert len(vmap) >= 6
    # Every grip must be strictly ergonomic (never awkward G+O [0, 4] stretch!)
    for grip in vmap.values():
        assert 0 <= grip[0] < grip[1] <= 4
        assert (grip[1] - grip[0]) <= 2
        assert grip != (0, 4)
    # Core 4 chords (Am, F, C, G) must have distinct playable shapes
    core_grips = {vmap[(9, "min")], vmap[(5, "maj")], vmap[(0, "maj")], vmap[(7, "maj")]}
    assert len(core_grips) == 4


def test_harmonix_difficulty_reduction_easy_medium_hard_expert_rules() -> None:
    from collections import defaultdict

    inst_mod = importlib.import_module("scripts.02_chart_instruments")
    NE = inst_mod.NoteEvent
    tpb = 480
    bar = 4 * tpb  # 1920

    # Build a 4-bar Expert chart with 16th-note runs, pickup notes right before bar downbeats,
    # 3-note chorus chords, an awkward G+Y+O chord (to test Hard G+O guard), and HOPO/Strum markers
    expert = []
    for b in range(4):
        bt = b * bar
        # Bar downbeat: 3-note chord (G+R+Y on even bars, G+Y+O on odd bars)
        if b % 2 == 0:
            for p in (96, 97, 98):
                expert.append(NE(bt, bt + 180, p, 100))
        else:
            for p in (96, 98, 100):
                expert.append(NE(bt, bt + 180, p, 100))
        # Fast 16th-note single-note run across beats 1..3 + pickup right before next downbeat!
        for step, lane in [(240, 1), (360, 2), (480, 3), (720, 2), (840, 3), (960, 4), (1200, 3), (1440, 2), (1680, 1), (1800, 2)]:
            expert.append(NE(bt + step, bt + step + 80, 96 + lane, 100))

    hopos = [
        NE(480, 525, 101, 100),   # Force HOPO on single note
        NE(240, 285, 102, 100),   # Force Strum on single note
    ]
    reduced = inst_mod._reduce_fret_difficulties(expert, tpb=tpb, expert_hopo_markers=hopos)

    def _group(lo: int, hi: int):
        g = defaultdict(list)
        for n in reduced:
            if lo <= n.pitch <= hi:
                g[n.start_tick].append(n.pitch - lo)
        return g

    g_exp = _group(96, 100)
    g_hard = _group(84, 88)
    g_med = _group(72, 75)
    g_easy = _group(60, 62)

    # 1. Strict hit-count progression Easy < Medium < Hard <= Expert
    assert 0 < len(g_easy) < len(g_med) < len(g_hard) <= len(g_exp)

    # 2. Beat-hierarchy guarantee: Bar downbeats (0, 1920, 3840, 5760) NEVER dropped despite 16th-note pickup at -120!
    for b in range(4):
        bt = b * bar
        assert bt in g_easy, f"Easy dropped bar downbeat {bt}"
        assert bt in g_med, f"Medium dropped bar downbeat {bt}"
        assert bt in g_hard, f"Hard dropped bar downbeat {bt}"

    # 3. Easy: strictly 3 lanes (0..2), ZERO chords
    assert all(len(lanes) == 1 and 0 <= lanes[0] <= 2 for lanes in g_easy.values())

    # 4. Medium: strictly 4 lanes (0..3), max 2-note chords, ZERO G+B (0+3) stretches
    for lanes in g_med.values():
        assert len(lanes) <= 2
        assert max(lanes) <= 3
        assert not (0 in lanes and 3 in lanes)

    # 5. Hard: max 2-note chords (3-note chords simplified), ZERO G+O (0+4) stretches, HOPO/Strum propagated
    for lanes in g_hard.values():
        assert len(lanes) <= 2
        assert not (0 in lanes and 4 in lanes)
    hard_markers = {n.pitch for n in reduced if n.pitch in (89, 90)}
    assert 89 in hard_markers and 90 in hard_markers


def test_structural_pattern_consistency_locks_repeating_riff() -> None:
    import numpy as np
    from scripts.common import TempoGrid

    inst_mod = importlib.import_module("scripts.02_chart_instruments")
    NE = inst_mod.NoteEvent
    tpb = 480
    bar = 4 * tpb  # 2.0s at 120 BPM
    grid = TempoGrid({"global_bpm": 120.0, "duration_sec": 24.0, "beat_times": [i * 0.5 for i in range(49)]}, tpb=tpb)

    sr, hop = 22050, 512
    n_frames = int(24.0 * sr / hop) + 10
    chroma = np.full((12, n_frames), 0.05, dtype=np.float32)
    rms_times = np.linspace(0.0, 24.0, n_frames)
    rms_env = np.full(n_frames, 0.25, dtype=np.float64)

    # Give Bars 0-1 and Bars 4-5 the exact same distinctive harmonic riff (Am -> F -> C -> G)
    def _paint_bar_pair(start_bar: int) -> None:
        roots = [9, 9, 5, 5, 0, 0, 7, 7]  # 8 half-bar beats across 2 bars
        for i, r in enumerate(roots):
            t0 = start_bar * 2.0 + i * 0.5
            t1 = t0 + 0.5
            f0 = int(t0 * sr / hop)
            f1 = min(n_frames, int(t1 * sr / hop))
            chroma[:, f0:f1] = 0.02
            chroma[r, f0:f1] = 1.0
            chroma[(r + 7) % 12, f0:f1] = 0.7

    _paint_bar_pair(0)
    _paint_bar_pair(4)

    # Put canonical riff on Bars 0-1 (lanes 0, 2, 1, 3) and drifted lanes on Bars 4-5 (lanes 1, 3, 2, 4)
    expert = []
    for b in range(10):
        bt = b * bar
        for q, lane in enumerate([0, 2, 1, 3] if b < 4 else [1, 3, 2, 4]):
            expert.append(NE(bt + q * tpb, bt + q * tpb + 120, 96 + lane, 100))

    locked, bars_locked = inst_mod.enforce_structural_pattern_consistency(
        expert, chroma, rms_env, rms_times, grid, sr=sr, hop_length=hop, sim_threshold=0.90
    )
    assert bars_locked >= 1
    bar0_pitches = sorted((n.start_tick % bar, n.pitch) for n in locked if 0 <= n.start_tick < bar)
    bar4_pitches = sorted((n.start_tick % bar, n.pitch) for n in locked if 4 * bar <= n.start_tick < 5 * bar)
    assert bar4_pitches == bar0_pitches


def test_extract_chart_preview_exports_hopo_and_solo_markers(tmp_path: Path) -> None:
    from scripts.validate_midi import extract_chart_for_preview

    mid = mido.MidiFile(type=1, ticks_per_beat=480)
    t0 = mido.MidiTrack()
    t0.append(mido.MetaMessage("track_name", name="TEMPO", time=0))
    t0.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120), time=0))
    t0.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(t0)

    gtr = mido.MidiTrack()
    gtr.append(mido.MetaMessage("track_name", name="PART GUITAR", time=0))
    # Build events via absolute ticks
    evs = [
        (0, 1, mido.Message("note_on", note=103, velocity=100, time=0)),   # Solo start
        (0, 1, mido.Message("note_on", note=96, velocity=100, time=0)),    # Exp hit 0 (strum)
        (0, 1, mido.Message("note_on", note=60, velocity=100, time=0)),    # Easy hit 0
        (60, 0, mido.Message("note_off", note=96, velocity=0, time=0)),
        (60, 0, mido.Message("note_off", note=60, velocity=0, time=0)),
        (120, 1, mido.Message("note_on", note=97, velocity=100, time=0)),  # Exp hit 1 (dt=120 -> auto HOPO!)
        (120, 1, mido.Message("note_on", note=61, velocity=100, time=0)),  # Easy hit 1 (NEVER HOPO)
        (180, 0, mido.Message("note_off", note=97, velocity=0, time=0)),
        (180, 0, mido.Message("note_off", note=61, velocity=0, time=0)),
        (240, 1, mido.Message("note_on", note=98, velocity=100, time=0)),  # Exp hit 2 (dt=120 + Force Strum 102!)
        (240, 1, mido.Message("note_on", note=102, velocity=100, time=0)),
        (300, 0, mido.Message("note_off", note=98, velocity=0, time=0)),
        (300, 0, mido.Message("note_off", note=102, velocity=0, time=0)),
        (480, 1, mido.Message("note_on", note=99, velocity=100, time=0)),  # Exp hit 3 (dt=240 + Force HOPO 101!)
        (480, 1, mido.Message("note_on", note=101, velocity=100, time=0)),
        (540, 0, mido.Message("note_off", note=99, velocity=0, time=0)),
        (540, 0, mido.Message("note_off", note=101, velocity=0, time=0)),
        (960, 0, mido.Message("note_off", note=103, velocity=0, time=0)),  # Solo end (1.0s)
    ]
    evs.sort(key=lambda x: (x[0], x[1]))
    last_t = 0
    for t, _, msg in evs:
        gtr.append(msg.copy(time=t - last_t))
        last_t = t
    gtr.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(gtr)

    p = tmp_path / "hopo_solo.mid"
    mid.save(str(p))

    prev = extract_chart_for_preview(p)
    exp = prev["guitar"]["difficulties"]["expert"]
    easy = prev["guitar"]["difficulties"]["easy"]
    solos = prev["guitar"]["solos"]

    assert len(solos) == 1
    assert abs(solos[0]["t"] - 0.0) < 0.01 and abs(solos[0]["e"] - 1.0) < 0.02
    assert [n["hopo"] for n in exp] == [False, True, False, True]
    assert all(n["hopo"] is False for n in easy)



