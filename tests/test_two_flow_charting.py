"""Synthetic tests for the two-flow Guitar & Bass charting pipeline.

Flow 1 (Length First): dot vs sustain segmentation & false mid-sustain re-trigger suppression.
Flow 2 (High / Low Second): pick-attack-free steady-body pitch tracking, octave-flip immunity,
pad immunity, fret-lane contour mapping, and difficulty reduction propagation.
"""

from __future__ import annotations

import importlib
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import librosa
import mido
import numpy as np
import soundfile as sf

from scripts.common import SongBlueprint, SongMeta, TempoGrid
from scripts.sustain_tracker import SegmentedNote, SustainTracker, segment_note_durations
from scripts.validate_midi import validate_midi_file

inst_mod = importlib.import_module("scripts.02_chart_instruments")

SR = 22050
HOP = 512
FPS = SR / HOP


def _tone(
    midi: float,
    dur_sec: float,
    sr: int = SR,
    *,
    amp: float = 0.25,
    h2: float = 0.45,
    h3: float = 0.20,
    pick_noise: float = 0.0,
    vibrato_hz: float = 0.0,
    decay: float = 0.0,
) -> np.ndarray:
    n = max(1, int(round(dur_sec * sr)))
    t = np.arange(n, dtype=np.float64) / sr
    f = float(librosa.midi_to_hz(midi))
    phase = 2.0 * np.pi * f * t
    if vibrato_hz > 0.0:
        phase += 0.25 * np.sin(2.0 * np.pi * vibrato_hz * t)
    sig = np.sin(phase) + h2 * np.sin(2.0 * phase) + h3 * np.sin(3.0 * phase)
    env = np.minimum(1.0, t / 0.006) * np.minimum(1.0, (dur_sec - t) / 0.025)
    if decay > 0.0:
        env *= np.exp(-decay * t)
    out = amp * sig * np.maximum(0.0, env)
    if pick_noise > 0.0:
        # Inject bright pick-scrape noise + high harmonic burst in the first 22 ms
        n_pick = min(n, int(0.022 * sr))
        rng = np.random.default_rng(int(midi * 100))
        tp = t[:n_pick]
        scrape = rng.normal(0.0, 1.0, n_pick) + 1.4 * np.sin(2.0 * np.pi * (f * 3.7) * tp)
        out[:n_pick] += pick_noise * scrape * np.exp(-tp / 0.008)
    return out.astype(np.float32)


def _add_at(buf: np.ndarray, t_sec: float, clip: np.ndarray, sr: int = SR) -> None:
    i = int(round(t_sec * sr))
    if 0 <= i < len(buf):
        end = min(len(buf), i + len(clip))
        buf[i:end] += clip[: end - i]


def _cqt_and_envelopes(y: np.ndarray, fmin_note: str, n_bins: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    fmin = float(librosa.note_to_hz(fmin_note))
    cqt_mag = np.abs(librosa.cqt(y=y, sr=SR, hop_length=HOP, fmin=fmin, n_bins=n_bins, bins_per_octave=12)).astype(np.float32)
    base_midi = float(librosa.hz_to_midi(fmin))
    chroma = np.zeros((12, cqt_mag.shape[1]), dtype=np.float32)
    for b in range(n_bins):
        chroma[int(round(base_midi + b)) % 12] += cqt_mag[b]
    chroma = np.divide(chroma, np.maximum(np.max(chroma, axis=0, keepdims=True), 1e-6))
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=HOP, center=True)[0].astype(np.float64)
    att = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP).astype(np.float64)
    return cqt_mag, chroma, rms, att


def test_flow1_classifies_dots_vs_sustains_under_constant_pad() -> None:
    dur = 12.0
    t = np.arange(int(dur * SR), dtype=np.float64) / SR
    y = np.random.default_rng(10).normal(0.0, 0.0005, len(t)).astype(np.float32)
    # Constant loud synth pad underneath the entire track
    for pad_m in (45, 52, 57):
        y += (0.07 * np.sin(2.0 * np.pi * librosa.midi_to_hz(pad_m) * t)).astype(np.float32)

    # 120 BPM (0.5s/beat): mix of short dots (0.16s) and held sustains (1.5s, 2.0s)
    spec = [
        (1.0, 64, 1.5, "sustain"),  # beat 2, 3 beats held
        (3.5, 67, 0.16, "dot"),     # beat 7, short tap
        (4.5, 69, 0.16, "dot"),     # beat 9, short tap
        (5.5, 71, 2.0, "sustain"),  # beat 11, 4 beats held
        (9.0, 64, 0.16, "dot"),     # beat 18, short tap
    ]
    for start, midi, length, _ in spec:
        _add_at(y, start, _tone(midi, length, amp=0.22))

    grid = TempoGrid({"global_bpm": 120.0, "duration_sec": dur}, tpb=480)
    cqt_mag, chroma, rms, att = _cqt_and_envelopes(y, "E2", 60)
    tracker = SustainTracker(cqt_mag, FPS)
    starts = [s[0] for s in spec]
    q_ticks = [grid.quantize_tick(grid.sec_to_tick(s), 16) for s in starts]

    segs = segment_note_durations(starts, q_ticks, tracker, chroma, rms, att, grid, is_bass=False)
    assert len(segs) == len(spec)
    for seg, (_, _, length, expected_kind) in zip(segs, spec):
        assert seg.kind == expected_kind, (seg, expected_kind)
        if expected_kind == "dot":
            assert (seg.end_tick - seg.start_tick) <= 110
        else:
            expected_ticks = int(round(length * 2.0 * 480))
            assert abs((seg.end_tick - seg.start_tick) - expected_ticks) <= 240


def test_flow1_suppresses_mid_sustain_retriggers_but_keeps_replucks_and_legato() -> None:
    dur = 10.0
    y = np.random.default_rng(11).normal(0.0, 0.0004, int(dur * SR)).astype(np.float32)

    # 1. Held note with vibrato from 1.0s to 3.2s (should NOT split on false mid-sustain triggers at 1.6s, 2.2s!)
    _add_at(y, 1.0, _tone(40, 2.2, amp=0.30, vibrato_hz=5.0))
    # 2. Four crisp repeated plucks on the SAME pitch E2 at 4.0s, 4.5s, 5.0s, 5.5s (ALL 4 must survive!)
    for t_p in (4.0, 4.5, 5.0, 5.5):
        _add_at(y, t_p, _tone(40, 0.24, amp=0.30, decay=5.0))
    # 3. Pure legato pitch change (constant amplitude, zero silence gap): A2 (6.5s) -> C3 (7.25s) -> E3 (8.0s)
    legato_notes = [(6.5, 45, 0.75), (7.25, 48, 0.75), (8.0, 52, 0.75)]
    for t_l, m_l, d_l in legato_notes:
        _add_at(y, t_l, _tone(m_l, d_l, amp=0.25))

    grid = TempoGrid({"global_bpm": 120.0, "duration_sec": dur}, tpb=480)
    cqt_mag, chroma, rms, att = _cqt_and_envelopes(y, "E1", 40)
    tracker = SustainTracker(cqt_mag, FPS)

    # Inject two bogus mid-sustain candidate triggers at 1.6s and 2.25s alongside the true onsets
    raw_starts = [1.0, 1.6, 2.25, 4.0, 4.5, 5.0, 5.5, 6.5, 7.25, 8.0]
    q_ticks = [grid.quantize_tick(grid.sec_to_tick(t), 16) for t in raw_starts]

    segs = segment_note_durations(raw_starts, q_ticks, tracker, chroma, rms, att, grid, is_bass=True)
    kept_starts = [round(s.start_sec, 2) for s in segs]

    # False triggers at 1.6s and 2.25s suppressed -> first note rings cleanly as a sustain!
    assert 1.6 not in kept_starts and 2.25 not in kept_starts
    assert segs[0].is_sustain is True
    assert (segs[0].end_tick - segs[0].start_tick) >= 1440  # >= 3 beats sustained!
    # All 4 repeated plucks preserved
    for t_p in (4.0, 4.5, 5.0, 5.5):
        assert any(abs(s.start_sec - t_p) < 0.05 for s in segs), f"Dropped real re-pluck at {t_p}: {kept_starts}"
    # All 3 legato pitch changes preserved
    for t_l in (6.5, 7.25, 8.0):
        assert any(abs(s.start_sec - t_l) < 0.05 for s in segs), f"Dropped legato change at {t_l}: {kept_starts}"


def test_flow2_skips_pick_attack_noise_and_maps_high_low_contour() -> None:
    dur = 8.0
    y = np.random.default_rng(12).normal(0.0, 0.0004, int(dur * SR)).astype(np.float32)
    # Ascending then descending riff with heavy pick-scrape transient noise in first 22 ms
    riff = [
        (0.5, 52, 0.40, "dot"),     # E3
        (1.0, 55, 0.40, "dot"),     # G3
        (1.5, 57, 0.40, "dot"),     # A3
        (2.0, 59, 0.40, "dot"),     # B3
        (2.5, 62, 1.20, "sustain"), # D4 (held peak!)
        (4.0, 57, 0.40, "dot"),     # A3
        (4.5, 52, 1.20, "sustain"), # E3 (held return!)
    ]
    segments: List[SegmentedNote] = []
    for t0, midi, d, kind in riff:
        _add_at(y, t0, _tone(midi, d, amp=0.22, pick_noise=0.55))
        tk0 = int(round(t0 * 2.0 * 480))
        tk1 = tk0 + (int(round(d * 2.0 * 480)) if kind == "sustain" else 110)
        segments.append(SegmentedNote(t0, t0 + d, tk0, tk1, kind, ring_sec=d))

    cqt_mag, _, _, _ = _cqt_and_envelopes(y, "E2", 60)
    pitches, _ = inst_mod.estimate_steady_body_pitches(segments, cqt_mag, base_midi=40.0, sr=SR, hop_length=HOP, is_bass=False)

    expected = [r[1] for r in riff]
    for got, exp in zip(pitches, expected):
        assert abs(got - exp) <= 1.0, f"Expected MIDI {exp}, got {got} (all={pitches})"

    lanes = inst_mod.map_pitches_to_5_frets(pitches, [s.start_sec for s in segments])
    # Ascending E3->G3->A3->B3->D4 moves strictly upward across the neck
    assert lanes[0] < lanes[1] < lanes[2] < lanes[3] <= lanes[4]
    # Descending D4->A3->E3 moves strictly downward
    assert lanes[5] < lanes[4] and lanes[6] < lanes[5]


def test_flow2_ignores_louder_background_pad_and_bass_second_harmonic() -> None:
    dur = 8.0
    t = np.arange(int(dur * SR), dtype=np.float64) / SR

    # Part A: Guitar melody over louder low pad (A2=45, E3=52)
    y_gtr = (
        0.14 * np.sin(2.0 * np.pi * librosa.midi_to_hz(45) * t)
        + 0.14 * np.sin(2.0 * np.pi * librosa.midi_to_hz(52) * t)
    ).astype(np.float32)
    mel = [(1.0, 64), (2.0, 67), (3.0, 69), (4.0, 71)]
    segs_g = []
    for t0, m in mel:
        _add_at(y_gtr, t0, _tone(m, 0.7, amp=0.16))
        segs_g.append(SegmentedNote(t0, t0 + 0.7, int(t0 * 960), int((t0 + 0.6) * 960), "sustain", ring_sec=0.7))
    cqt_g, _, _, _ = _cqt_and_envelopes(y_gtr, "E2", 60)
    got_g, _ = inst_mod.estimate_steady_body_pitches(segs_g, cqt_g, base_midi=40.0, sr=SR, hop_length=HOP, is_bass=False)
    for g, (_, exp) in zip(got_g, mel):
        assert abs(g - exp) <= 1.0, f"Pad hijacked guitar pitch: got {got_g}, expected {[m for _, m in mel]}"

    # Part B: Bassline with dominant 2nd harmonic (1.15x fundamental) must NOT flip up an octave!
    y_bas = np.random.default_rng(13).normal(0.0, 0.0003, len(t)).astype(np.float32)
    bline = [(1.0, 28), (2.0, 31), (3.0, 33), (4.0, 35), (5.0, 31), (6.0, 28)]
    segs_b = []
    for t0, m in bline:
        _add_at(y_bas, t0, _tone(m, 0.65, amp=0.25, h2=1.15, h3=0.35))
        segs_b.append(SegmentedNote(t0, t0 + 0.65, int(t0 * 960), int((t0 + 0.5) * 960), "sustain", ring_sec=0.65))
    cqt_b, _, _, _ = _cqt_and_envelopes(y_bas, "E1", 40)
    got_b, _ = inst_mod.estimate_steady_body_pitches(segs_b, cqt_b, base_midi=28.0, sr=SR, hop_length=HOP, is_bass=True)
    for g, (_, exp) in zip(got_b, bline):
        assert abs(g - exp) <= 1.0, f"Bass octave flip: got {got_b}, expected {[m for _, m in bline]}"


def test_two_flow_end_to_end_guitar_bass_and_difficulty_reduction(tmp_path: Path) -> None:
    """Full end-to-end Stage 02 test: dots + held sustains + ascending/descending riffs + bassline."""
    sr = 44100
    bpm = 120.0
    beat = 0.5
    dur = 16.0
    n = int(dur * sr)
    rng = np.random.default_rng(77)

    guitar = rng.normal(0.0, 0.0003, n).astype(np.float32)
    bass = rng.normal(0.0, 0.0003, n).astype(np.float32)
    drums = rng.normal(0.0, 0.0003, n).astype(np.float32)
    other = rng.normal(0.0, 0.0002, n).astype(np.float32)

    # Bar 0 (0..2s): long held Em power chord (1.6s sustain)
    for m in (40, 47, 52):
        _add_at(guitar, 0.5, _tone(m, 1.5, sr=sr, amp=0.14), sr=sr)
    _add_at(bass, 0.5, _tone(28, 1.5, sr=sr, amp=0.30, h2=0.8), sr=sr)

    # Bar 1-2 (2.5..6.0s): ascending short dots (staccato riff)
    for idx, m in enumerate((52, 55, 57, 59, 62, 64, 67)):
        _add_at(guitar, 2.5 + idx * 0.5, _tone(m, 0.16, sr=sr, amp=0.24, pick_noise=0.25), sr=sr)
        _add_at(bass, 2.5 + idx * 0.5, _tone(28 + (idx % 4) * 2, 0.16, sr=sr, amp=0.28), sr=sr)

    # Bar 3 (6.5..8.5s): held G chord sustain (1.6s)
    for m in (43, 50, 55):
        _add_at(guitar, 6.5, _tone(m, 1.6, sr=sr, amp=0.14), sr=sr)
    _add_at(bass, 6.5, _tone(31, 1.6, sr=sr, amp=0.30, h2=0.8), sr=sr)

    # Bar 4-6 (8.5..14.0s): descending riff + final sustained E
    for idx, m in enumerate((67, 64, 62, 59, 57, 55)):
        _add_at(guitar, 8.5 + idx * 0.5, _tone(m, 0.18, sr=sr, amp=0.24), sr=sr)
        _add_at(bass, 8.5 + idx * 0.5, _tone(35 - idx, 0.18, sr=sr, amp=0.28), sr=sr)
    _add_at(guitar, 12.0, _tone(52, 2.0, sr=sr, amp=0.24), sr=sr)
    _add_at(bass, 12.0, _tone(28, 2.0, sr=sr, amp=0.30), sr=sr)

    # Simple steady kick/snare for tempo anchor
    for b in range(int(dur / beat)):
        t_b = b * beat
        tk = np.arange(3000) / sr
        hit = (0.35 * np.sin(2 * np.pi * 60 * tk) * np.exp(-15 * tk)).astype(np.float32)
        _add_at(drums, t_b, hit, sr=sr)

    song = (0.45 * guitar + 0.35 * bass + 0.25 * drums).astype(np.float32)
    stems = tmp_path / "stems"
    stems.mkdir()
    for name, wav in (("guitar", guitar), ("bass", bass), ("drums", drums), ("other", other), ("song", song)):
        sf.write(stems / f"{name}.wav", wav, sr, subtype="PCM_16")

    tempo_meta: Dict[str, object] = {
        "global_bpm": bpm,
        "duration_sec": dur,
        "beat_times": [i * beat for i in range(int(dur / beat) + 1)],
        "tempo_changes": [{"tick": 0, "time_sec": 0.0, "bpm": bpm}],
    }
    bp = SongBlueprint(meta=SongMeta(slug="two_flow_demo", source_audio=str(stems / "song.wav")), key="Em")
    cfg = {
        "instruments": {
            "ticks_per_beat": 480,
            "grid_subdivision": 16,
            "generate_star_power": True,
            "guitar_source": "guitar",
            "gameplay_enhancement": "balanced",
        }
    }

    tracks = inst_mod.LocalHeuristicCharter().chart(bp, stems, tempo_meta, cfg)

    # Assemble full MIDI and validate strictly against GHWT rules
    mid = mido.MidiFile(type=1, ticks_per_beat=480)
    t0 = mido.MidiTrack([
        mido.MetaMessage("track_name", name="TEMPO", time=0),
        mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0),
        mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0),
        mido.MetaMessage("end_of_track", time=0),
    ])
    ev = mido.MidiTrack([
        mido.MetaMessage("track_name", name="EVENTS", time=0),
        mido.MetaMessage("text", text="[section intro]", time=0),
        mido.MetaMessage("end_of_track", time=0),
    ])
    voc = mido.MidiTrack([
        mido.MetaMessage("track_name", name="PART VOCALS", time=0),
        mido.Message("note_on", note=105, velocity=100, time=480),
        mido.MetaMessage("lyrics", text="la", time=0),
        mido.Message("note_on", note=64, velocity=100, time=0),
        mido.Message("note_off", note=64, velocity=0, time=240),
        mido.Message("note_off", note=105, velocity=0, time=20),
        mido.MetaMessage("end_of_track", time=0),
    ])
    mid.tracks = [t0, ev, tracks["PART GUITAR"], tracks["PART BASS"], tracks["PART DRUMS"], voc]
    mid_path = tmp_path / "two_flow.mid"
    mid.save(str(mid_path))

    report = validate_midi_file(mid_path)
    assert report.valid is True and report.error_count == 0, report.findings

    def _diff_notes(track: mido.MidiTrack, lo: int, hi: int) -> Dict[int, List[Tuple[int, int]]]:
        abs_t = 0
        open_n: Dict[int, int] = {}
        out: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        for msg in track:
            abs_t += msg.time
            if msg.type == "note_on" and msg.velocity > 0 and lo <= msg.note <= hi:
                open_n[msg.note] = abs_t
            elif (msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0)) and msg.note in open_n:
                st = open_n.pop(msg.note)
                out[st].append((msg.note - lo, abs_t - st))
        return out

    # Both PART GUITAR and PART BASS must have genuine sustains (>= 360 ticks) AND crisp dots (<= 110 ticks),
    # and propagate both cleanly down Expert -> Hard -> Medium -> Easy with zero illegal stretches!
    for part_name in ("PART GUITAR", "PART BASS"):
        tr = tracks[part_name]
        exp = _diff_notes(tr, 96, 100)
        hard = _diff_notes(tr, 84, 88)
        med = _diff_notes(tr, 72, 75)
        easy = _diff_notes(tr, 60, 62)

        for label, dmap in (("expert", exp), ("hard", hard), ("medium", med), ("easy", easy)):
            durs = [max(d for _, d in hits) for hits in dmap.values()]
            assert any(d >= 360 for d in durs), f"{part_name} {label} missing sustained notes: {durs}"
            assert any(d <= 110 for d in durs), f"{part_name} {label} missing short dots: {durs}"
            # No awkward micro-tail stubs between 115 and 359 ticks
            assert all(d <= 115 or d >= 360 for d in durs), f"{part_name} {label} has micro-tail stub: {durs}"

        # Easy: strictly single notes, lanes 0..2
        assert all(len(hits) == 1 and 0 <= hits[0][0] <= 2 for hits in easy.values())
        # Medium: max 2 notes, never G+B (0+3)
        for hits in med.values():
            lanes = [l for l, _ in hits]
            assert len(lanes) <= 2 and not (0 in lanes and 3 in lanes)
        # Hard & Expert: never G+O (0+4)
        for dmap in (hard, exp):
            for hits in dmap.values():
                lanes = [l for l, _ in hits]
                assert not (0 in lanes and 4 in lanes)
