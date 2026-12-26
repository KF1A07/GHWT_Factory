"""Tests for pitch-correlated stepping chord voicings, single-note correlation,
Dmmaj7 parsing, and meter-aware / bass-aware recurring pattern lock (3/4 & 4/4).
"""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np

from scripts.common import TempoGrid

intake_mod = importlib.import_module("scripts.00_intake")
inst_mod = importlib.import_module("scripts.02_chart_instruments")


def _grip_height(grip: tuple[int, int]) -> float:
    return 0.5 * (grip[0] + grip[1])


def test_intake_parses_dmmaj7_and_slash_extensions() -> None:
    chords_txt = "[Intro]\nDm Dmmaj7 Dm7 Dm6 Gm6 A7\n"
    _, sections, _, chords = intake_mod.parse_chords_and_lyrics(chords_txt, None)
    syms = [c.symbol for c in chords]
    assert "Dmmaj7" in syms
    assert syms == ["Dm", "Dmmaj7", "Dm7", "Dm6", "Gm6", "A7"]
    assert sections and sections[0].midi_name == "intro"


def test_descending_chromatic_chord_steps_move_monotonically_down_and_recur() -> None:
    """Classic Time-in-a-Bottle descending line (D3->C#3->C3->B2->Bb2->A2) must step DOWN,
    never wrap upward, and recur with the exact same grips when repeated."""
    # Two full passes of the 6-chord descending staircase (each chord lasts 1.4s = 3/4 bar)
    prog = [
        (50.0, 2, "min"),   # Dm (D3)
        (49.0, 2, "min"),   # Dm(maj7)/C# (C#3)
        (48.0, 2, "min"),   # Dm7/C (C3)
        (47.0, 2, "min"),   # Dm6/B (B2)
        (46.0, 7, "min"),   # Gm6/Bb (Bb2)
        (45.0, 9, "maj"),   # A7 (A2)
    ]
    events = []
    t = 0.0
    tick = 0
    for _pass in range(2):
        for bm, rpc, qual in prog:
            events.append((tick, t, bm, rpc, qual))
            t += 1.4
            tick += 1440
        t += 4.5  # phrase gap before verse repeats
        tick += 4800

    grips, canon_map = inst_mod.assign_correlated_chord_grips(events)
    assert len(grips) == 12
    assert canon_map
    # Zero illegal G+O stretches
    assert all(g != (0, 4) for g in grips)

    pass1 = grips[:6]
    pass2 = grips[6:]
    heights1 = [_grip_height(g) for g in pass1]
    # Strictly non-increasing across the entire 6-step descent, with >= 4 genuine downward steps!
    for i in range(5):
        assert heights1[i + 1] <= heights1[i], f"Chord jumped UP during descending line: {pass1}"
    assert len(set(pass1)) >= 5, f"Expected distinct descending grips across 6 steps, got {pass1}"
    # Recurring progression produces the EXACT same grip sequence!
    assert pass2 == pass1


def test_ascending_chord_steps_move_monotonically_up() -> None:
    prog = [
        (40.0, 4, "min"),  # E2
        (42.0, 6, "min"),  # F#2
        (43.0, 7, "maj"),  # G2
        (45.0, 9, "maj"),  # A2
        (47.0, 11, "min"), # B2
    ]
    events = [(i * 960, i * 1.0, bm, rpc, qual) for i, (bm, rpc, qual) in enumerate(prog)]
    grips, _ = inst_mod.assign_correlated_chord_grips(events)
    heights = [_grip_height(g) for g in grips]
    for i in range(len(heights) - 1):
        assert heights[i + 1] >= heights[i], f"Chord dropped during ascending line: {grips}"
    assert len(set(grips)) >= 4


def test_correlate_single_lanes_moves_arpeggios_with_stepping_chords() -> None:
    raw_lanes = [1, 1, 1, 1]
    pitches = [50.0, 49.0, 48.0, 45.0]
    bass = [50.0, 49.0, 48.0, 45.0]
    grips = [(3, 4), (2, 3), (1, 3), (0, 1)]
    corr = inst_mod.correlate_single_lanes_with_chords(raw_lanes, pitches, bass, grips)
    assert corr == [3, 2, 1, 0]


def test_pattern_lock_detects_3_4_meter_and_separates_distinct_bass_steps() -> None:
    """In 3/4 time:
    - Beats 0..5 = [D3, D3, D3, C#3, C#3, C#3] (6 beats, 2 bars of 3/4)
    - Beats 6..11 = [B2, B2, B2, A2, A2, A2] (same upper Dm chroma, DIFFERENT bass!)
    - Beats 12..17 = exact repeat of Beats 0..5 (D3, C#3)
    Pattern lock must NOT overwrite Beats 6..11 with Beats 0..5,
    and MUST lock Beats 12..17 to Beats 0..5!
    """
    tpb = 480
    bpm = 120.0  # 0.5s per beat
    sr = 22050
    hop = 512
    fps = sr / hop
    n_beats = 24
    dur_sec = n_beats * 0.5
    n_frames = int(dur_sec * fps) + 4

    grid = TempoGrid({"global_bpm": bpm, "duration_sec": dur_sec}, tpb=tpb)
    chroma = np.zeros((12, n_frames), dtype=np.float32)
    low_chroma = np.zeros((12, n_frames), dtype=np.float32)
    rms_times = np.arange(n_frames, dtype=np.float64) / fps
    rms_env = np.full(n_frames, 0.15, dtype=np.float64)

    # Constant upper Dm triad (D=2, F=5, A=9) across the whole song
    chroma[2, :] = 1.0
    chroma[5, :] = 0.85
    chroma[9, :] = 0.85

    # Repeating 12-beat (4x 3/4-bar) bass pattern: D(2), C#(1), B(11), A(9) repeated twice!
    bass_seq = [2, 2, 2, 1, 1, 1, 11, 11, 11, 9, 9, 9] * 2
    for bt, pc in enumerate(bass_seq):
        f0 = int(bt * 0.5 * fps)
        f1 = min(n_frames, int((bt + 1) * 0.5 * fps))
        low_chroma[pc, f0:f1] = 1.0

    NE = inst_mod.NoteEvent
    notes = []
    # Beats 0..5: canonical high frets [99, 100] (B+O) & [98, 99] (Y+B)
    for bt in range(0, 3):
        notes.extend([NE(bt * tpb, bt * tpb + 240, 99), NE(bt * tpb, bt * tpb + 240, 100)])
    for bt in range(3, 6):
        notes.extend([NE(bt * tpb, bt * tpb + 240, 98), NE(bt * tpb, bt * tpb + 240, 99)])
    # Beats 6..11: lower frets [96, 97] (G+R) — different bass, MUST NOT be overwritten!
    for bt in range(6, 12):
        notes.extend([NE(bt * tpb, bt * tpb + 240, 96), NE(bt * tpb, bt * tpb + 240, 97)])
    # Beats 12..17: repeat of D3 & C#3 with noisy wrong frets [96] — MUST lock back to Beats 0..5!
    for bt in range(12, 18):
        notes.append(NE(bt * tpb, bt * tpb + 240, 96))
    for bt in range(18, 24):
        notes.extend([NE(bt * tpb, bt * tpb + 240, 96), NE(bt * tpb, bt * tpb + 240, 97)])

    rebuilt, locked = inst_mod.enforce_structural_pattern_consistency(
        notes, chroma, rms_env, rms_times, grid, sr=sr, hop_length=hop, sim_threshold=0.82, low_chroma=low_chroma
    )
    assert locked >= 1

    by_bt: dict[int, list[int]] = {}
    for n in rebuilt:
        by_bt.setdefault(n.start_tick // tpb, []).append(n.pitch)

    # Beats 6..11 preserved their lower [96, 97] grip (NOT overwritten by Beats 0..5!)
    assert sorted(by_bt[6]) == [96, 97]
    # Beats 12..14 locked identically to Beats 0..2 ([99, 100])!
    assert sorted(by_bt[12]) == [99, 100]
    assert sorted(by_bt[15]) == [98, 99]
