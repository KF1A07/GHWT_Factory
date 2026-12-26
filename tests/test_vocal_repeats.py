"""Tests for repeat-structure vocal alignment: repeated lyrics must sit where the audio repeats."""

from __future__ import annotations

import importlib
from typing import Dict, List, Tuple

import numpy as np

from scripts.vocal_repeats import RepeatFeatures, find_repeat_mismatches, repair_repeated_lines

TimedWord = importlib.import_module("scripts.03_chart_vocals").TimedWord

SR = 22050
WORD_SEC = 0.5
LINES = {
    "a": "i cannot vanish you will not".split(),
    "b": "try to get through it all".split(),
    "c": "why would they ever do it".split(),
}


def _sing(name: str) -> np.ndarray:
    """A distinct six-note melody per line, with harmonics so timbre and pitch both carry signal."""
    rng = np.random.default_rng(ord(name))
    t = np.arange(int(WORD_SEC * SR)) / SR
    notes = []
    for midi in rng.integers(52, 76, 6):
        f = 440.0 * 2 ** ((midi - 69) / 12)
        tone = sum(rng.uniform(0.1, 1.0) * np.sin(2 * np.pi * f * h * t) for h in (1, 2, 3, 4))
        notes.append(0.15 * tone * np.exp(-3 * t))
    return np.concatenate(notes)


def _song(layout: List[Tuple[float, str]], duration: float) -> np.ndarray:
    y = np.random.default_rng(0).normal(0, 0.002, int(duration * SR))
    for start, name in layout:
        clip = _sing(name)
        i = int(start * SR)
        y[i : i + len(clip)] += clip
    return y.astype(np.float32)


def _words(layout: List[Tuple[float, str]]) -> List[object]:
    return [
        TimedWord(text=w, start_sec=start + k * WORD_SEC, end_sec=start + (k + 1) * WORD_SEC, line_index=i)
        for i, (start, name) in enumerate(layout)
        for k, w in enumerate(LINES[name])
    ]


def _line_starts(words: List[object]) -> Dict[int, float]:
    out: Dict[int, float] = {}
    for w in words:
        out.setdefault(w.line_index, w.start_sec)
    return out


SUNG = [(2.0, "a"), (5.5, "b"), (9.0, "c"), (22.0, "a"), (25.5, "b"), (29.0, "c"), (42.0, "a"), (45.5, "b"), (49.0, "c")]


def test_correct_timing_is_left_alone() -> None:
    features = RepeatFeatures(_song(SUNG, 56.0), SR)
    words = _words(SUNG)
    fixed, changes = repair_repeated_lines(list(words), features)
    assert changes == []
    assert [w.start_sec for w in fixed] == [w.start_sec for w in words]
    assert find_repeat_mismatches([(w.text, w.start_sec, w.end_sec) for w in words], features) == []


def test_one_drifted_copy_is_flagged_and_moved_back() -> None:
    features = RepeatFeatures(_song(SUNG, 56.0), SR)
    charted = list(SUNG)
    charted[7] = (47.5, "b")
    charted[8] = (51.0, "c")
    words = _words(charted)
    issues = find_repeat_mismatches([(w.text, w.start_sec, w.end_sec) for w in words], features)
    assert issues and all(i["start_sec"] > 40 and not i["ambiguous"] for i in issues)
    fixed, _ = repair_repeated_lines(words, features)
    starts = _line_starts(fixed)
    assert abs(starts[7] - 45.5) < 0.1 and abs(starts[8] - 49.0) < 0.1


def test_line_far_outside_search_radius_does_not_outvote_correct_copies() -> None:
    features = RepeatFeatures(_song(SUNG, 56.0), SR)
    charted = list(SUNG)
    charted[5] = (38.5, "c")  # really sung at 29.0
    fixed, _ = repair_repeated_lines(_words(charted), features)
    starts = _line_starts(fixed)
    assert abs(starts[5] - 29.0) < 0.1
    assert abs(starts[2] - 9.0) < 0.1 and abs(starts[8] - 49.0) < 0.1


def test_line_sung_but_missing_from_lyrics_is_restored() -> None:
    features = RepeatFeatures(_song(SUNG, 56.0), SR)
    fixed, changes = repair_repeated_lines(_words([ln for ln in SUNG if ln != (42.0, "a")]), features)
    inserted = [c for c in changes if c["kind"] == "inserted"]
    assert len(inserted) == 1 and abs(inserted[0]["time_sec"] - 42.0) < 0.1
    assert [w.text for w in fixed if 41.5 < w.start_sec < 45.2] == LINES["a"]


def test_two_way_tie_uses_pooled_alignment() -> None:
    sung = [(2.0, "a"), (5.5, "b"), (22.0, "a"), (25.5, "b")]
    features = RepeatFeatures(_song(sung, 32.0), SR)
    charted = [(2.0, "a"), (7.0, "b"), (22.0, "a"), (25.5, "b")]

    def align(words: List[object], t0: float, t1: float) -> List[object]:
        base = 0.0 if t0 < 15 else 20.0
        return [
            TimedWord(text=w.text, start_sec=base + 2.0 + (k // 6) * 3.5 + (k % 6) * WORD_SEC, end_sec=base + 2.5 + (k // 6) * 3.5 + (k % 6) * WORD_SEC)
            for k, w in enumerate(words)
        ]

    fixed, _ = repair_repeated_lines(_words(charted), features, align=align)
    starts = _line_starts(fixed)
    assert abs(starts[1] - 5.5) < 0.1 and abs(starts[3] - 25.5) < 0.1


def test_consecutive_repeats_with_timbre_variation_do_not_collide_or_sandwich() -> None:
    """Reproduces Come A Little Closer's outro: back-to-back copies of the same line where one copy is
    sung differently (so similarity < MIN_REPEAT_SIM) must NEVER be dragged onto its neighbour's slot."""
    # Chorus copy at 4.0s, then three back-to-back outro copies at 20.0s, 26.5s, 33.0s
    layout = [(4.0, "a"), (14.0, "b"), (20.0, "a"), (26.5, "a"), (33.0, "a")]
    y = _song(layout, 42.0)
    # Replace the first outro copy at 20.0s with a completely different melody/timbre (like a soft/different vocal take)
    clip_alt = _sing("c")
    i0 = int(20.0 * SR)
    y[i0 : i0 + len(clip_alt)] = clip_alt
    features = RepeatFeatures(y, SR)

    words = _words(layout)
    fixed, changes = repair_repeated_lines(list(words), features)
    starts = _line_starts(fixed)
    # Copy at 20.0s must stay at ~20.0s, NOT jump +6.5s onto 26.5s and sandwich copy 3!
    assert abs(starts[2] - 20.0) < 0.25, f"Copy 2 jumped to {starts[2]} (changes={changes})"
    assert abs(starts[3] - 26.5) < 0.25, f"Copy 3 crushed/moved to {starts[3]} (changes={changes})"
    assert abs(starts[4] - 33.0) < 0.25
    # Verify no line was crushed into a tiny duration
    for line_idx in (2, 3, 4):
        ln = [w for w in fixed if w.line_index == line_idx]
        assert ln[-1].end_sec - ln[0].start_sec >= 2.0


def test_tightly_spaced_consecutive_repeats_do_not_cross_match() -> None:
    """Back-to-back repeats closer than SEARCH_RADIUS_SEC (4.5s) must not match their sibling."""
    layout = [(2.0, "a"), (5.8, "a"), (9.6, "a"), (13.4, "a")]
    features = RepeatFeatures(_song(layout, 20.0), SR)
    words = _words(layout)
    issues = find_repeat_mismatches([(w.text, w.start_sec, w.end_sec) for w in words], features)
    assert issues == []
    fixed, changes = repair_repeated_lines(list(words), features)
    assert changes == []
    starts = _line_starts(fixed)
    for idx, (expected_t, _) in enumerate(layout):
        assert abs(starts[idx] - expected_t) < 0.1
