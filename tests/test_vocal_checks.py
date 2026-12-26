"""Word check, line-by-line merging of alignments, and fair scoring of quiet endings."""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Tuple

import mido
import numpy as np
import soundfile as sf

from scripts.vocal_audit import _notes_to_words, audit_vocal_alignment, extract_vocal_midi_events
from scripts.vocal_merge import merge_vocals
from scripts.vocal_words import chunk_words, judge_lines

LINES = [f"{a}one {a}two {a}three {a}four" for a in ("ba", "ke", "do", "mi", "pu", "ra", "so", "ti")]
SUNG = [(4.0 + 5 * i, line) for i, line in enumerate(LINES)]


def _scorer(noise: float = 0.3):
    """Stands in for Whisper: likes the line really sung at that moment; some lines are easier everywhere."""
    rng = np.random.default_rng(5)
    ease = {line: rng.normal(0, 1.5) for line in LINES + ["la la la la"]}

    def score(texts: Sequence[str], start: float, end: float) -> np.ndarray:
        mid = 0.5 * (start + end)
        real = next((ln for t, ln in SUNG if t - 0.5 <= mid <= t + 3.5), "")
        return np.array([-6.0 + ease.get(t, 0.0) + 3.0 * (t == real) + rng.normal(0, noise) for t in texts])

    return score


def _write(path: Path, layout: Sequence[Tuple[float, str]]) -> Path:
    """120 BPM vocal MIDI: four half-second words per line, wrapped in a phrase marker."""
    ev: List[Tuple[int, int, object]] = []
    for start, line in layout:
        a = int(start * 960)
        ev.append((a, 1, mido.Message("note_on", note=105, velocity=100)))
        for k, w in enumerate(line.split()):
            s = a + 480 * k
            ev += [(s, 2, mido.MetaMessage("lyrics", text=w)), (s, 3, mido.Message("note_on", note=60 + k, velocity=100))]
            ev.append((s + 460, 0, mido.Message("note_off", note=60 + k)))
        ev.append((a + 480 * 4, 1, mido.Message("note_off", note=105)))
    track, last = mido.MidiTrack([mido.MetaMessage("track_name", name="PART VOCALS")]), 0
    for tick, _, msg in sorted(ev, key=lambda e: e[:2]):
        track.append(msg.copy(time=tick - last))
        last = tick
    mid = mido.MidiFile(type=1, ticks_per_beat=480)
    mid.tracks += [mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=500000)]), track]
    mid.save(str(path))
    return path


def _judge(path: Path) -> dict:
    words = judge_lines(chunk_words(_notes_to_words(extract_vocal_midi_events(path)[0])), _scorer())
    return {"words": words, "audit": {"phrases": [], "uncovered_spans": []}}


def _swapped(i: int, j: int) -> List[Tuple[float, str]]:
    out = list(SUNG)
    out[i], out[j] = (SUNG[i][0], SUNG[j][1]), (SUNG[j][0], SUNG[i][1])
    return out


def test_word_check_finds_swapped_lines_only(tmp_path: Path) -> None:
    good = _judge(_write(tmp_path / "good.mid", SUNG))["words"]
    assert len(good) == len(SUNG) and not [w for w in good if w["verdict"] == "wrong"]
    assert sum(w["verdict"] == "right" for w in good) >= 6
    bad = _judge(_write(tmp_path / "bad.mid", _swapped(2, 5)))["words"]
    assert [round(w["start_sec"]) for w in bad if w["verdict"] == "wrong"] == [14, 29]


def test_nonsense_syllables_are_never_called_right_or_wrong() -> None:
    chunks = [(line, t, t + 2.0) for t, line in SUNG] + [("la la la la", 50.0, 52.0)]
    assert judge_lines(chunks, _scorer())[-1]["verdict"] == "unsure"


def test_merging_two_passes_keeps_the_right_lines_of_both(tmp_path: Path) -> None:
    a, b = _write(tmp_path / "a.mid", _swapped(0, 1)), _write(tmp_path / "b.mid", _swapped(5, 6))
    out = tmp_path / "out.mid"
    assert merge_vocals(a, _judge(a), b, _judge(b), out) == 2
    want, got = (extract_vocal_midi_events(p) for p in (_write(tmp_path / "want.mid", SUNG), out))
    assert got == want
    # Nothing to gain from a version with more mistakes
    assert merge_vocals(out, _judge(out), b, _judge(b), tmp_path / "again.mid") == 0
    assert extract_vocal_midi_events(tmp_path / "again.mid") == want


def test_quiet_fade_out_is_fine_but_echo_and_silence_are_not(tmp_path: Path) -> None:
    sr = 22050
    t = np.arange(50 * sr) / sr
    y = np.random.default_rng(0).normal(0, 0.0002, len(t))
    for start, _ in SUNG:
        for k in range(4):
            at = (t >= start + k * 0.5) & (t < start + k * 0.5 + 0.44)
            y[at] += 0.3 * np.sin(2 * np.pi * (262 + 40 * k) * t[at])
    fade = 10 ** np.interp(t, [0, 18, 42], [0, 0, -1.4])  # an even fade of 28 dB
    sf.write(tmp_path / "vocals.wav", y * fade, sr, subtype="PCM_16")
    audit = audit_vocal_alignment(_write(tmp_path / "ok.mid", SUNG), tmp_path / "vocals.wav")
    assert audit["off_phrases"] == 0, [(p["start_sec"], p["sync_score"], p["issues"]) for p in audit["phrases"]]
    # One line charted into the pause after a loud line must still be reported
    moved = [(6.4, LINES[0])] + SUNG[1:]
    audit = audit_vocal_alignment(_write(tmp_path / "bad.mid", moved), tmp_path / "vocals.wav")
    assert audit["phrases"][0]["status"] == "OFF"


def test_assess_vocals_caps_verdict_when_localized_off_phrases_exist(tmp_path: Path, monkeypatch) -> None:
    """A song with 90/100 overall sync but 4 OFF phrases in the outro must not be rated 'good'."""
    from scripts import chart_quality

    wav = tmp_path / "vocals.wav"
    sf.write(wav, np.zeros(22050, dtype=np.float32), 22050)
    midi = _write(tmp_path / "vocals.mid", SUNG[:2])

    fake_audit = {
        "overall_sync_score": 90,
        "verdict": "NEEDS RESYNC",
        "off_phrases": 4,
        "uncovered_spans": [],
        "phrases": [
            {"start_sec": 184.4, "status": "OFF"},
            {"start_sec": 211.9, "status": "OFF"},
            {"start_sec": 215.2, "status": "OFF"},
            {"start_sec": 218.3, "status": "OFF"},
        ],
    }
    monkeypatch.setattr(chart_quality, "audit_vocal_alignment", lambda *a, **k: fake_audit)
    got = chart_quality.assess_vocals(midi, tmp_path)
    assert got["score"] == 90
    assert got["off_lines"] == 4
    assert got["verdict"] == "fair"
