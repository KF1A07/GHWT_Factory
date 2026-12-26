"""Combine several alignments of the same song, stretch by stretch, keeping the best-supported one.

Whisper places most lines alike on every pass but trips over different ones. All versions must share one
tempo map. They are only cut where nobody sings in any of the versions compared, so no note is split.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import mido

from scripts.vocal_audit import extract_vocal_midi_events

# A swap must at least turn one wrong line into an undecided one
MIN_GAIN = 1.0


def _vocal_track(mid: mido.MidiFile) -> int:
    return next(i for i, t in enumerate(mid.tracks) if (t.name or "").strip().upper() == "PART VOCALS")


def _events(track: mido.MidiTrack) -> List[Tuple[int, mido.Message]]:
    tick, out = 0, []
    for msg in track:
        tick += msg.time
        if msg.type not in ("end_of_track", "track_name"):
            out.append((tick, msg))
    return out


def _busy_spans(events: Sequence[Tuple[int, mido.Message]]) -> List[Tuple[int, int]]:
    """Merged tick ranges covered by any note, phrase markers included."""
    open_at: Dict[int, int] = {}
    spans = []
    for tick, msg in events:
        if msg.type == "note_on" and msg.velocity > 0:
            open_at[msg.note] = tick
        elif msg.type in ("note_on", "note_off") and msg.note in open_at:
            spans.append((open_at.pop(msg.note), tick))
    merged: List[Tuple[int, int]] = []
    for a, b in sorted(spans):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return merged


def line_value(result: Dict[str, Any], start: float, end: float) -> float:
    """Evidence for the lines whose middle lies in a stretch: words that fit count up, misfits down."""
    inside = lambda x: start <= 0.5 * (x["start_sec"] + x["end_sec"]) < end  # noqa: E731
    value = sum({"right": 1.0, "wrong": -1.0}.get(w["verdict"], 0.0) for w in result["words"] if inside(w))
    value += sum({"OFF": -1.0, "DRIFT": -0.3}.get(p["status"], 0.0) for p in result["audit"]["phrases"] if inside(p))
    return value - sum(1.0 for u in result["audit"]["uncovered_spans"] if inside(u))


def merge_vocals(base: Path, base_result: Dict[str, Any], other: Path, other_result: Dict[str, Any], out: Path) -> int:
    """Write `base` with every stretch replaced where `other` fits the singing better; returns the swaps made.

    A result is `{"words": line verdicts, "audit": vocal audit}` for its file.
    """
    mid = mido.MidiFile(str(base), charset="utf-8")
    at = _vocal_track(mid)
    alt = mido.MidiFile(str(other), charset="utf-8")
    ours, theirs = _events(mid.tracks[at]), _events(alt.tracks[_vocal_track(alt)])
    spans = sorted(_busy_spans(ours) + _busy_spans(theirs))
    cuts = [0]
    reach = 0
    for a, b in spans:
        if a > reach and reach > 0:
            cuts.append((a + reach + 1) // 2)
        reach = max(reach, b)
    cuts.append(max(reach, ours[-1][0] if ours else 0, theirs[-1][0] if theirs else 0) + 1)

    seconds = _tick_clock(mid)
    counts = [[n["start_sec"] for n in extract_vocal_midi_events(p)[0]] for p in (base, other)]
    merged: List[Tuple[int, mido.Message]] = []
    swaps = 0
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        a, b = seconds(lo), seconds(hi)
        n_ours, n_theirs = (sum(a <= t < b for t in c) for c in counts)
        better = line_value(other_result, a, b) >= line_value(base_result, a, b) + MIN_GAIN
        # An empty stretch is never "better" than a doubtful line
        take = better and n_theirs >= 0.7 * n_ours
        swaps += take
        merged += [(t, m) for t, m in (theirs if take else ours) if lo <= t < hi]
    track = mido.MidiTrack([mido.MetaMessage("track_name", name="PART VOCALS", time=0)])
    last = 0
    for tick, msg in merged:
        track.append(msg.copy(time=tick - last))
        last = tick
    track.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks[at] = track
    mid.save(str(out))
    return swaps


def _tick_clock(mid: mido.MidiFile):
    from scripts.validate_midi import _build_tick_to_sec_converter

    return _build_tick_to_sec_converter(mid)
