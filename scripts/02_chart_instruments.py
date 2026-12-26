"""Stage 02: Pluggable instrument charting for PART GUITAR, PART BASS, and PART DRUMS.

Pluggable Charter Architecture:
1. `PrebuiltMidiAdapter`: Imports `inbox/<slug>/instruments.mid` if provided (e.g. from Autochart).
2. `FretformerOnnxAdapter`: Adapter hook for plugging in a headless Fretformer 3 ONNX runner later.
3. `LocalHeuristicCharter`: Clean local Python charter using onset + spectral/chroma analysis
   on separated stems (`guitar.wav`, `bass.wav`, `drums.wav`), guided by `blueprint.json` chords,
   generating Expert -> Hard -> Medium -> Easy tracks + Star Power (Note 116).

GHWT / Rock Band Standard MIDI Note Map:
- PART GUITAR / PART BASS:
    Expert: 96 (G), 97 (R), 98 (Y), 99 (B), 100 (O) | Star Power: 116
    Hard:   84 (G), 85 (R), 86 (Y), 87 (B), 88 (O)
    Medium: 72 (G), 73 (R), 74 (Y), 75 (B)
    Easy:   60 (G), 61 (R), 62 (Y)
- PART DRUMS:
    Expert: 96 (Kick), 97 (Red/Snare), 98 (Yellow/Hi-Hat), 99 (Blue/Ride-Tom), 100 (Green/Crash-Tom) | SP: 116
    Hard:   84..88
    Medium: 72..76
    Easy:   60..64
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import sys
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import librosa
import mido
import numpy as np
import soundfile as sf
from scipy import signal

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.sustain_tracker import (
    SegmentedNote,
    SustainTracker,
    apply_sustains,
    classify_segmented_durations,
    segment_note_durations,
)
from scripts.common import (
    CHART_VERSION,
    SongBlueprint,
    TempoGrid,
    bootstrap_env,
    load_config,
    load_manifest,
    mark_stage_done,
    mark_stage_failed,
    mark_stage_running,
    resolve_paths,
)


@dataclass
class NoteEvent:
    start_tick: int
    end_tick: int
    pitch: int
    velocity: int = 100


GAMEPLAY_ENHANCEMENT_PRESETS: Dict[str, Dict[str, object]] = {
    "raw": {
        "label": "Raw Transcription",
        "description": "Minimal/faithful audio transcription with no synthetic fills or 3-note climaxes.",
        "pattern_consistency": False,
        "pattern_sim_threshold": 0.95,
        "rhythm_fill": "off",
        "loud_gap_fill": False,
        "chord_boost": 0.80,
        "climax_3note": False,
        "hopo_boost": 0.75,
        "mark_solos": False,
        "sustain_scale": 0.90,
    },
    "subtle": {
        "label": "Authentic+",
        "description": "Gentle riff pattern consistency and solo markers while staying very close to raw stems.",
        "pattern_consistency": True,
        "pattern_sim_threshold": 0.90,
        "rhythm_fill": "off",
        "loud_gap_fill": False,
        "chord_boost": 0.90,
        "climax_3note": False,
        "hopo_boost": 0.90,
        "mark_solos": True,
        "sustain_scale": 0.95,
    },
    "balanced": {
        "label": "Balanced (GHWT Standard)",
        "description": "Standard GHWT/Harmonix musical authoring balance (default).",
        "pattern_consistency": True,
        "pattern_sim_threshold": 0.85,
        "rhythm_fill": "auto",
        "loud_gap_fill": True,
        "chord_boost": 1.0,
        "climax_3note": True,
        "hopo_boost": 1.0,
        "mark_solos": True,
        "sustain_scale": 1.0,
    },
    "enhanced": {
        "label": "Enhanced Arcade",
        "description": "Richer chords, fuller driving rhythms, flowing HOPOs, and tighter riff repetition.",
        "pattern_consistency": True,
        "pattern_sim_threshold": 0.80,
        "rhythm_fill": "full",
        "loud_gap_fill": True,
        "chord_boost": 1.18,
        "climax_3note": True,
        "hopo_boost": 1.20,
        "mark_solos": True,
        "sustain_scale": 1.08,
    },
    "hero": {
        "label": "Full Guitar Hero Polish",
        "description": "Maximum arcade fun: bold power chords, 3-note chorus climaxes, full strum fills, and expressive HOPOs.",
        "pattern_consistency": True,
        "pattern_sim_threshold": 0.76,
        "rhythm_fill": "full",
        "loud_gap_fill": True,
        "chord_boost": 1.32,
        "climax_3note": True,
        "hopo_boost": 1.35,
        "mark_solos": True,
        "sustain_scale": 1.15,
    },
}


def resolve_enhancement_settings(inst_cfg: Optional[Dict[str, object]] = None) -> Dict[str, object]:
    """Resolve effective gameplay enhancement & granular note settings from preset + explicit overrides."""
    icfg = inst_cfg or {}
    raw_level = str(icfg.get("gameplay_enhancement") or "balanced").strip().lower()
    level = raw_level if raw_level in GAMEPLAY_ENHANCEMENT_PRESETS else "balanced"
    preset = GAMEPLAY_ENHANCEMENT_PRESETS[level]

    chords_style = str(icfg.get("chords_style") or "auto").strip().lower()
    if chords_style not in ("low", "auto", "high"):
        chords_style = "auto"

    hopo_style = str(icfg.get("hopo_style") or "auto").strip().lower()
    if hopo_style not in ("strums", "auto", "hopos"):
        hopo_style = "auto"

    try:
        note_density = max(0.5, min(1.6, float(icfg.get("note_density", 1.0))))
    except (TypeError, ValueError):
        note_density = 1.0

    # Boolean overrides: None or "auto" defers to the chosen preset
    raw_pat = icfg.get("pattern_consistency")
    if raw_pat is None or str(raw_pat).strip().lower() == "auto":
        pattern_consistency = bool(preset["pattern_consistency"])
    else:
        pattern_consistency = bool(raw_pat)

    raw_solos = icfg.get("mark_solos")
    if raw_solos is None or str(raw_solos).strip().lower() == "auto":
        mark_solos = bool(preset["mark_solos"])
    else:
        mark_solos = bool(raw_solos)

    raw_rf = icfg.get("rhythm_fill")
    if raw_rf is None:
        rhythm_fill = str(preset["rhythm_fill"])
    else:
        rf_str = str(raw_rf).strip().lower()
        rhythm_fill = rf_str if rf_str in ("off", "auto", "full") else str(preset["rhythm_fill"])

    sustain_sensitivity = str(icfg.get("sustain_sensitivity") or "auto").strip().lower()
    if sustain_sensitivity not in ("short", "auto", "long"):
        sustain_sensitivity = "auto"
    base_sustain_scale = float(preset["sustain_scale"])
    if sustain_sensitivity == "short":
        sustain_scale = round(base_sustain_scale * 0.78, 3)
    elif sustain_sensitivity == "long":
        sustain_scale = round(base_sustain_scale * 1.25, 3)
    else:
        sustain_scale = base_sustain_scale

    return {
        "gameplay_enhancement": level,
        "pattern_consistency": pattern_consistency,
        "pattern_sim_threshold": float(preset["pattern_sim_threshold"]),
        "rhythm_fill": rhythm_fill,
        "loud_gap_fill": bool(preset["loud_gap_fill"]),
        "chord_boost": float(preset["chord_boost"]),
        "climax_3note": bool(preset["climax_3note"]),
        "hopo_boost": float(preset["hopo_boost"]),
        "mark_solos": mark_solos,
        "sustain_sensitivity": sustain_sensitivity,
        "sustain_scale": sustain_scale,
        "chords_style": chords_style,
        "hopo_style": hopo_style,
        "note_density": note_density,
    }


def _scale_sustains(
    notes: Sequence[NoteEvent],
    sustain_scale: float,
    grid: TempoGrid,
    acoustic_durations: Optional[Dict[int, int]] = None,
    max_beats: int = 16,
) -> List[NoteEvent]:
    """Adjust Expert sustain lengths by `sustain_scale` while staying 16th-aligned and overlap-free."""
    if abs(sustain_scale - 1.0) < 1e-6:
        return list(notes)

    by_tick: Dict[int, List[NoteEvent]] = {}
    out: List[NoteEvent] = []
    for n in notes:
        if 96 <= n.pitch <= 100:
            by_tick.setdefault(n.start_tick, []).append(n)
        else:
            out.append(n)

    ticks = sorted(by_tick.keys())
    sixteenth = max(30, grid.tpb // 4)
    min_sustain = 3 * sixteenth
    tap_ticks = 110
    end_of_song = grid.sec_to_tick(grid.duration_sec)

    for i, tick in enumerate(ticks):
        nxt = ticks[i + 1] if i + 1 < len(ticks) else max(tick + sixteenth, end_of_song)
        room = min(nxt - sixteenth, tick + max_beats * grid.tpb)
        group = by_tick[tick]
        cur_dur = max(n.end_tick - n.start_tick for n in group)
        new_dur = cur_dur

        if cur_dur >= min_sustain:
            scaled = int(round((cur_dur * sustain_scale) / sixteenth)) * sixteenth
            if scaled < min_sustain:
                new_dur = min(tap_ticks, max(55, nxt - tick - 20))
            else:
                new_dur = max(min_sustain, min(scaled, room - tick)) if (room - tick) >= min_sustain else min(tap_ticks, max(55, nxt - tick - 20))
        elif sustain_scale > 1.05 and acoustic_durations and (room - tick) >= min_sustain:
            ac_dur = acoustic_durations.get(tick, 0)
            if ac_dur >= int(min_sustain / sustain_scale):
                scaled = int(round((ac_dur * sustain_scale) / sixteenth)) * sixteenth
                if min(scaled, room - tick) >= min_sustain:
                    new_dur = min(scaled, room - tick)

        new_dur = max(55, min(new_dur, max(55, nxt - tick - 20)))
        for n in group:
            out.append(NoteEvent(tick, tick + new_dur, n.pitch, n.velocity))
    return out


def _notes_to_track(track_name: str, notes: Sequence[NoteEvent]) -> mido.MidiTrack:
    """Convert NoteEvents into a sanitized, overlap-free mido.MidiTrack."""
    # Group by pitch to eliminate any same-pitch overlap
    by_pitch: Dict[int, List[NoteEvent]] = {}
    for n in notes:
        if n.end_tick <= n.start_tick:
            continue
        by_pitch.setdefault(n.pitch, []).append(n)

    cleaned: List[NoteEvent] = []
    min_gap = 15
    for pitch, plist in by_pitch.items():
        plist.sort(key=lambda x: (x.start_tick, x.end_tick))
        prev: Optional[NoteEvent] = None
        for cur in plist:
            if prev is not None:
                if cur.start_tick < prev.end_tick + min_gap:
                    # Trim previous note so it ends cleanly before current note
                    prev.end_tick = max(prev.start_tick + 30, cur.start_tick - min_gap)
                    if cur.start_tick <= prev.start_tick + 30:
                        # Duplicate/colliding hit on same tick -> skip duplicate
                        continue
            cleaned.append(NoteEvent(cur.start_tick, max(cur.start_tick + 30, cur.end_tick), pitch, cur.velocity))
            prev = cleaned[-1]

    # Build raw absolute-tick MIDI events: (tick, priority, msg)
    # priority 0 for note_off before priority 1 for note_on at identical tick
    raw_events: List[Tuple[int, int, mido.Message]] = []
    for n in cleaned:
        raw_events.append((n.start_tick, 1, mido.Message("note_on", note=n.pitch, velocity=n.velocity, time=0)))
        raw_events.append((n.end_tick, 0, mido.Message("note_off", note=n.pitch, velocity=0, time=0)))

    raw_events.sort(key=lambda item: (item[0], item[1], item[2].note))

    track = mido.MidiTrack()
    track.append(mido.MetaMessage("track_name", name=track_name, time=0))
    last_tick = 0
    for abs_tick, _, msg in raw_events:
        delta = max(0, abs_tick - last_tick)
        track.append(msg.copy(time=delta))
        last_tick = abs_tick
    track.append(mido.MetaMessage("end_of_track", time=0))
    return track


def _add_star_power_phrases(
    expert_notes: Sequence[NoteEvent],
    tpb: int = 480,
    solo_spans: Optional[Sequence[Tuple[int, int]]] = None,
) -> List[NoteEvent]:
    """Generate Star Power (Note 116) phrases over active 2-bar windows (avoiding brutal guitar solos)."""
    if not expert_notes:
        return []
    bar_ticks = 4 * tpb
    phrase_len = 2 * bar_ticks
    min_spacing = 6 * bar_ticks
    fret_notes = [n for n in expert_notes if 96 <= n.pitch <= 100]
    if not fret_notes:
        return []
    max_tick = max(n.end_tick for n in fret_notes)
    solos = list(solo_spans or [])

    def _overlaps_solo(s: int, e: int) -> bool:
        return any(not (e <= ss or s >= se) for ss, se in solos)

    sp_events: List[NoteEvent] = []
    # Start scanning after bar 2 (or bar 1 on short songs)
    cursor = bar_ticks if max_tick < 12 * bar_ticks else 2 * bar_ticks
    while cursor + bar_ticks < max_tick:
        end = min(cursor + phrase_len, max_tick)
        if _overlaps_solo(cursor, end):
            cursor += bar_ticks
            continue
        in_win = [n for n in fret_notes if cursor <= n.start_tick < end]
        if len(in_win) >= 3:
            sp_start = in_win[0].start_tick
            sp_end = max(in_win[-1].end_tick, sp_start + bar_ticks)
            sp_events.append(NoteEvent(sp_start, sp_end, 116, 100))
            cursor = sp_end + min_spacing
        else:
            cursor += bar_ticks
    return sp_events


def _select_musical_ticks(
    by_tick: Dict[int, List[NoteEvent]],
    min_gap_ticks: int,
    tpb: int = 480,
) -> List[int]:
    """Select playable ticks using Harmonix/RBN beat-hierarchy priority rather than greedy truncation.

    Never drops a Bar Downbeat or Beat 1/3 accent just because a pickup 16th-note happened right before it!
    """
    sorted_ticks = sorted(by_tick.keys())
    if not sorted_ticks:
        return []

    bar_ticks = 4 * tpb
    half_bar = 2 * tpb
    eighth = tpb // 2

    # Score every tick by musical prominence
    scores: Dict[int, float] = {}
    prev_primary = -1
    for t in sorted_ticks:
        chord = by_tick[t]
        sc = 1.0
        if t % bar_ticks == 0:
            sc += 10.0
        elif t % half_bar == 0:
            sc += 7.0
        elif t % tpb == 0:
            sc += 5.0
        elif t % eighth == 0:
            sc += 2.5
        if len(chord) >= 2:
            sc += 2.0
        if max(n.end_tick - n.start_tick for n in chord) >= eighth:
            sc += 1.4
        primary_p = min(n.pitch for n in chord)
        if prev_primary >= 0 and primary_p != prev_primary:
            sc += 1.2
        prev_primary = primary_p
        scores[t] = sc

    # Greedy highest-priority selection: anchor downbeats & main beats first, then fill gaps >= min_gap_ticks
    ranked = sorted(sorted_ticks, key=lambda t: (-scores[t], t))
    chosen: List[int] = []
    import bisect

    for t in ranked:
        pos = bisect.bisect_left(chosen, t)
        if pos > 0 and (t - chosen[pos - 1]) < min_gap_ticks:
            continue
        if pos < len(chosen) and (chosen[pos] - t) < min_gap_ticks:
            continue
        chosen.insert(pos, t)

    return chosen


def _remap_contour_lanes(
    expert_lanes: Sequence[int],
    ticks: Sequence[int],
    max_lanes: int,
    tpb: int = 480,
) -> List[int]:
    """Reduce 5-fret Expert lane contour cleanly to `max_lanes` (3 for Easy, 4 for Medium) without flattening riffs."""
    if not expert_lanes:
        return []
    if max_lanes >= 5:
        return [max(0, min(4, l)) for l in expert_lanes]

    def _abs_map(l: int) -> int:
        return max(0, min(max_lanes - 1, int(round((l / 4.0) * float(max_lanes - 1)))))

    out: List[int] = []
    cur = _abs_map(expert_lanes[0])
    out.append(cur)
    for i in range(1, len(expert_lanes)):
        dl = expert_lanes[i] - expert_lanes[i - 1]
        dt = ticks[i] - ticks[i - 1]
        if dt >= 4 * tpb:
            cur = _abs_map(expert_lanes[i])
        elif dl == 0:
            pass
        elif dl > 0:
            cur = min(max_lanes - 1, cur + 1)
        else:
            cur = max(0, cur - 1)
        out.append(cur)
    return out


def _derive_medium_and_easy_fret(
    source_by_tick: Dict[int, List[NoteEvent]],
    source_base_pitch: int,
    tpb: int = 480,
) -> List[NoteEvent]:
    """Derive Harmonix/RBN-compliant Medium (72-75) and Easy (60-62) from 5-lane Expert (96) or Hard (84) notes."""
    if not source_by_tick:
        return []

    all_src_ticks = sorted(source_by_tick.keys())

    def _effective_dur(cur_t: int, next_t: Optional[int], pad: int) -> int:
        chord = source_by_tick[cur_t]
        raw_dur = max(n.end_tick - n.start_tick for n in chord)
        base_lanes = {n.pitch - source_base_pitch for n in chord}
        sixteenth = max(30, tpb // 4)
        min_sustain = 3 * sixteenth

        if next_t is not None and raw_dur >= min_sustain:
            cur_end = cur_t + raw_dur
            for et in all_src_ticks:
                if et <= cur_t:
                    continue
                if et >= next_t:
                    break
                if et - cur_end <= int(0.55 * tpb):
                    e_chord = source_by_tick[et]
                    e_lanes = {n.pitch - source_base_pitch for n in e_chord}
                    if e_lanes & base_lanes:
                        e_end = max(n.end_tick for n in e_chord)
                        if e_end > cur_end:
                            cur_end = e_end
            raw_dur = max(raw_dur, cur_end - cur_t)

        if next_t is None:
            if raw_dur < min_sustain:
                return min(110, max(55, raw_dur))
            return max(min_sustain, int(round(raw_dur / sixteenth)) * sixteenth)

        gap = max(60, next_t - cur_t)
        tap_dur = min(110, max(55, gap - 25))
        if raw_dur < min_sustain:
            return tap_dur
        avail = gap - pad
        if avail < min_sustain:
            return tap_dur
        snapped = int(round(min(raw_dur, avail) / sixteenth)) * sixteenth
        return snapped if snapped >= min_sustain else tap_dur

    out: List[NoteEvent] = []

    # ---- MEDIUM (72..75, 4 lanes: G, R, Y, B — dotted-8th/quarter groove, zero relentless 8th chug walls!) ----
    med_ticks = _select_musical_ticks(source_by_tick, min_gap_ticks=int(0.75 * tpb), tpb=tpb)
    med_roots = [min(source_by_tick[t], key=lambda x: x.pitch).pitch - source_base_pitch for t in med_ticks]
    med_mapped = _remap_contour_lanes(med_roots, med_ticks, max_lanes=4, tpb=tpb)

    for idx, (t, base_lane) in enumerate(zip(med_ticks, med_mapped)):
        chord = sorted(source_by_tick[t], key=lambda x: x.pitch)
        next_t = med_ticks[idx + 1] if idx + 1 < len(med_ticks) else None
        dur = _effective_dur(t, next_t, pad=75)
        vel = chord[0].velocity

        is_strong_beat = (t % (2 * tpb)) == 0
        has_room = (next_t is None) or (next_t - t >= tpb)
        if len(chord) >= 2 and is_strong_beat and has_room:
            # Ergonomic Medium dyad ONLY: span <= 2 frets, NEVER G+B (0+3) stretch!
            second = base_lane + 2 if (base_lane + 2) <= 3 and not (base_lane == 0 and base_lane + 2 == 3) else (
                base_lane + 1 if base_lane < 3 else base_lane - 1
            )
            if base_lane == 0 and second == 3:
                second = 2
            for lm in sorted({base_lane, second}):
                out.append(NoteEvent(t, t + dur, 72 + lm, vel))
        else:
            out.append(NoteEvent(t, t + dur, 72 + base_lane, vel))

    # ---- EASY (60..62, 3 lanes: G, R, Y — strictly single notes, steady main groove!) ----
    easy_ticks = _select_musical_ticks(source_by_tick, min_gap_ticks=tpb, tpb=tpb)
    easy_roots = [min(source_by_tick[t], key=lambda x: x.pitch).pitch - source_base_pitch for t in easy_ticks]
    easy_mapped = _remap_contour_lanes(easy_roots, easy_ticks, max_lanes=3, tpb=tpb)

    for idx, (t, lane_e) in enumerate(zip(easy_ticks, easy_mapped)):
        chord = source_by_tick[t]
        next_t = easy_ticks[idx + 1] if idx + 1 < len(easy_ticks) else None
        dur = _effective_dur(t, next_t, pad=120)
        out.append(NoteEvent(t, t + dur, 60 + lane_e, chord[0].velocity))

    return out


def _reduce_fret_from_hard(
    hard_notes: Sequence[NoteEvent],
    tpb: int = 480,
    hard_hopo_markers: Optional[Sequence[NoteEvent]] = None,
    bpm: float = 120.0,
) -> List[NoteEvent]:
    """Keep edited Hard (84-88) + markers (89-90) verbatim and derive Medium (72-75) and Easy (60-62) from Hard."""
    by_tick: Dict[int, List[NoteEvent]] = {}
    all_notes: List[NoteEvent] = list(hard_notes)
    for n in hard_notes:
        if 84 <= n.pitch <= 88:
            by_tick.setdefault(n.start_tick, []).append(n)
    if hard_hopo_markers:
        all_notes.extend(hard_hopo_markers)
    if not by_tick:
        return all_notes
    all_notes.extend(_derive_medium_and_easy_fret(by_tick, source_base_pitch=84, tpb=tpb))
    return all_notes


def _reduce_fret_difficulties(
    expert_notes: Sequence[NoteEvent],
    tpb: int = 480,
    expert_hopo_markers: Optional[Sequence[NoteEvent]] = None,
    bpm: float = 120.0,
) -> List[NoteEvent]:
    """Derive Harmonix/RBN-compliant Hard (84-88), Medium (72-75), and Easy (60-62) from Expert (96-100).

    Gameplay rules enforced:
    - Beat-hierarchy priority pruning so lower difficulties NEVER drop bar downbeats for pickup notes.
    - Sustain continuity across dropped intermediate notes so long held chords NEVER get random holes.
    - Hard (5 lanes, 84-88): true stepping stone (~68-75% of Expert) — 8th-note ceiling (no 16th bursts),
      prunes weak off-beat 8ths (`2&`, `4&`) inside dense walls, chords on quarter beats only (no G+O),
      smooths awkward single-note leaps onto Orange, preserves Force HOPO (89) / Force Strum (90).
    - Medium (4 lanes, 72-75): clean 4-fret melodic contour, comfortable 2-note chords ONLY (no G+B stretch!)
      on strong downbeats/accents, dotted-8th/quarter rhythmic ceiling.
    - Easy (3 lanes, 60-62): strictly single notes (zero chords, zero HOPO walls), quarter-note main pulse,
      clean 3-fret melodic contour, generous breathing room on sustains.
    """
    by_tick: Dict[int, List[NoteEvent]] = {}
    for n in expert_notes:
        if 96 <= n.pitch <= 100:
            by_tick.setdefault(n.start_tick, []).append(n)

    all_notes: List[NoteEvent] = list(expert_notes)
    if not by_tick:
        return all_notes

    all_exp_ticks = sorted(by_tick.keys())
    hopo_by_tick: Dict[int, int] = {}
    for hm in (expert_hopo_markers or []):
        if hm.pitch in (101, 102):
            hopo_by_tick[hm.start_tick] = hm.pitch

    def _effective_dur(cur_t: int, next_t: Optional[int], pad: int) -> int:
        """Preserve dot vs sustain cleanly across difficulties & extend sustains over pruned Expert notes."""
        chord = by_tick[cur_t]
        raw_dur = max(n.end_tick - n.start_tick for n in chord)
        base_pitches = {n.pitch for n in chord}
        sixteenth = max(30, tpb // 4)
        min_sustain = 3 * sixteenth

        # If Expert notes between cur_t and next_t were pruned and continued the same ringing note/chord,
        # carry the sustain smoothly across them so a held chord never gets a phantom gap!
        if next_t is not None and raw_dur >= min_sustain:
            cur_end = cur_t + raw_dur
            for et in all_exp_ticks:
                if et <= cur_t:
                    continue
                if et >= next_t:
                    break
                if et - cur_end <= int(0.55 * tpb):
                    e_chord = by_tick[et]
                    e_pitches = {n.pitch for n in e_chord}
                    if e_pitches & base_pitches:
                        e_end = max(n.end_tick for n in e_chord)
                        if e_end > cur_end:
                            cur_end = e_end
            raw_dur = max(raw_dur, cur_end - cur_t)

        if next_t is None:
            if raw_dur < min_sustain:
                return min(110, max(55, raw_dur))
            return max(min_sustain, int(round(raw_dur / sixteenth)) * sixteenth)

        gap = max(60, next_t - cur_t)
        tap_dur = min(110, max(55, gap - 25))
        if raw_dur < min_sustain:
            return tap_dur
        avail = gap - pad
        if avail < min_sustain:
            return tap_dur
        snapped = int(round(min(raw_dur, avail) / sixteenth)) * sixteenth
        return snapped if snapped >= min_sustain else tap_dur

    # ---- HARD (84..88, 5 lanes — true stepping stone between Medium and Expert!) ----
    # 1. Start from clean 8th-note musical skeleton (ZERO 16th-note burst spam on Hard!).
    hard_base = _select_musical_ticks(by_tick, min_gap_ticks=tpb // 2, tpb=tpb)
    # 2. Break up relentless consecutive 8th-note walls: drop weak off-beat 8ths (`2&` and `4&`)
    #    when tightly flanked on BOTH sides so Hard breathes musically (`1 & 2 _ 3 & 4 _`),
    #    sitting cleanly in the ~68-78% sweet spot between Medium and Expert!
    bar_ticks = 4 * tpb
    hard_ticks: List[int] = []
    for idx, t in enumerate(hard_base):
        rel = t % bar_ticks
        is_quarter = (rel % tpb) == 0
        if is_quarter:
            hard_ticks.append(t)
            continue
        prev_kept = hard_ticks[-1] if hard_ticks else -99999
        next_cand = hard_base[idx + 1] if idx + 1 < len(hard_base) else 99999999
        is_weak_offbeat = abs(rel - int(1.5 * tpb)) <= 40 or abs(rel - int(3.5 * tpb)) <= 40
        if (
            is_weak_offbeat
            and (t - prev_kept) <= int(0.6 * tpb)
            and (next_cand - t) <= int(0.6 * tpb)
            and (next_cand - prev_kept) <= int(1.05 * tpb)
        ):
            continue
        hard_ticks.append(t)

    prev_was_chord = False
    prev_hard_t = -9999
    prev_hard_lane = 1
    for idx, t in enumerate(hard_ticks):
        chord = sorted(by_tick[t], key=lambda x: x.pitch)
        next_t = hard_ticks[idx + 1] if idx + 1 < len(hard_ticks) else None
        dur = _effective_dur(t, next_t, pad=45)
        vel = chord[0].velocity
        is_quarter = (t % tpb) == 0

        # Hard chords: ergonomic 2-note grips on quarter-note beats with comfortable spacing
        # (never awkward G+O stretches, never rapid off-beat chord walls!)
        if len(chord) >= 2 and is_quarter and (not prev_was_chord or (t - prev_hard_t) >= int(0.75 * tpb)):
            l0 = chord[0].pitch - 96
            l1 = chord[-1].pitch - 96
            if l1 - l0 >= 4:  # Never awkward G+O on Hard!
                l1 = chord[1].pitch - 96 if len(chord) >= 3 else min(3, l0 + 2)
            lanes_h = sorted({l0, l1})
            prev_was_chord = len(lanes_h) >= 2
            prev_hard_lane = lanes_h[0]
        else:
            lane_single = chord[0].pitch - 96
            # Soften sudden 3-4 fret leaps onto Orange (4) within < 1 beat for readable Hard hand flow
            if lane_single == 4 and prev_hard_lane <= 1 and (t - prev_hard_t) < tpb:
                lane_single = 3
            lanes_h = [lane_single]
            prev_was_chord = False
            prev_hard_lane = lane_single

        for lh in lanes_h:
            all_notes.append(NoteEvent(t, t + dur, 84 + lh, vel))
        # Propagate Force HOPO (89) / Force Strum (90) cleanly on single-note Hard hits
        if len(lanes_h) == 1 and t in hopo_by_tick:
            h_marker = 89 if hopo_by_tick[t] == 101 else 90
            all_notes.append(NoteEvent(t, t + 45, h_marker, 100))
        prev_hard_t = t

    # ---- MEDIUM (72..75) & EASY (60..62) derived cleanly via shared Harmonix/RBN reducer ----
    all_notes.extend(_derive_medium_and_easy_fret(by_tick, source_base_pitch=96, tpb=tpb))

    return all_notes


def _reduce_drum_from_hard(
    hard_notes: Sequence[NoteEvent],
    tpb: int = 480,
) -> List[NoteEvent]:
    """Keep edited Hard (84-88) drum hits verbatim and derive Medium (72-76) and Easy (60-64) from Hard."""
    all_notes: List[NoteEvent] = list(hard_notes)
    sorted_hard = sorted((n for n in hard_notes if 84 <= n.pitch <= 88), key=lambda x: (x.start_tick, x.pitch))

    last_kick_m = -9999
    last_hat_m = -9999
    for n in sorted_hard:
        lane = n.pitch - 84
        if lane == 0:
            if n.start_tick - last_kick_m < tpb:
                continue
            last_kick_m = n.start_tick
        elif lane == 2:
            if n.start_tick - last_hat_m < int(0.5 * tpb):
                continue
            last_hat_m = n.start_tick
        all_notes.append(NoteEvent(n.start_tick, n.end_tick, 72 + lane, n.velocity))

    last_lane_e: Dict[int, int] = {}
    for n in sorted_hard:
        lane = n.pitch - 84
        if lane not in (0, 1, 4):
            continue
        if n.start_tick - last_lane_e.get(lane, -9999) < tpb:
            continue
        last_lane_e[lane] = n.start_tick
        all_notes.append(NoteEvent(n.start_tick, n.end_tick, 60 + lane, n.velocity))

    return all_notes


def _reduce_drum_difficulties(
    expert_notes: Sequence[NoteEvent],
    tpb: int = 480,
) -> List[NoteEvent]:
    """Derive Hard (84-88), Medium (72-76), and Easy (60-64) from Expert (96-100) drum hits."""
    all_notes: List[NoteEvent] = list(expert_notes)
    sorted_exp = sorted((n for n in expert_notes if 96 <= n.pitch <= 100), key=lambda x: (x.start_tick, x.pitch))

    # Hard: drop super-fast 16th kicks (< 240 ticks apart)
    last_kick_h = -9999
    for n in sorted_exp:
        lane = n.pitch - 96
        if lane == 0 and n.start_tick - last_kick_h < int(0.5 * tpb):
            continue
        if lane == 0:
            last_kick_h = n.start_tick
        all_notes.append(NoteEvent(n.start_tick, n.end_tick, 84 + lane, n.velocity))

    # Medium: quarter/8th feel, thin rapid kicks/hats
    last_kick_m = -9999
    last_hat_m = -9999
    for n in sorted_exp:
        lane = n.pitch - 96
        if lane == 0:
            if n.start_tick - last_kick_m < tpb:
                continue
            last_kick_m = n.start_tick
        elif lane == 2:
            if n.start_tick - last_hat_m < int(0.5 * tpb):
                continue
            last_hat_m = n.start_tick
        all_notes.append(NoteEvent(n.start_tick, n.end_tick, 72 + lane, n.velocity))

    # Easy: downbeat kicks + backbeat snares + crash accents (quarter-note min spacing per lane)
    last_lane_e: Dict[int, int] = {}
    for n in sorted_exp:
        lane = n.pitch - 96
        if lane not in (0, 1, 4):
            continue
        if n.start_tick - last_lane_e.get(lane, -9999) < tpb:
            continue
        last_lane_e[lane] = n.start_tick
        all_notes.append(NoteEvent(n.start_tick, n.end_tick, 60 + lane, n.velocity))

    return all_notes


class InstrumentCharter(ABC):
    """Abstract interface for pluggable GHWT instrument charting backends."""

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @abstractmethod
    def chart(
        self,
        blueprint: SongBlueprint,
        stems_dir: Path,
        tempo_meta: Dict[str, object],
        cfg: Dict[str, object],
    ) -> Dict[str, mido.MidiTrack]:
        """Return mapping of track name -> mido.MidiTrack for GUITAR, BASS, DRUMS."""
        ...


class PrebuiltMidiAdapter(InstrumentCharter):
    """Imports external `inbox/<slug>/instruments.mid` (e.g. Autochart / Moonscraper)."""

    def __init__(self, midi_path: Path) -> None:
        self.midi_path = midi_path

    @property
    def name(self) -> str:
        return f"prebuilt_midi:{self.midi_path.name}"

    def chart(
        self,
        blueprint: SongBlueprint,
        stems_dir: Path,
        tempo_meta: Dict[str, object],
        cfg: Dict[str, object],
    ) -> Dict[str, mido.MidiTrack]:
        target_tpb = int(cfg.get("instruments", {}).get("ticks_per_beat", 480))
        src = mido.MidiFile(str(self.midi_path))
        scale = float(target_tpb) / float(src.ticks_per_beat or 480)

        found: Dict[str, mido.MidiTrack] = {}
        target_names = {"PART GUITAR", "PART BASS", "PART DRUMS"}

        for tr in src.tracks:
            tname = ""
            for msg in tr:
                if msg.type == "track_name":
                    tname = msg.name.strip().upper()
                    break
            if tname not in target_names:
                continue
            # Rescale ticks and extract NoteEvents so overlaps are guaranteed clean
            abs_tick = 0
            active: Dict[int, Tuple[int, int]] = {}
            notes: List[NoteEvent] = []
            for msg in tr:
                abs_tick += msg.time
                scaled = int(round(abs_tick * scale))
                if msg.type == "note_on" and msg.velocity > 0:
                    active[msg.note] = (scaled, msg.velocity)
                elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                    if msg.note in active:
                        st, vel = active.pop(msg.note)
                        notes.append(NoteEvent(st, max(st + 30, scaled), msg.note, vel))
            found[tname] = _notes_to_track(tname, notes)

        # Fill any missing instrument tracks via LocalHeuristicCharter so all 3 exist
        missing = target_names - set(found.keys())
        if missing:
            fallback = LocalHeuristicCharter().chart(blueprint, stems_dir, tempo_meta, cfg)
            for mname in missing:
                found[mname] = fallback[mname]
        return found


class FretformerOnnxAdapter(InstrumentCharter):
    """Adapter hook for future headless Fretformer 3 ONNX runner integration.

    To activate later:
    1. Export/place the Fretformer 3 ONNX weights and set `instruments.fretformer_onnx_model`
       and `instruments.backend: "fretformer_onnx"` in `config.yaml`.
    2. Implement `_run_onnx_inference()` using `onnxruntime` on `guitar.wav` / `bass.wav`.
    """

    def __init__(self, model_path: Optional[Path] = None) -> None:
        self.model_path = model_path

    @property
    def name(self) -> str:
        return "fretformer_onnx"

    def is_available(self) -> bool:
        return bool(self.model_path and self.model_path.exists())

    def chart(
        self,
        blueprint: SongBlueprint,
        stems_dir: Path,
        tempo_meta: Dict[str, object],
        cfg: Dict[str, object],
    ) -> Dict[str, mido.MidiTrack]:
        if not self.is_available():
            raise RuntimeError(
                "FretformerOnnxAdapter selected but no ONNX model configured. "
                "Set `instruments.fretformer_onnx_model` in config.yaml or use `backend: auto`."
            )
        raise NotImplementedError(
            "Headless Fretformer 3 ONNX inference hook is ready for your model weights."
        )


# 24 major/minor chord pitch-class templates for audio-first chord tracking
def _build_chord_templates() -> Tuple[List[Tuple[int, str]], np.ndarray]:
    labels: List[Tuple[int, str]] = []
    rows: List[np.ndarray] = []
    for root in range(12):
        # Major triad (root, M3, P5)
        maj = np.zeros(12, dtype=np.float64)
        maj[root] = 1.0
        maj[(root + 4) % 12] = 0.72
        maj[(root + 7) % 12] = 0.85
        maj /= np.linalg.norm(maj)
        labels.append((root, "maj"))
        rows.append(maj)

        # Minor triad (root, m3, P5)
        min_v = np.zeros(12, dtype=np.float64)
        min_v[root] = 1.0
        min_v[(root + 3) % 12] = 0.72
        min_v[(root + 7) % 12] = 0.85
        min_v /= np.linalg.norm(min_v)
        labels.append((root, "min"))
        rows.append(min_v)
    return labels, np.vstack(rows)


_CHORD_LABELS, _CHORD_TEMPLATE_MAT = _build_chord_templates()


def estimate_steady_body_pitches(
    segments: Sequence[SegmentedNote],
    cqt_mag: np.ndarray,
    base_midi: float,
    *,
    sr: int = 22050,
    hop_length: int = 512,
    is_bass: bool = False,
    attack_skip_sec: float = 0.025,
) -> Tuple[List[float], List[Tuple[int, int]]]:
    """Flow 2 (High / Low Second): extract steady-body fundamental MIDI pitch for each segmented note.

    Skips pick/pluck attack noise (~25 ms), samples each note's true ringing body (bounded by Flow 1's
    `end_sec`), subtracts steady pre-onset pad/drone bleed when present, uses multiplicative harmonic
    reinforcement (preventing subharmonic ghosts), and suppresses single-note octave/overtone flips.

    Returns:
        `(pitches_midi, body_frame_windows)` where each window `(bf0, bf1)` is in CQT frame indices.
    """
    n_seg = len(segments)
    if n_seg == 0:
        return [], []
    n_bins, n_frames = cqt_mag.shape
    if n_bins == 0 or n_frames == 0:
        default_p = base_midi + (12.0 if is_bass else 20.0)
        return [default_p] * n_seg, [(0, 1)] * n_seg

    fps = float(sr) / float(max(1, hop_length))
    reg_weights = np.ones(n_bins, dtype=np.float64)
    if is_bass and n_bins > 28:
        reg_weights[28:] = np.linspace(0.95, 0.76, n_bins - 28, dtype=np.float64)

    harm2_w = 0.35 if is_bass else 0.25
    harm3_w = 0.18 if is_bass else 0.14
    sub_oct_ratio = 0.48 if is_bass else 0.58

    best_bins: List[int] = []
    fund_profiles: List[np.ndarray] = []
    body_windows: List[Tuple[int, int]] = []

    for seg in segments:
        avail_sec = max(0.04, seg.end_sec - seg.start_sec)
        skip_sec = min(attack_skip_sec, 0.30 * avail_sec)
        body_start = seg.start_sec + skip_sec
        if seg.is_sustain:
            body_end = max(body_start + 0.07, min(seg.end_sec - 0.03, body_start + 0.55))
        else:
            body_end = max(body_start + 0.045, min(seg.end_sec, body_start + 0.16))

        f0 = int(round(seg.start_sec * fps))
        bf0 = max(0, min(n_frames - 1, int(math.floor(body_start * fps))))
        bf1 = max(bf0 + 1, min(n_frames, int(math.ceil(body_end * fps))))
        body_windows.append((bf0, bf1))

        window_mag = cqt_mag[:, bf0:bf1].astype(np.float64)
        n_w = window_mag.shape[1]
        if n_w >= 3:
            tw = np.linspace(1.25, 0.75, n_w, dtype=np.float64)
            tw /= float(tw.sum())
            body_spec = window_mag @ tw
        else:
            body_spec = np.mean(window_mag, axis=1)

        # Only subtract pre-onset background on non-bass stems when a truly constant drone/pad is holding
        # steady across the onset (its peak stays within ~82-118% of its pre-onset level) while a new note
        # appears at a distinct pitch; never subtract decaying previous notes on guitar riffs or basslines!
        spec = body_spec
        if (not is_bass) and f0 >= 3:
            pre_spec = cqt_mag[:, max(0, f0 - 8) : f0 - 2].mean(axis=1).astype(np.float64)
            pre_peak_bin = int(np.argmax(pre_spec))
            pre_peak_val = float(pre_spec[pre_peak_bin])
            if pre_peak_val > 1e-6 and float(pre_spec.sum()) > 0.35 * float(body_spec.sum()):
                pad_hold_ratio = float(body_spec[pre_peak_bin]) / pre_peak_val
                if 0.82 <= pad_hold_ratio <= 1.18:
                    gained = np.maximum(body_spec - pre_spec, 0.0)
                    gained_bin = int(np.argmax(gained))
                    if abs(gained_bin - pre_peak_bin) >= 2 and float(gained[gained_bin]) >= 0.35 * float(body_spec.max()):
                        spec = gained

        s = np.log1p(np.maximum(0.0, spec) * 12.0)
        fund = s.copy()
        if n_bins > 12:
            fund[:-12] *= (1.0 + harm2_w * s[12:])
        if n_bins > 19:
            fund[:-19] *= (1.0 + harm3_w * s[19:])
        fund *= reg_weights

        best_bin = int(np.argmax(fund))
        if best_bin >= 12 and float(s[best_bin - 12]) >= sub_oct_ratio * float(s[best_bin]):
            best_bin -= 12

        best_bins.append(best_bin)
        fund_profiles.append(fund)

    # Temporal octave-consistency pass: snap spurious 1-octave overtone flips back to the fundamental
    # when the fundamental bin has genuine energy, while preserving real octave leaps!
    oct_keep_ratio = 0.52 if is_bass else 0.62
    for i in range(1, n_seg):
        if (segments[i].start_sec - segments[i - 1].start_sec) <= 1.25:
            dp = best_bins[i] - best_bins[i - 1]
            if 10 <= abs(dp) <= 14:
                alt = best_bins[i] - (12 if dp > 0 else -12)
                if 0 <= alt < n_bins and float(fund_profiles[i][alt]) >= oct_keep_ratio * float(fund_profiles[i][best_bins[i]]):
                    best_bins[i] = alt

    return [float(base_midi + b) for b in best_bins], body_windows


def map_pitches_to_5_frets(
    pitches_midi: Sequence[float],
    times_sec: Sequence[float],
    phrase_reset_sec: float = 1.25,
) -> List[int]:
    """Map continuous MIDI pitches to 5 Guitar Hero lanes (0=G..4=O) preserving melodic contour.

    Unlike modulo-12 pitch-class mapping (which wraps B->C backward from Orange down to Green),
    this contour mapper guarantees:
    - Repeated notes (delta == 0) stay on the exact same fret button.
    - Ascending riffs move UP lanes; descending riffs move DOWN lanes.
    - Phrase resets gently re-anchor to the song's [p15..p85] pitch register so lanes never peg.
    """
    n = len(pitches_midi)
    if n == 0:
        return []
    arr = np.asarray(pitches_midi, dtype=np.float64)
    p_lo = float(np.percentile(arr, 15))
    p_hi = float(np.percentile(arr, 85))
    span = max(7.0, p_hi - p_lo)

    def _abs_lane(p: float) -> int:
        u = (p - p_lo) / span
        return max(0, min(4, int(round(u * 4.0))))

    lanes: List[int] = []
    cur_lane = _abs_lane(arr[0])
    lanes.append(cur_lane)
    prev_p = float(arr[0])
    prev_t = float(times_sec[0]) if times_sec else 0.0

    for idx in range(1, n):
        p = float(arr[idx])
        t = float(times_sec[idx]) if idx < len(times_sec) else prev_t + 0.2
        delta = p - prev_p
        gap = t - prev_t

        if gap >= phrase_reset_sec:
            # New musical phrase: anchor cleanly to absolute pitch register
            cur_lane = _abs_lane(p)
        elif abs(delta) < 0.75:
            # Same pitch -> keep exact same button!
            pass
        else:
            step = 1 if abs(delta) <= 4.0 else (2 if abs(delta) <= 8.5 else 3)
            if delta > 0:
                if cur_lane + step <= 4:
                    cur_lane += step
                else:
                    # Near top of neck: shift relative to absolute target if ascending further
                    cur_lane = max(2, min(4, _abs_lane(p)))
            else:
                if cur_lane - step >= 0:
                    cur_lane -= step
                else:
                    cur_lane = min(2, max(0, _abs_lane(p)))

            # Gentle drift guard: if direction moved but diverged >= 3 lanes from register, nudge 1 lane
            target = _abs_lane(p)
            if abs(cur_lane - target) >= 3:
                cur_lane += 1 if target > cur_lane else -1

        cur_lane = max(0, min(4, cur_lane))
        lanes.append(cur_lane)
        prev_p = p
        prev_t = t

    return lanes


def detect_multicue_note_onsets(
    y: np.ndarray,
    sr: int,
    *,
    fmin_hz: float,
    n_bins: int,
    hop_length: int = 512,
    band_low_hz: float = 80.0,
    band_high_hz: float = 5500.0,
    attack_delta: float = 0.032,
    cqt_delta: float = 0.042,
    min_wait_frames: int = 2,
    pitch_step_semitones: float = 1.5,
    silence_ratio: float = 0.12,
    enable_rhythm_grid_fill: bool = True,
    grid: Optional[TempoGrid] = None,
    rhythm_subdivision: int = 8,
    pad_shimmer_guard: bool = False,
    rhythm_fill_strength: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Audio-first multi-cue onset + pitch + sustain-envelope detector for Guitar & Bass.

    Combines 4 acoustic cues so quiet verses, legato riffs, hammer-ons, walking basslines,
    and distorted 8th-note strums are all captured faithfully:
    1. Local-AGC-normalized band-limited spectral-flux attacks (catches quiet verses AND loud choruses).
    2. Half-wave-rectified CQT harmonic flux peaks (catches legato pitch/chord changes with soft pick attack).
    3. Dominant CQT pitch-step transitions (catches smooth fingerstyle bass walks & guitar bends/hammer-ons).
    4. Optional rhythmic 8th-note energy-pulse check during loud compressed distorted strums/chugs.

    Returns:
        (onset_times, cqt_mag, chroma_cqt, rms_times, rms_env, frame_midi_pitch, silence_floor)
    """
    duration = float(len(y)) / float(sr) if sr > 0 else 0.0
    if duration <= 0.1 or float(np.max(np.abs(y))) < 1e-4:
        empty = np.array([], dtype=np.float64)
        z1 = np.zeros((n_bins, 1), dtype=np.float32)
        z12 = np.zeros((12, 1), dtype=np.float32)
        return empty, z1, z12, np.array([0.0]), np.array([0.0]), np.array([60.0]), 0.01

    # 1. Band-limit to the instrument's true musical range
    nyq = 0.5 * sr
    lo = max(20.0, band_low_hz) / nyq
    hi = min(0.97, band_high_hz / nyq)
    try:
        sos = signal.butter(4, [lo, hi], btype="band", output="sos")
        y_band = signal.sosfiltfilt(sos, y).astype(np.float32)
    except Exception:
        y_band = y.astype(np.float32, copy=False)

    # 2. Frame-level RMS envelope + adaptive silence floor
    rms_env = librosa.feature.rms(y=y_band, frame_length=2048, hop_length=hop_length, center=True)[0].astype(np.float64)
    rms_times = librosa.frames_to_time(np.arange(len(rms_env)), sr=sr, hop_length=hop_length).astype(np.float64)
    nonzero_rms = rms_env[rms_env > 1e-4]
    p85_rms = float(np.percentile(nonzero_rms, 85)) if len(nonzero_rms) else 0.01
    p20_rms = float(np.percentile(nonzero_rms, 20)) if len(nonzero_rms) else 0.002
    silence_floor = max(0.006, min(0.035, max(p85_rms * silence_ratio, p20_rms * 1.15)))

    # 3. Local Automatic Gain Control (~1.8s smooth envelope) so quiet verses get the SAME onset sensitivity as choruses!
    win_samples = max(1024, int(round(sr * 1.6)))
    sq = (y_band.astype(np.float64) ** 2)
    kernel_len = max(1, win_samples // 16)
    sq_ds = sq[::16]
    local_pow = np.convolve(sq_ds, np.ones(kernel_len, dtype=np.float64) / float(kernel_len), mode="same")
    local_rms_full = np.interp(
        np.arange(len(y_band), dtype=np.float64),
        np.arange(len(sq_ds), dtype=np.float64) * 16.0,
        np.sqrt(np.maximum(local_pow, 1e-10)),
    )
    agc_floor = max(silence_floor * 0.9, 0.008)
    y_agc = (y_band / np.maximum(local_rms_full, agc_floor)).astype(np.float32)
    # Mute true silence regions so background hiss never fires false onsets
    gate_frames = np.interp(
        np.arange(len(y_band), dtype=np.float64),
        rms_times * float(sr),
        (rms_env >= silence_floor * 0.85).astype(np.float64),
    )
    y_agc *= gate_frames.astype(np.float32)

    # 4. CQT magnitude spectrogram (1 bin per semitone) + chroma
    cqt_mag = np.abs(
        librosa.cqt(
            y=y_band,
            sr=sr,
            hop_length=hop_length,
            fmin=float(fmin_hz),
            n_bins=n_bins,
            bins_per_octave=12,
        )
    ).astype(np.float32)
    n_frames = cqt_mag.shape[1]
    base_midi = float(librosa.hz_to_midi(fmin_hz))

    # Fold CQT bins directly into 12-bin chroma (instant, zero extra CQT pass!)
    chroma_cqt = np.zeros((12, n_frames), dtype=np.float32)
    for b in range(n_bins):
        pc = int(round(base_midi + b)) % 12
        chroma_cqt[pc] += cqt_mag[b]
    ch_max = np.max(chroma_cqt, axis=0, keepdims=True)
    chroma_cqt = np.divide(chroma_cqt, np.maximum(ch_max, 1e-6))

    # Track per-frame dominant MIDI pitch (log-compressed CQT peak smoothed lightly against 1-frame glitches)
    cqt_log = np.log1p(cqt_mag * 12.0)
    # Slight harmonic-product weighting prefers fundamentals over upper octaves for bass/guitar!
    cqt_fund = cqt_log.copy()
    if n_bins > 12:
        cqt_fund[:-12] += 0.35 * cqt_log[12:]
    if n_bins > 19:
        cqt_fund[:-19] += 0.20 * cqt_log[19:]
    dom_bins = np.argmax(cqt_fund, axis=0)
    frame_midi_pitch = base_midi + dom_bins.astype(np.float64)

    # ---- CUE 1: AGC-normalized STFT attack onsets (+ raw onset strength for pad/shimmer verification) ----
    oenv_attack = librosa.onset.onset_strength(y=y_agc, sr=sr, hop_length=hop_length)
    oenv_raw = librosa.onset.onset_strength(y=y_band, sr=sr, hop_length=hop_length)
    frames_c1 = librosa.onset.onset_detect(
        onset_envelope=oenv_attack,
        sr=sr,
        hop_length=hop_length,
        backtrack=True,
        delta=attack_delta,
        wait=min_wait_frames,
    )

    # ---- CUE 2: Half-wave-rectified CQT harmonic flux (catches legato chord/melody changes!) ----
    # Normalize each CQT frame by local RMS so quiet verse chord changes pop just like loud choruses
    cqt_norm = cqt_log / np.maximum(np.mean(cqt_log, axis=0, keepdims=True), 0.15)
    cqt_diff = np.maximum(0.0, np.diff(cqt_norm, axis=1, prepend=cqt_norm[:, :1]))
    cqt_flux = np.mean(cqt_diff, axis=0).astype(np.float64)
    # Zero flux during silence
    n_common = min(len(cqt_flux), len(rms_env))
    cqt_flux[:n_common] *= (rms_env[:n_common] >= silence_floor * 0.85)
    flux_max = float(np.max(cqt_flux)) if len(cqt_flux) else 1.0
    if flux_max > 1e-6:
        cqt_flux_norm = cqt_flux / flux_max
    else:
        cqt_flux_norm = cqt_flux
    frames_c2 = librosa.onset.onset_detect(
        onset_envelope=cqt_flux_norm,
        sr=sr,
        hop_length=hop_length,
        backtrack=False,
        delta=cqt_delta,
        wait=max(2, min_wait_frames),
    )

    # ---- CUE 3: Sustained pitch-step transitions (legato riffs, hammer-ons, walking bass) ----
    # Median-filter 5 frames (~115ms) AND gate by spectral dominance so shimmering overtones
    # inside a single held chord or organ pad NEVER trigger false pitch-flip spam!
    if len(frame_midi_pitch) >= 7:
        smooth_p = signal.medfilt(frame_midi_pitch, kernel_size=5)
    else:
        smooth_p = frame_midi_pitch
    # Per-frame monophonic pitch dominance: top CQT bin vs sum of top-4 bins
    if cqt_mag.shape[0] >= 4:
        top4 = np.partition(cqt_mag, -4, axis=0)[-4:, :]
        dom_ratio = np.max(top4, axis=0) / np.maximum(np.sum(top4, axis=0), 1e-6)
    else:
        dom_ratio = np.ones(n_frames, dtype=np.float32)

    frames_c3: List[int] = []
    last_p_frame = -999
    last_held_p = float(smooth_p[0]) if len(smooth_p) else 60.0
    min_step_frames = max(4, int(round(0.115 * sr / hop_length)))
    dom_thresh = 0.36 if n_bins <= 44 else (0.48 if pad_shimmer_guard else 0.44)
    for fi in range(2, n_common - 2):
        if rms_env[fi] < silence_floor * 1.10:
            last_held_p = float(smooth_p[fi])
            continue
        if float(dom_ratio[fi]) < dom_thresh:
            continue
        cur_p = float(smooth_p[fi])
        delta_p = abs(cur_p - last_held_p)
        # On sustained synth/guitar chords, ignore octave overtone flips when harmonic flux is quiet
        if pad_shimmer_guard and abs(delta_p - 12.0) <= 1.2 and float(cqt_flux_norm[fi]) < 0.14:
            continue
        # Require pitch to settle stably for >= 3 frames (~70ms) AND shift by >= pitch_step_semitones
        if (
            delta_p >= pitch_step_semitones
            and abs(float(smooth_p[fi + 1]) - cur_p) <= 0.5
            and abs(float(smooth_p[fi + 2]) - cur_p) <= 0.5
            and (fi - last_p_frame) >= min_step_frames
        ):
            frames_c3.append(fi)
            last_held_p = cur_p
            last_p_frame = fi

    # Merge Cues 1 + 2 + 3 and filter strictly by active stem RMS (+ shimmer/pad & fade-out tail guards!)
    set_c2 = set(int(x) for x in frames_c2)
    set_c3 = set(frames_c3)
    all_frames = sorted(set(int(x) for x in frames_c1) | set_c2 | set_c3)
    cand_times: List[float] = []
    min_sep_sec = max(0.055, float(min_wait_frames) * float(hop_length) / float(sr))
    p95_rms = float(np.percentile(nonzero_rms, 95)) if len(nonzero_rms) else silence_floor * 3.0
    oenv_p50 = float(np.median(oenv_attack[oenv_attack > 0.01])) if np.any(oenv_attack > 0.01) else 0.15
    raw_oenv_pos = oenv_raw[oenv_raw > 0.01]
    raw_oenv_p50 = float(np.median(raw_oenv_pos)) if len(raw_oenv_pos) else 0.15
    flux_pos = cqt_flux_norm[cqt_flux_norm > 0.01]
    flux_p50 = float(np.median(flux_pos)) if len(flux_pos) else 0.05
    for fi in all_frames:
        if fi < 0 or fi >= len(rms_times):
            continue
        t_cur = float(rms_times[fi])
        # Check short post-onset window (40ms) for real stem energy (handles backtracked attack frame!)
        lo_f = fi
        hi_f = min(len(rms_env), fi + 3)
        post_rms = float(np.max(rms_env[lo_f:hi_f]))
        if post_rms < silence_floor * 0.90:
            continue
        # Synth-pad / phaser-shimmer guard: reject AGC-amplified micro-ripples on steady sustained
        # pads/strings where there is neither a real transient jump NOR a real harmonic/pitch change!
        if pad_shimmer_guard and fi >= 4:
            pre_rms = float(np.mean(rms_env[max(0, fi - 6) : max(1, fi - 1)]))
            loc_raw_att = float(np.max(oenv_raw[max(0, fi - 1) : min(len(oenv_raw), fi + 2)]))
            loc_flux = float(np.max(cqt_flux_norm[max(0, fi - 1) : min(len(cqt_flux_norm), fi + 2)]))
            has_rms_attack = (pre_rms < silence_floor * 1.1) or (post_rms >= pre_rms * 1.22)
            has_strong_transient = loc_raw_att >= raw_oenv_p50 * 1.35
            has_harmonic_change = (fi in set_c2 or fi in set_c3) and loc_flux >= flux_p50 * 1.65
            # Check whether dominant pitch class actually changed across this frame
            prev_ch = chroma_cqt[:, max(0, fi - 5) : max(1, fi - 1)]
            next_ch = chroma_cqt[:, fi : min(n_frames, fi + 5)]
            chroma_cos = 1.0
            if prev_ch.size and next_ch.size:
                v0 = np.mean(prev_ch, axis=1)
                v1 = np.mean(next_ch, axis=1)
                n0, n1 = float(np.linalg.norm(v0)), float(np.linalg.norm(v1))
                if n0 > 1e-5 and n1 > 1e-5:
                    chroma_cos = float(np.dot(v0, v1) / (n0 * n1))
            has_chord_shift = chroma_cos < 0.88
            if not (has_rms_attack or has_strong_transient or has_harmonic_change or has_chord_shift):
                continue
        # Guard against local-AGC amplifying dying chord tails / room hiss in the final 10s of a song!
        if duration > 20.0 and t_cur >= (duration - 10.0):
            pre_rms = float(np.mean(rms_env[max(0, fi - 6) : max(1, fi)]))
            loc_att = float(np.max(oenv_attack[max(0, fi - 1) : min(len(oenv_attack), fi + 2)]))
            is_dying_tail = post_rms <= pre_rms * 1.05 and loc_att < oenv_p50 * 1.15
            if is_dying_tail or post_rms < p95_rms * 0.22:
                continue
        if cand_times and (t_cur - cand_times[-1]) < min_sep_sec:
            continue
        cand_times.append(t_cur)

    # ---- CUE 4: Driving rhythm-grid strum/chug fill during loud compressed distortion ----
    if enable_rhythm_grid_fill and grid is not None and len(rms_times) >= 4:
        rf_str = max(0.5, float(rhythm_fill_strength))
        med_active = float(np.median(nonzero_rms)) if len(nonzero_rms) else silence_floor * 2.0
        loud_thresh = max(silence_floor * (1.8 / rf_str), med_active * (0.72 / rf_str))
        flux_med = float(np.median(cqt_flux_norm[cqt_flux_norm > 0.01])) if np.any(cqt_flux_norm > 0.01) else 0.05
        oenv_med = float(np.median(oenv_attack[oenv_attack > 0.01])) if np.any(oenv_attack > 0.01) else 0.2
        step_ticks = max(120, int(round((4.0 * grid.tpb) / float(rhythm_subdivision))))
        total_ticks = grid.sec_to_tick(duration)

        existing_ticks = sorted(grid.sec_to_tick(t) for t in cand_times)
        extra_times: List[float] = []
        import bisect

        for qt in range(0, max(0, total_ticks - step_ticks), step_ticks):
            # Skip if an onset already exists within +/- 40% of a step
            pos = bisect.bisect_left(existing_ticks, qt)
            near = False
            if pos < len(existing_ticks) and abs(existing_ticks[pos] - qt) < int(step_ticks * 0.45):
                near = True
            if pos > 0 and abs(existing_ticks[pos - 1] - qt) < int(step_ticks * 0.45):
                near = True
            if near:
                continue

            t_slot = _tick_to_sec_grid(grid, qt)
            fi = int(np.searchsorted(rms_times, t_slot))
            if fi < 1 or fi >= n_common - 1:
                continue
            loc_rms = float(np.max(rms_env[max(0, fi - 1) : min(n_common, fi + 2)]))
            if loc_rms < loud_thresh:
                continue
            loc_oenv = float(np.max(oenv_attack[max(0, fi - 1) : min(len(oenv_attack), fi + 2)]))
            loc_flux = float(np.max(cqt_flux_norm[max(0, fi - 1) : min(len(cqt_flux_norm), fi + 2)]))
            # Require genuine transient crest over surrounding window (never chop smooth held synth pads!)
            if pad_shimmer_guard:
                loc_raw = float(np.max(oenv_raw[max(0, fi - 1) : min(len(oenv_raw), fi + 2)]))
                win_raw = float(np.mean(oenv_raw[max(0, fi - 8) : min(len(oenv_raw), fi + 9)])) + 1e-6
                if loc_raw < max(raw_oenv_p50 * (1.45 / rf_str), win_raw * (1.40 / rf_str)):
                    continue
            # Only fill if BOTH attack AND harmonic flux are clearly above median (keeps held ballad chords sustained!)
            if loc_oenv >= oenv_med * (1.25 / rf_str) and loc_flux >= flux_med * (1.15 / rf_str):
                extra_times.append(t_slot)
                bisect.insort(existing_ticks, qt)

        if extra_times:
            cand_times = sorted(cand_times + extra_times)

    return (
        np.asarray(cand_times, dtype=np.float64),
        cqt_mag,
        chroma_cqt,
        rms_times,
        rms_env,
        frame_midi_pitch,
        silence_floor,
    )


def snap_onsets_to_grid(onset_times: Sequence[float], grid: TempoGrid, subdivision: int = 16) -> List[int]:
    """Quantise onsets to 16ths after removing how far this player steadily sits off the drums' grid.

    Detected onsets start a little before the audible attack, and players lean ahead of or behind the
    beat. Uncorrected, a 40 ms lead at 100 BPM puts every note halfway between two 16ths and the
    rounding becomes a coin toss. The lean is measured per ~16 s so it may change between sections.
    """
    ticks = np.array([_sec_to_tick_exact(grid, float(t)) for t in onset_times])
    step = 4.0 * grid.tpb / subdivision
    if len(ticks) == 0:
        return []
    out = np.zeros(len(ticks), dtype=int)
    times = np.asarray(onset_times, dtype=float)
    for i in range(0, len(ticks), 16):
        block = slice(i, i + 16)
        centre = float(np.median(times[block]))
        near = np.abs(times - centre) <= 8.0
        lean = _steady_lean(ticks[near], step)
        out[block] = np.maximum(0, np.round((ticks[block] - lean) / step) * step).astype(int)
    return [int(t) for t in out]


def _steady_lean(ticks: np.ndarray, step: float) -> float:
    """Common offset (ticks) of these onsets from the grid, or 0 if they share none."""
    if len(ticks) < 12:
        return 0.0
    # 8ths first: a lean beyond half a 16th is ambiguous when measured on 16ths
    for span in (2.0 * step, step):
        z = np.mean(np.exp(2j * np.pi * ticks / span))
        if abs(z) >= 0.45:
            lean = float(np.angle(z) / (2 * np.pi) * span)
            return lean if abs(lean) <= 0.75 * step else 0.0
    return 0.0


def _sec_to_tick_exact(grid: TempoGrid, sec: float) -> float:
    t0, tick0, bpm = grid.anchors[0]
    for a_t, a_tick, a_bpm in grid.anchors:
        if sec < a_t:
            break
        t0, tick0, bpm = a_t, a_tick, a_bpm
    return tick0 + (sec - t0) * bpm / 60.0 * grid.tpb


def _tick_to_sec_grid(grid: TempoGrid, target_tick: int) -> float:
    """Invert TempoGrid.sec_to_tick accurately via piecewise anchor segments."""
    if target_tick <= 0:
        return 0.0
    anchors = grid.anchors
    for idx in range(len(anchors)):
        t_a, tick_a, bpm_a = anchors[idx]
        if idx + 1 < len(anchors):
            _, tick_b, _ = anchors[idx + 1]
            if target_tick < tick_b:
                sec_per_tick = 60.0 / (bpm_a * float(grid.tpb))
                return float(t_a) + (target_tick - tick_a) * sec_per_tick
        else:
            sec_per_tick = 60.0 / (bpm_a * float(grid.tpb))
            return float(t_a) + (target_tick - tick_a) * sec_per_tick
    return 0.0


# Ergonomic GHWT / Rock Band 2-note power/dyad grips (never awkward G+O [0,4] stretches!)
_ERGONOMIC_2NOTE_GRIPS: List[Tuple[int, int]] = [
    (0, 2),  # G+Y (home power chord)
    (1, 3),  # R+B
    (2, 4),  # Y+O
    (1, 2),  # R+Y
    (2, 3),  # Y+B
    (3, 4),  # B+O
    (0, 1),  # G+R
]

# Strictly pitch-ordered ergonomic 2-note grip ladder (lowest fretboard height -> highest)
# Used so stepping chord progressions (descending OR ascending) move monotonically across the neck!
_ORDERED_2NOTE_GRIPS: List[Tuple[int, int]] = [
    (0, 1),  # 0: G+R (height 0.5 — lowest)
    (0, 2),  # 1: G+Y (height 1.0)
    (1, 2),  # 2: R+Y (height 1.5)
    (1, 3),  # 3: R+B (height 2.0)
    (2, 3),  # 4: Y+B (height 2.5)
    (2, 4),  # 5: Y+O (height 3.0)
    (3, 4),  # 6: B+O (height 3.5 — highest)
]

# Ergonomic 3-note full chord climaxes (strictly Harmonix/RBN legal — NEVER awkward G+Y+O or G+O stretches!)
_CLIMAX_3NOTE_MAP: Dict[Tuple[int, int], Tuple[int, int, int]] = {
    (0, 2): (0, 1, 2),  # G+R+Y (comfortable rock power climax)
    (1, 3): (1, 2, 3),  # R+Y+B
    (2, 4): (2, 3, 4),  # Y+B+O
    (1, 2): (0, 1, 2),  # G+R+Y
    (2, 3): (1, 2, 3),  # R+Y+B
    (3, 4): (2, 3, 4),  # Y+B+O
    (0, 1): (0, 1, 2),  # G+R+Y
}

_KEY_ROOT_MAP: Dict[str, int] = {
    "C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3,
    "E": 4, "F": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8,
    "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11, "H": 11,
}


def build_song_chord_voicing_map(
    blueprint: SongBlueprint,
    detected_chords: Sequence[Tuple[int, str]],
) -> Dict[Tuple[int, str], Tuple[int, int]]:
    """Build a song-wide consistent chord -> ergonomic 2-note GHWT fret grip map.

    Every occurrence of the same musical chord (e.g. Em, D, Am, C, G) maps to ONE
    consistent, ergonomically playable grip ordered cleanly relative to the song's key tonic,
    just like hand-authored GHWT / Fretformer 3 charts.
    """
    # 1. Resolve song tonic pitch class (blueprint.key -> first chord -> most frequent audio chord)
    tonic_pc: Optional[int] = None
    if blueprint.key:
        k_clean = blueprint.key.strip().rstrip("m")
        tonic_pc = _KEY_ROOT_MAP.get(k_clean)
    if tonic_pc is None and blueprint.chords_flat:
        tonic_pc = int(blueprint.chords_flat[0].root_midi) % 12
    if tonic_pc is None and detected_chords:
        counts: Dict[int, int] = {}
        for r, _ in detected_chords:
            counts[r % 12] = counts.get(r % 12, 0) + 1
        tonic_pc = max(counts.items(), key=lambda kv: kv[1])[0]
    if tonic_pc is None:
        tonic_pc = 0

    # 2. Rank unique chords by frequency (tab chords + detected audio chords)
    freq: Dict[Tuple[int, str], int] = {}
    for ch in blueprint.chords_flat:
        q = "min" if ch.quality == "min" else "maj"
        key = (int(ch.root_midi) % 12, q)
        freq[key] = freq.get(key, 0) + 3
    for r, q in detected_chords:
        key = (int(r) % 12, "min" if q == "min" else "maj")
        freq[key] = freq.get(key, 0) + 1

    # Preferred ergonomic grip by semitone interval above tonic
    interval_pref: Dict[int, Tuple[int, int]] = {
        0: (0, 2),   # Tonic -> G+Y
        1: (0, 1),   # bII -> G+R
        2: (0, 1),   # II -> G+R
        3: (1, 3),   # bIII -> R+B
        4: (1, 3),   # III -> R+B
        5: (2, 4),   # IV -> Y+O
        6: (2, 3),   # #IV -> Y+B
        7: (2, 3),   # V -> Y+B
        8: (1, 2),   # bVI -> R+Y
        9: (1, 2),   # VI -> R+Y
        10: (3, 4),  # bVII -> B+O
        11: (3, 4),  # VII -> B+O
    }

    # Assign unique grips to top chords first so the core progression has distinct shapes!
    voicing_map: Dict[Tuple[int, str], Tuple[int, int]] = {}
    used_grips: Set[Tuple[int, int]] = set()
    ranked_chords = sorted(freq.items(), key=lambda kv: (-kv[1], (kv[0][0] - tonic_pc) % 12))

    for chord_key, _ in ranked_chords:
        root_pc, _ = chord_key
        interval = (root_pc - tonic_pc) % 12
        pref = interval_pref.get(interval, (1, 3))
        if pref not in used_grips or len(used_grips) >= len(_ERGONOMIC_2NOTE_GRIPS):
            chosen = pref
        else:
            # Pick nearest unused ergonomic grip by average fret height
            pref_center = 0.5 * (pref[0] + pref[1])
            unused = [g for g in _ERGONOMIC_2NOTE_GRIPS if g not in used_grips]
            chosen = min(unused, key=lambda g: abs(0.5 * (g[0] + g[1]) - pref_center))
        voicing_map[chord_key] = chosen
        used_grips.add(chosen)

    return voicing_map


def extract_low_register_bass_track(
    cqt_mag: np.ndarray,
    base_midi: float = 40.0,
    sr: int = 22050,
    hop_length: int = 512,
    n_low_bins: int = 19,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Track the sustained low-register harmonic bass voice (E2..Bb3) & 12-bin bass chroma.

    Uses multiplicative upper-octave reinforcement (`low * (1 + 0.18 * oct_above)`) so genuine
    fundamentals get boosted while silent lower octaves NEVER trigger subharmonic ghosts, plus
    a ~0.26s causal decay envelope so bass notes remain anchored across fingerpicked arpeggios
    (e.g. `Dm -> Dm(maj7)/C# -> Dm7/C -> Dm6/B -> Gm6/Bb -> A7`).

    Returns:
        `(bass_midi_per_frame, low_chroma_12xT, smooth_low_scored_BxT)`
    """
    n_bins, n_frames = cqt_mag.shape
    if n_frames == 0 or n_bins == 0:
        z_low = np.zeros((max(1, n_low_bins), max(1, n_frames)), dtype=np.float64)
        return (
            np.full(max(1, n_frames), base_midi + 10.0, dtype=np.float64),
            np.zeros((12, max(1, n_frames)), dtype=np.float32),
            z_low,
        )

    hi_bin = min(n_bins, max(1, int(n_low_bins)))
    cqt_log = np.log1p(np.maximum(0.0, cqt_mag) * 12.0).astype(np.float64)
    low = cqt_log[:hi_bin].copy()
    if n_bins >= hi_bin + 12:
        low *= (1.0 + 0.18 * cqt_log[12 : 12 + hi_bin])

    # Causal decay (~260ms half-life) keeps a plucked bass string alive under upper arpeggios
    fps = float(sr) / float(max(1, hop_length))
    alpha = float(math.exp(-math.log(2.0) / max(1.0, 0.26 * fps)))
    smooth_low = np.empty_like(low)
    smooth_low[:, 0] = low[:, 0]
    for i in range(1, n_frames):
        smooth_low[:, i] = np.maximum(low[:, i], alpha * smooth_low[:, i - 1])

    # Mild bass-register preference favors guitar bass strings (E2..F3) over upper arpeggio strings
    weights = np.linspace(1.10, 0.78, hi_bin, dtype=np.float64)[:, None]
    scored = smooth_low * weights
    dom_bins = np.argmax(scored, axis=0)
    bass_midi = base_midi + dom_bins.astype(np.float64)
    if n_frames >= 7:
        bass_midi = signal.medfilt(bass_midi, kernel_size=5).astype(np.float64)

    # Fold low-register energy into normalized 12-bin bass chroma for slash/walking-bass fingerprinting
    low_chroma = np.zeros((12, n_frames), dtype=np.float32)
    for b in range(hi_bin):
        pc = int(round(base_midi + b)) % 12
        low_chroma[pc] += smooth_low[b].astype(np.float32)
    lc_max = np.max(low_chroma, axis=0, keepdims=True)
    low_chroma = np.divide(low_chroma, np.maximum(lc_max, 1e-6))
    return bass_midi, low_chroma, scored


def smooth_beat_harmonic_bass(
    event_ticks: Sequence[int],
    raw_bass_midi: Sequence[float],
    tpb: int = 480,
    low_scored: Optional[np.ndarray] = None,
    grid: Optional[TempoGrid] = None,
    base_midi: float = 40.0,
    sr: int = 22050,
    hop_length: int = 512,
) -> List[float]:
    """Compute discrete, jitter-free beat-level bass/chord anchor pitches for every event.

    When `low_scored` + `grid` are supplied, integrates the low-register CQT energy across each
    full beat window (never interpolating fake fractional notes between discrete pitches!), and
    suppresses isolated 1-beat arpeggio/subharmonic blips so stepping chord progressions stay
    clean and monotonic (`D3 -> C#3 -> C3 -> B2 -> Bb2 -> A2`).
    """
    n = len(event_ticks)
    if n == 0:
        return []
    arr = np.asarray(raw_bass_midi, dtype=np.float64)
    if n < 3:
        return [float(round(x)) for x in arr]

    beat_to_idxs: Dict[int, List[int]] = {}
    for idx, tk in enumerate(event_ticks):
        b_idx = int(tk // max(1, tpb))
        beat_to_idxs.setdefault(b_idx, []).append(idx)

    beat_keys = sorted(beat_to_idxs.keys())
    beat_val: Dict[int, float] = {}
    n_frames = low_scored.shape[1] if low_scored is not None else 0

    for bk in beat_keys:
        if low_scored is not None and grid is not None and n_frames > 0:
            t0 = _tick_to_sec_grid(grid, bk * tpb)
            t1 = _tick_to_sec_grid(grid, (bk + 1) * tpb)
            f0 = max(0, min(n_frames - 1, librosa.time_to_frames(t0, sr=sr, hop_length=hop_length)))
            f1 = max(f0 + 1, min(n_frames, librosa.time_to_frames(t1, sr=sr, hop_length=hop_length)))
            prof = np.mean(low_scored[:, f0:f1], axis=1)
            beat_val[bk] = float(base_midi + int(np.argmax(prof)))
        else:
            # Discrete lower-register representative (never interpolates between two different pitches!)
            vals = sorted(int(round(arr[i])) for i in beat_to_idxs[bk])
            beat_val[bk] = float(vals[len(vals) // 4])

    # Pass 1: Suppress isolated 1-beat spikes when neighboring beats are close or form a smooth step!
    cleaned: Dict[int, float] = dict(beat_val)
    for bi in range(1, len(beat_keys) - 1):
        b_prev, b_cur, b_next = beat_keys[bi - 1], beat_keys[bi], beat_keys[bi + 1]
        if (b_cur - b_prev) <= 2 and (b_next - b_cur) <= 2:
            v_prev, v_cur, v_next = cleaned[b_prev], beat_val[b_cur], beat_val[b_next]
            # Isolated jump >= 3 semitones away from BOTH neighbors while neighbors are within <= 2 semitones
            if abs(v_prev - v_next) <= 2.0 and abs(v_cur - v_prev) >= 3.0 and abs(v_cur - v_next) >= 3.0:
                cleaned[b_cur] = v_prev
            # Isolated octave/fifth upper-arpeggio spike at the end of a bar before a downward step
            elif v_cur >= v_prev + 4.0 and v_next <= v_prev:
                cleaned[b_cur] = v_prev

    return [float(cleaned[int(tk // max(1, tpb))]) for tk in event_ticks]


def assign_correlated_chord_grips(
    chord_events: Sequence[Tuple[int, float, float, int, str]],
    blueprint: Optional[SongBlueprint] = None,
) -> Tuple[List[Tuple[int, int]], Dict[Tuple[int, int, str], Tuple[int, int]]]:
    """Map chord events `(tick, t_sec, bass_midi, root_pc, quality)` to pitch-correlated, recurring grips.

    Guarantees:
    1. **Pitch-Correlated & Linked:** Uses continuous `bass_midi` (NEVER modulo-12 tonic wraparound!),
       so descending stepping progressions (`D3 -> C#3 -> C3 -> B2 -> Bb2 -> A2` or `Em -> D -> C -> B`)
       step monotonically DOWN the fretboard and ascending progressions step monotonically UP!
    2. **Song-Wide Recurring Consistency:** Every occurrence of the same harmonic identity
       `(bass_midi_int, root_pc, quality)` shares the same canonical ergonomic grip from
       `_ORDERED_2NOTE_GRIPS` (7 strictly ascending grips, zero `G+O` stretches).
    3. **Local Step-Direction Guarantee:** On consecutive chord transitions (`dt <= 3.0s`), a real
       semitone/whole-tone bass step DOWN moves to a lower grip and a step UP moves to a higher grip.
    """
    n = len(chord_events)
    if n == 0:
        return [], {}

    bass_arr = np.array([float(e[2]) for e in chord_events], dtype=np.float64)
    b_lo = float(np.percentile(bass_arr, 10))
    b_hi = float(np.percentile(bass_arr, 90))
    span = max(5.0, b_hi - b_lo)

    def _pitch_to_ladder_idx(midi_val: float) -> int:
        u = (midi_val - b_lo) / span
        return max(0, min(len(_ORDERED_2NOTE_GRIPS) - 1, int(round(u * float(len(_ORDERED_2NOTE_GRIPS) - 1)))))

    # 1. Build song-wide canonical ladder index per distinct harmonic bass/chord identity
    by_hkey: Dict[Tuple[int, int, str], List[float]] = {}
    for _, _, bm, rpc, qual in chord_events:
        q = "min" if qual == "min" else "maj"
        hk = (int(round(bm)), int(rpc) % 12, q)
        by_hkey.setdefault(hk, []).append(float(bm))

    # Order distinct bass notes cleanly across the 7-step ergonomic ladder
    canon_idx: Dict[Tuple[int, int, str], int] = {}
    for hk, vals in by_hkey.items():
        canon_idx[hk] = _pitch_to_ladder_idx(float(np.median(vals)))

    # 2. Walk chord progression enforcing smooth monotonic stepping & run headroom!
    # First compress consecutive equal-bass runs into harmonic segments so we know how many
    # downward/upward steps lie ahead (prevents a 5-step descent from starting at fret 2 and
    # bottoming out on Green halfway through the staircase!).
    seg_bass: List[float] = []
    seg_time: List[float] = []
    seg_hk: List[Tuple[int, int, str]] = []
    event_to_seg: List[int] = []
    for i, (_, t_sec, bm, rpc, qual) in enumerate(chord_events):
        q = "min" if qual == "min" else "maj"
        hk = (int(round(bm)), int(rpc) % 12, q)
        if not seg_bass or (t_sec - seg_time[-1]) > 3.0 or abs(float(bm) - seg_bass[-1]) >= 0.75:
            seg_bass.append(float(bm))
            seg_time.append(float(t_sec))
            seg_hk.append(hk)
        else:
            seg_time[-1] = float(t_sec)
        event_to_seg.append(len(seg_bass) - 1)

    # Precompute lookahead monotonic run lengths (steps down / steps up from each segment)
    n_seg = len(seg_bass)
    down_run = [0] * n_seg
    up_run = [0] * n_seg
    for s in range(n_seg - 2, -1, -1):
        if (seg_time[s + 1] - seg_time[s]) <= 4.0:
            db = seg_bass[s + 1] - seg_bass[s]
            if db <= -0.75:
                down_run[s] = down_run[s + 1] + 1
            elif db >= 0.75:
                up_run[s] = up_run[s + 1] + 1

    max_gi = len(_ORDERED_2NOTE_GRIPS) - 1
    seg_grips: List[int] = []
    for s in range(n_seg):
        bm = seg_bass[s]
        base_idx = canon_idx[seg_hk[s]]
        if s == 0 or (seg_time[s] - seg_time[s - 1]) > 3.5:
            idx = base_idx
            # Give a multi-step descending or ascending staircase enough neck headroom!
            if down_run[s] >= 3 and idx < min(max_gi, down_run[s]):
                idx = min(max_gi, down_run[s])
            elif up_run[s] >= 3 and idx > max(0, max_gi - up_run[s]):
                idx = max(0, max_gi - up_run[s])
        else:
            prev_idx = seg_grips[s - 1]
            delta_bm = bm - seg_bass[s - 1]
            if delta_bm <= -0.75:
                # Stepping DOWN: guarantee downward step, and if a long descent continues, step smoothly by 1
                if down_run[s] >= 2 and abs(delta_bm) <= 2.5:
                    idx = max(0, prev_idx - 1)
                else:
                    idx = base_idx if base_idx < prev_idx else max(0, prev_idx - 1)
                    if (prev_idx - idx) > 2 and abs(delta_bm) <= 2.5:
                        idx = max(0, prev_idx - 1)
            elif delta_bm >= 0.75:
                # Stepping UP: if starting a fresh long descending staircase from a high jump (e.g. A2 -> D3),
                # land high enough for the entire upcoming descent!
                if down_run[s] >= 3:
                    idx = max(min(max_gi, prev_idx + 1), min(max_gi, down_run[s]))
                elif up_run[s] >= 2 and abs(delta_bm) <= 2.5:
                    idx = min(max_gi, prev_idx + 1)
                else:
                    idx = base_idx if base_idx > prev_idx else min(max_gi, prev_idx + 1)
                    if (idx - prev_idx) > 2 and abs(delta_bm) <= 2.5:
                        idx = min(max_gi, prev_idx + 1)
            else:
                idx = prev_idx
        seg_grips.append(max(0, min(max_gi, idx)))

    chosen_indices: List[int] = [seg_grips[event_to_seg[i]] for i in range(n)]

    # 3. Stabilize canonical map with the most frequently chosen ladder index per harmonic key
    hk_votes: Dict[Tuple[int, int, str], Dict[int, int]] = {}
    for (_, _, bm, rpc, qual), gi in zip(chord_events, chosen_indices):
        q = "min" if qual == "min" else "maj"
        hk = (int(round(bm)), int(rpc) % 12, q)
        hk_votes.setdefault(hk, {})[gi] = hk_votes.get(hk, {}).get(gi, 0) + 1
    canon_grip_map: Dict[Tuple[int, int, str], Tuple[int, int]] = {
        hk: _ORDERED_2NOTE_GRIPS[max(votes.items(), key=lambda kv: kv[1])[0]]
        for hk, votes in hk_votes.items()
    }

    return [_ORDERED_2NOTE_GRIPS[idx] for idx in chosen_indices], canon_grip_map


def correlate_single_lanes_with_chords(
    lanes: Sequence[int],
    pitches_midi: Sequence[float],
    bass_midi: Sequence[float],
    event_grips: Sequence[Tuple[int, int]],
) -> List[int]:
    """Correlate single-note arpeggio/riff lanes with the active chord grip's register.

    Prevents single notes inside an arpeggiated chord progression from staying frozen on one lane
    or fighting the stepping chord grips: bass-register plucks lock onto `grip[0]` while upper
    arpeggio tones step proportionally above it, moving down/up TOGETHER with the chords!
    """
    out: List[int] = []
    for lane, p, bm, grip in zip(lanes, pitches_midi, bass_midi, event_grips):
        rel_semi = float(p) - float(bm)
        lo_fret, hi_fret = grip[0], grip[1]
        if abs(rel_semi) <= 2.5:
            # Bass/root pluck of the current chord -> anchor directly to the chord's root fret!
            out.append(lo_fret)
        elif 2.5 < rel_semi <= 14.0:
            # Mid chord tone / arpeggio inside this chord -> step smoothly between grip's upper fret & +1
            if rel_semi <= 7.5:
                out.append(hi_fret)
            else:
                out.append(min(4, max(hi_fret, hi_fret + 1 if hi_fret < 4 else hi_fret)))
        else:
            # High lead melody / solo note far above bass -> preserve melodic contour smoothly
            out.append(max(0, min(4, int(lane))))
    return out


def detect_phrase_meter(beat_vecs: np.ndarray) -> int:
    """Auto-detect whether a song's repeating harmonic phrasing groups in 3 beats (3/4, 6/8) or 4 beats (4/4)."""
    n_beats = beat_vecs.shape[0]
    if n_beats < 16:
        return 4

    def _lag_mean(lags: Sequence[int]) -> float:
        vals: List[float] = []
        for lag in lags:
            if lag < n_beats - 2:
                sims = np.sum(beat_vecs[:-lag] * beat_vecs[lag:], axis=1)
                active = sims > 0.05
                if np.any(active):
                    vals.append(float(np.mean(sims[active])))
        return float(np.mean(vals)) if vals else 0.0

    # Compare pure 3-beat phrasing (lags 3, 6, 9, 18) vs pure 4-beat phrasing (lags 4, 8, 16)
    score_3 = _lag_mean((3, 6, 9, 18))
    score_4 = _lag_mean((4, 8, 16))
    return 3 if (score_3 > 0.45 and score_3 > score_4 * 1.04) else 4


def enforce_structural_pattern_consistency(
    expert_notes: List[NoteEvent],
    chroma_cqt: np.ndarray,
    rms_env: np.ndarray,
    rms_times: np.ndarray,
    grid: TempoGrid,
    sr: int = 22050,
    hop_length: int = 512,
    sim_threshold: float = 0.82,
    low_chroma: Optional[np.ndarray] = None,
) -> Tuple[List[NoteEvent], int]:
    """Fretformer-3-inspired meter-aware & phase-invariant whole-song recurring pattern lock.

    Works identically well on BOTH 4/4 rock songs AND 3/4 waltz / 6/8 folk songs (like Jim Croce's
    *Time in a Bottle*) and handles recurring intros/verses/choruses even after odd pickups:
    - Computes per-beat harmonic+bass fingerprints (24-dim when `low_chroma` is supplied so
      stepping bass lines like `Dm -> Dm/C# -> Dm/C -> Dm/B` have crisp distinct fingerprints!).
    - Auto-detects 3-beat vs 4-beat natural phrasing (`detect_phrase_meter`).
    - Matches BOTH bar-aligned repeating 4-bar/2-bar/1-bar sections AND beat-phase-invariant
      repeating phrases (6, 8, 12 beats at any beat offset!) so recurring riffs & chord
      progressions lock to the exact same canonical fret grips & patterns every time they return.
    """
    if not expert_notes or chroma_cqt.shape[1] < 8:
        return expert_notes, 0

    tpb = grid.tpb
    max_tick = max(n.end_tick for n in expert_notes)
    n_beats = max(1, (max_tick // tpb) + 1)
    if n_beats < 8:
        return expert_notes, 0

    # 1. Build separate normalized full-chroma (12-dim) and low-register bass-chroma (12-dim) per beat.
    #    Keeping them separate prevents descending slash-chord progressions sharing upper tones
    #    (e.g. Dm -> Dm/C# -> Dm/C -> Dm/B) from falsely matching each other as identical repeats!
    use_low = low_chroma is not None and low_chroma.shape[1] >= 8
    full_vecs = np.zeros((n_beats, 12), dtype=np.float64)
    low_vecs = np.zeros((n_beats, 12), dtype=np.float64)
    beat_rms = np.zeros(n_beats, dtype=np.float64)
    n_ch_frames = chroma_cqt.shape[1]
    n_lc_frames = low_chroma.shape[1] if use_low and low_chroma is not None else 0

    for bt in range(n_beats):
        t0 = _tick_to_sec_grid(grid, bt * tpb)
        t1 = _tick_to_sec_grid(grid, (bt + 1) * tpb)
        if t1 <= t0 + 0.03:
            continue
        r0 = int(np.searchsorted(rms_times, t0, side="left"))
        r1 = min(len(rms_env), max(r0 + 1, int(np.searchsorted(rms_times, t1, side="right"))))
        beat_rms[bt] = float(np.mean(rms_env[r0:r1])) if r1 > r0 else 0.0
        f0 = max(0, min(n_ch_frames - 1, librosa.time_to_frames(t0, sr=sr, hop_length=hop_length)))
        f1 = max(f0 + 1, min(n_ch_frames, librosa.time_to_frames(t1, sr=sr, hop_length=hop_length)))
        fv = np.mean(chroma_cqt[:, f0:f1], axis=1)
        fn = float(np.linalg.norm(fv))
        if fn > 1e-6:
            full_vecs[bt] = fv / fn
        if use_low and low_chroma is not None:
            lf0 = max(0, min(n_lc_frames - 1, f0))
            lf1 = max(lf0 + 1, min(n_lc_frames, f1))
            lv = np.mean(low_chroma[:, lf0:lf1], axis=1)
            ln = float(np.linalg.norm(lv))
            if ln > 1e-6:
                low_vecs[bt] = lv / ln

    # Combined normalized fingerprint for meter detection
    if use_low:
        comb = np.hstack([full_vecs, low_vecs])
        cnorm = np.linalg.norm(comb, axis=1, keepdims=True)
        beat_vecs = np.divide(comb, np.maximum(cnorm, 1e-6))
    else:
        beat_vecs = full_vecs

    # Auto-detect 3-beat vs 4-beat bar grouping!
    beats_per_bar = detect_phrase_meter(beat_vecs)
    bar_ticks = beats_per_bar * tpb
    n_bars = max(1, (max_tick // bar_ticks) + 1)

    # 2. Group expert notes by beat -> tick -> NoteEvents (for both bar-level and beat-phase-invariant locks)
    by_beat: Dict[int, Dict[int, List[NoteEvent]]] = {}
    other_events: List[NoteEvent] = []
    for n in expert_notes:
        if 96 <= n.pitch <= 100:
            bt = n.start_tick // tpb
            by_beat.setdefault(bt, {}).setdefault(n.start_tick, []).append(n)
        else:
            other_events.append(n)

    # 3. Compute BOTH full-harmony AND bass-voice cosine similarity matrices (fast BLAS gemm!)
    full_sim = full_vecs @ full_vecs.T
    low_sim = (low_vecs @ low_vecs.T) if use_low else full_sim
    # Effective similarity is the minimum of full harmony and bass voice so distinct bass steps NEVER collide!
    beat_sim = np.minimum(full_sim, low_sim) if use_low else full_sim
    med_beat_rms = float(np.median(beat_rms[beat_rms > 0.005])) if np.any(beat_rms > 0.005) else 0.02
    canonical_beat_for: Dict[int, Tuple[int, float]] = {}  # beat_b -> (canon_beat_a, match_sim)
    units_locked = 0

    def _beat_rms_ok(a: int, b: int, length: int, lo: float = 0.55, hi: float = 1.85) -> bool:
        ra = float(np.mean(beat_rms[a : a + length]))
        rb = float(np.mean(beat_rms[b : b + length]))
        if ra < med_beat_rms * 0.30 or rb < med_beat_rms * 0.30:
            return False
        ratio = rb / max(ra, 1e-5)
        return lo <= ratio <= hi

    # Helper to compute mean cosine similarity and robust low-tail similarity of a phrase of `L` beats.
    # For multi-bar phrases (8-16 beats), using the 15th percentile instead of strict min prevents one noisy
    # beat (drum fill, slide, breath) from vetoing an otherwise obvious recurring chord progression lock.
    def _phrase_sim(a: int, b: int, L: int) -> Tuple[float, float, float]:
        diag = [float(beat_sim[a + k, b + k]) for k in range(L)]
        mean_v = sum(diag) / float(L)
        min_v = min(diag)
        tail_v = float(np.percentile(diag, 15)) if L >= 8 else min_v
        return mean_v, tail_v, min_v

    # Pass 3a: Long recurring phrases (4 bars = 12 or 16 beats; phase-invariant across ANY beat offset!)
    phrase_lengths = [4 * beats_per_bar, 2 * beats_per_bar]
    if beats_per_bar == 3:
        phrase_lengths.append(beats_per_bar)  # 3-beat waltz bar repeat
    else:
        phrase_lengths.append(beats_per_bar)  # 4-beat bar repeat

    for L in phrase_lengths:
        if n_beats < 2 * L:
            continue
        is_long = L >= 2 * beats_per_bar
        mean_thr = max(0.76, sim_threshold - 0.04) if L >= 4 * beats_per_bar else (sim_threshold if is_long else max(0.88, sim_threshold + 0.05))
        min_thr = max(0.62, sim_threshold - 0.16) if L >= 4 * beats_per_bar else max(0.70, sim_threshold - 0.10)
        # Step by beats_per_bar for short 1-bar repeats, or by 1 beat for phase-invariant multi-bar phrases!
        step_b = 1 if is_long else beats_per_bar
        b = L
        while b <= n_beats - L:
            # Skip if already mostly locked
            if sum(1 for k in range(L) if (b + k) in canonical_beat_for) > L // 2:
                b += step_b
                continue
            if not any((b + k) in by_beat for k in range(L)):
                b += step_b
                continue
            if float(np.mean(beat_rms[b : b + L])) < med_beat_rms * 0.30:
                b += step_b
                continue

            best_a = -1
            best_sim = 0.0
            # For 1-bar immediate repeats, only check immediate prior 1..2 bars
            if not is_long:
                cand_as = [b - L, b - 2 * L]
            else:
                cand_as = range(0, b - L + 1)

            for a in cand_as:
                if a < 0 or not any((a + k) in by_beat for k in range(L)):
                    continue
                if not _beat_rms_ok(a, b, L, 0.35 if is_long else 0.65, 2.85 if is_long else 1.55):
                    continue
                mean_s, tail_s, min_s = _phrase_sim(a, b, L)
                if mean_s >= mean_thr and tail_s >= min_thr and min_s >= 0.35 and mean_s > best_sim:
                    best_sim = mean_s
                    best_a = a

            if best_a >= 0:
                for k in range(L):
                    if (b + k) not in canonical_beat_for and (b + k) in by_beat and (best_a + k) in by_beat:
                        root_a = canonical_beat_for.get(best_a + k, (best_a + k, 1.0))[0]
                        canonical_beat_for[b + k] = (root_a, float(beat_sim[best_a + k, b + k]))
                        units_locked += 1
                b += L  # Jump past matched phrase cleanly
            else:
                b += step_b

    if not canonical_beat_for:
        return expert_notes, 0

    # 4. Rebuild repeated beats/phrases:
    #    Preserve Beat b's real Flow 1 timing & dot/sustain durations while locking every hit's
    #    fret pitches/grips to the canonical beat so recurring riffs & choruses play identically
    #    without ever truncating multi-beat sustains!
    rebuilt: List[NoteEvent] = list(other_events)

    for bt in sorted(by_beat.keys()):
        hits_b = by_beat[bt]
        match_info = canonical_beat_for.get(bt)
        if match_info is None or match_info[0] not in by_beat:
            for plist in hits_b.values():
                rebuilt.extend(plist)
            continue

        canon_bt, _ = match_info
        canon_hits = by_beat[canon_bt]
        canon_rel: List[Tuple[int, List[int]]] = sorted(
            (t - canon_bt * tpb, sorted(n.pitch for n in plist))
            for t, plist in canon_hits.items()
        )
        for tick_b, plist_b in sorted(hits_b.items()):
            rel_b = tick_b - bt * tpb
            dur_b = max(n.end_tick - n.start_tick for n in plist_b)
            vel_b = plist_b[0].velocity
            best_pitches: Optional[List[int]] = None
            best_dt = max(121, (tpb // 4) + 1)
            for rel_a, pitches_a in canon_rel:
                dt = abs(rel_a - rel_b)
                if dt < best_dt:
                    best_dt = dt
                    best_pitches = pitches_a
            if best_pitches is not None:
                for p in best_pitches:
                    rebuilt.append(NoteEvent(tick_b, tick_b + dur_b, p, vel_b))
            else:
                rebuilt.extend(plist_b)

    return rebuilt, max(1, units_locked // max(1, beats_per_bar))


def build_hopo_and_strum_markers(
    expert_notes: Sequence[NoteEvent],
    legato_ticks: Set[int],
    hard_attack_ticks: Set[int],
    hopo_style: str = "auto",
    hopo_boost: float = 1.0,
) -> List[NoteEvent]:
    """Emit authentic GHWT/RB Force HOPO (Note 101) and Force Strum (Note 102) markers on Expert."""
    by_tick: Dict[int, List[NoteEvent]] = {}
    for n in expert_notes:
        if 96 <= n.pitch <= 100:
            by_tick.setdefault(n.start_tick, []).append(n)
    sorted_ticks = sorted(by_tick.keys())
    if len(sorted_ticks) < 2:
        return []

    markers: List[NoteEvent] = []
    style = str(hopo_style or "auto").lower()
    hb = max(0.5, min(1.6, float(hopo_boost)))
    max_hopo_dt = int(round(280 * hb))

    for idx in range(1, len(sorted_ticks)):
        t_prev = sorted_ticks[idx - 1]
        t_cur = sorted_ticks[idx]
        prev_chord = by_tick[t_prev]
        cur_chord = by_tick[t_cur]
        dt = t_cur - t_prev

        # Only single-note transitions can be HOPOs (chords are strummed in standard GHWT rules)
        if len(cur_chord) != 1:
            continue
        cur_p = cur_chord[0].pitch
        prev_is_same_single = (len(prev_chord) == 1 and prev_chord[0].pitch == cur_p)
        if prev_is_same_single:
            continue

        # Standard GHWT auto-HOPO threshold is 170 ticks (~16th note at 480 TPB)
        is_auto_hopo = (dt <= 170)

        if style == "strums":
            # Force fast notes into strums
            if is_auto_hopo:
                markers.append(NoteEvent(t_cur, t_cur + 45, 102, 100))
        elif style == "hopos":
            # Force smooth melodic transitions up to 320 ticks into HOPOs
            if not is_auto_hopo and dt <= max(320, max_hopo_dt) and len(prev_chord) == 1:
                markers.append(NoteEvent(t_cur, t_cur + 45, 101, 100))
        else:
            # "auto": Force HOPO on smooth legato melodic steps (171..max_hopo_dt ticks),
            # and Force Strum on fast hard-picked attacks (<= 170 ticks)!
            if not is_auto_hopo and 170 < dt <= max_hopo_dt and len(prev_chord) == 1:
                if t_cur in legato_ticks or (hb >= 1.25 and dt <= 240 and t_cur not in hard_attack_ticks):
                    markers.append(NoteEvent(t_cur, t_cur + 45, 101, 100))
            elif is_auto_hopo and t_cur in hard_attack_ticks and t_cur not in legato_ticks:
                markers.append(NoteEvent(t_cur, t_cur + 45, 102, 100))

    return markers


def detect_guitar_solo_sections(
    expert_notes: Sequence[NoteEvent],
    stems_dir: Path,
    grid: TempoGrid,
) -> List[NoteEvent]:
    """Detect instrumental guitar solo passages (silent vocals + dense single-note guitar) -> MIDI Note 103."""
    if not expert_notes:
        return []
    bar_ticks = 4 * grid.tpb
    max_tick = max(n.end_tick for n in expert_notes)
    n_bars = max(1, (max_tick // bar_ticks) + 1)
    if n_bars < 12:
        return []

    # Check vocal silence per bar using stems/vocals.wav if available
    voc_rms_by_bar: Optional[np.ndarray] = None
    voc_path = stems_dir / "vocals.wav"
    if voc_path.exists():
        try:
            yv, sr_v = sf.read(str(voc_path), dtype="float32", always_2d=True)
            yv_m = np.mean(yv, axis=1)
            voc_rms_by_bar = np.zeros(n_bars, dtype=np.float64)
            for b in range(n_bars):
                i0 = max(0, int(_tick_to_sec_grid(grid, b * bar_ticks) * sr_v))
                i1 = min(len(yv_m), int(_tick_to_sec_grid(grid, (b + 1) * bar_ticks) * sr_v))
                if i1 > i0:
                    voc_rms_by_bar[b] = float(np.sqrt(np.mean(yv_m[i0:i1] ** 2)))
        except Exception:
            voc_rms_by_bar = None

    # Group guitar hits per bar
    hits_by_bar: Dict[int, Dict[int, int]] = {}
    for n in expert_notes:
        if 96 <= n.pitch <= 100:
            b = n.start_tick // bar_ticks
            hits_by_bar.setdefault(b, {})[n.start_tick] = hits_by_bar.get(b, {}).get(n.start_tick, 0) + 1

    # Mark candidate solo bars: vocals quiet (< 0.020 RMS), guitar dense (>= 2.2 hits/sec), mostly single notes (< 45% chords)
    solo_bar_flags = [False] * n_bars
    for b in range(4, n_bars - 2):  # Skip intro/outro edges
        if voc_rms_by_bar is not None and voc_rms_by_bar[b] >= 0.020:
            continue
        bhits = hits_by_bar.get(b)
        if not bhits:
            continue
        bar_sec = max(0.5, _tick_to_sec_grid(grid, (b + 1) * bar_ticks) - _tick_to_sec_grid(grid, b * bar_ticks))
        nps = len(bhits) / bar_sec
        chord_frac = sum(1 for c in bhits.values() if c >= 2) / float(len(bhits))
        if nps >= 2.2 and chord_frac <= 0.45:
            solo_bar_flags[b] = True

    # Emit Note 103 spans for contiguous solo stretches >= 4 bars
    solos: List[NoteEvent] = []
    b = 0
    while b < n_bars:
        if not solo_bar_flags[b]:
            b += 1
            continue
        start_b = b
        while b < n_bars and solo_bar_flags[b]:
            b += 1
        if (b - start_b) >= 4:
            # Anchor solo marker cleanly on first and last guitar note inside [start_b, b)
            in_solo = [n for n in expert_notes if 96 <= n.pitch <= 100 and start_b * bar_ticks <= n.start_tick < b * bar_ticks]
            if len(in_solo) >= 8:
                s_tick = min(n.start_tick for n in in_solo)
                e_tick = max(n.end_tick for n in in_solo)
                solos.append(NoteEvent(s_tick, e_tick, 103, 100))
    return solos


VALID_GUITAR_SOURCES = ("auto", "guitar", "synth_keys", "mix")
_GUITAR_SOURCE_ALIASES: Dict[str, str] = {
    "auto": "auto",
    "guitar": "guitar",
    "gtr": "guitar",
    "synth_keys": "synth_keys",
    "synth": "synth_keys",
    "keys": "synth_keys",
    "piano": "synth_keys",
    "other": "synth_keys",
    "mix": "mix",
    "blend": "mix",
    "both": "mix",
    "guitar_other": "mix",
}


def normalize_guitar_source(raw: Optional[str]) -> str:
    """Normalize user/config guitar_source value into one of: auto | guitar | synth_keys | mix."""
    key = str(raw or "auto").strip().lower().replace("-", "_").replace(" ", "_")
    return _GUITAR_SOURCE_ALIASES.get(key, "auto")


def resolve_guitar_source(
    blueprint: SongBlueprint,
    stems_dir: Path,
    inst_cfg: Optional[Dict[str, object]] = None,
) -> Tuple[str, str, Dict[str, float]]:
    """Resolve effective guitar charting source (`guitar` | `synth_keys` | `mix`).

    Priority:
    1. Per-song `blueprint.meta.guitar_source` (if explicitly set != 'auto')
    2. Global `config.yaml` `instruments.guitar_source` (if explicitly set != 'auto')
    3. The source the self-check measured as the best match (`blueprint.meta.checked_guitar_source`)
    4. Stem-energy auto-detection:
       - If `other.wav` (+ optional `piano.wav`) dominates (`other >= 2.2x guitar` and `guitar < 0.025`),
         routes to `mix` (when guitar still has audible riffs >= 0.010 RMS, e.g. Tame Impala)
         or `synth_keys` (pure piano/synth track with virtually no guitar!).
       - If both `guitar` and `other` are prominent (`other >= 1.35x guitar`), routes to `mix`.
       - Otherwise routes to `guitar` (classic rock guitar-led songs).
    """
    meta_src = normalize_guitar_source(getattr(blueprint.meta, "guitar_source", "auto"))
    cfg_src = normalize_guitar_source((inst_cfg or {}).get("guitar_source", "auto"))
    requested = meta_src if meta_src != "auto" else cfg_src

    def _wav_rms(path: Path) -> float:
        if not path.is_file():
            return 0.0
        try:
            y_arr, _ = sf.read(str(path), dtype="float32", always_2d=True)
            m = np.mean(y_arr, axis=1)
            return float(np.sqrt(np.mean(m ** 2))) if len(m) else 0.0
        except Exception:
            return 0.0

    gtr_rms = _wav_rms(stems_dir / "guitar.wav")
    oth_rms = _wav_rms(stems_dir / "other.wav")
    piano_rms = _wav_rms(stems_dir / "piano.wav")
    keys_rms = max(oth_rms, piano_rms)
    info = {"guitar_rms": round(gtr_rms, 4), "other_rms": round(oth_rms, 4), "piano_rms": round(piano_rms, 4)}

    if requested != "auto":
        return requested, requested, info
    checked = normalize_guitar_source(getattr(blueprint.meta, "checked_guitar_source", None))
    if checked != "auto":
        return checked, "auto", info
    return recommend_guitar_source(info), "auto", info


def recommend_guitar_source(levels: Dict[str, float]) -> str:
    """Pick the guitar source from stem loudness alone, ignoring any user override."""
    gtr_rms = float(levels.get("guitar_rms", 0.0))
    keys_rms = max(float(levels.get("other_rms", 0.0)), float(levels.get("piano_rms", 0.0)))
    if keys_rms >= max(0.025, gtr_rms * 2.2) and gtr_rms < 0.025:
        return "mix" if gtr_rms >= 0.010 else "synth_keys"
    if keys_rms >= max(0.030, gtr_rms * 1.35) and gtr_rms >= 0.025:
        return "mix"
    return "guitar"


GUITAR_SOURCE_INFO = "guitar_source.json"


def write_guitar_source_info(
    song_work: Path,
    levels: Dict[str, float],
    used: Optional[str],
    requested: Optional[str],
    synth_share: Optional[float],
    recommended: Optional[str] = None,
) -> Dict[str, object]:
    """Record what PART GUITAR was charted from, for the song manager.

    `used` is None for charts made before this was recorded; the recommendation is still valid then.
    """
    info: Dict[str, object] = {
        "chart_version": CHART_VERSION if used else None,
        "used": used,
        "requested": requested,
        "recommended": recommended or recommend_guitar_source(levels),
        "synth_share": synth_share,
        **levels,
    }
    (song_work / GUITAR_SOURCE_INFO).write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


class LocalHeuristicCharter(InstrumentCharter):
    """Audio-first multi-cue guitar, bass, and frequency-band drum charter.

    Uses `chords.txt` (blueprint.chords_flat) as a strong harmonic prior/base while
    driving exact note timing, melodic contour, chords vs. single-note riffs, and
    sustain tails directly from the separated audio stems (`guitar.wav` + `other.wav`,
    `bass.wav`, and `drums.wav`).
    """

    def __init__(self) -> None:
        self._stem_cache: Dict[Tuple[str, int], Tuple[np.ndarray, int]] = {}
        self._stem_lock = threading.Lock()
        self._path_locks: Dict[Tuple[str, int], threading.Lock] = {}
        self.synth_share: Optional[float] = None

    @property
    def name(self) -> str:
        return "local_heuristic_audio_first"

    def _load_mono(self, wav_path: Path, target_sr: int = 22050) -> Tuple[np.ndarray, int]:
        key = (str(wav_path.resolve()), int(target_sr))
        with self._stem_lock:
            cached = self._stem_cache.get(key)
            if cached is not None:
                return cached[0].copy(), cached[1]
            key_lock = self._path_locks.setdefault(key, threading.Lock())

        with key_lock:
            with self._stem_lock:
                cached = self._stem_cache.get(key)
                if cached is not None:
                    return cached[0].copy(), cached[1]

            y, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
            mono = np.mean(y, axis=1).astype(np.float32)
            if sr != target_sr:
                g = math.gcd(int(target_sr), int(sr))
                mono = signal.resample_poly(mono, target_sr // g, int(sr) // g).astype(np.float32)
                sr = target_sr

            with self._stem_lock:
                self._stem_cache[key] = (mono, sr)
            return mono.copy(), sr

    def _build_harmonic_chord_prior(self, blueprint: SongBlueprint) -> np.ndarray:
        """Build a 24-dim chord prior boost vector from `chords.txt` (strong base, not rigid timeline)."""
        prior = np.zeros(len(_CHORD_LABELS), dtype=np.float64)
        if not blueprint.chords_flat:
            return prior
        palette: Set[Tuple[int, str]] = set()
        roots: Set[int] = set()
        for ch in blueprint.chords_flat:
            q = "min" if ch.quality == "min" else "maj"
            palette.add((int(ch.root_midi) % 12, q))
            roots.add(int(ch.root_midi) % 12)
        for idx, (r, q) in enumerate(_CHORD_LABELS):
            if (r, q) in palette:
                prior[idx] = 0.16
            elif r in roots:
                prior[idx] = 0.06
        return prior

    def _audio_chord_in_window(
        self,
        chroma_cqt: np.ndarray,
        f_start: int,
        f_end: int,
        chord_prior: np.ndarray,
        prev_chord_idx: Optional[int] = None,
        hysteresis: float = 0.0,
    ) -> Tuple[int, str, float, int]:
        """Identify the active chord strictly inside `[f_start, f_end)` (Flow 2 steady-body chroma)."""
        n_frames = chroma_cqt.shape[1]
        if n_frames == 0:
            return 0, "maj", 0.0, 0
        lo = max(0, min(n_frames - 1, int(f_start)))
        hi = max(lo + 1, min(n_frames, int(f_end)))
        vec = np.mean(chroma_cqt[:, lo:hi], axis=1).astype(np.float64)
        norm = float(np.linalg.norm(vec))
        if norm < 1e-6:
            return 0, "maj", 0.0, 0
        vec /= norm
        scores = _CHORD_TEMPLATE_MAT @ vec + chord_prior
        best = int(np.argmax(scores))
        if prev_chord_idx is not None and 0 <= prev_chord_idx < len(scores) and hysteresis > 0.0:
            if scores[best] < scores[prev_chord_idx] + hysteresis:
                best = prev_chord_idx
        root_pc, quality = _CHORD_LABELS[best]
        peak_val = float(np.max(vec))
        active_pcs = int(np.sum(vec >= 0.55 * peak_val))
        return root_pc, quality, float(active_pcs), best

    def _audio_chord_at_frame(
        self,
        chroma_cqt: np.ndarray,
        frame_idx: int,
        chord_prior: np.ndarray,
        prev_chord_idx: Optional[int] = None,
        hysteresis: float = 0.0,
    ) -> Tuple[int, str, float, int]:
        """Identify the active chord around `frame_idx` from smoothed harmonic chroma + `chords.txt` prior."""
        return self._audio_chord_in_window(
            chroma_cqt,
            frame_idx - 3,
            frame_idx + 10,
            chord_prior,
            prev_chord_idx=prev_chord_idx,
            hysteresis=hysteresis,
        )

    def _compute_acoustic_sustain_ticks(
        self,
        t_sec: float,
        q_tick: int,
        next_tick: int,
        rms_times: np.ndarray,
        rms_env: np.ndarray,
        silence_floor: float,
        grid: TempoGrid,
        min_sustain_gap_ticks: int,
    ) -> int:
        """Compute authentic note duration by tracking how long the stem actually rings after onset."""
        gap = max(60, next_tick - q_tick)
        if gap < min_sustain_gap_ticks:
            return min(115, max(55, gap - 20))

        # Walk forward in RMS envelope from onset until decay drops below 18% of onset peak (or silence).
        # Tolerates brief ~115ms phase/drum dips so long held chords never break with random holes!
        fi0 = int(np.searchsorted(rms_times, t_sec, side="left"))
        fi0 = max(0, min(len(rms_env) - 1, fi0))
        onset_peak = float(np.max(rms_env[fi0 : min(len(rms_env), fi0 + 4)]))
        if onset_peak < silence_floor:
            return min(115, max(55, gap - 20))

        sustain_thresh = max(silence_floor * 0.85, onset_peak * 0.18)
        next_sec = _tick_to_sec_grid(grid, next_tick)
        limit_sec = min(next_sec - 0.04, t_sec + 3.8)
        fi_lim = min(len(rms_env), int(np.searchsorted(rms_times, limit_sec, side="right")))

        last_ring = fi0
        dip = 0
        for fi in range(fi0 + 1, fi_lim):
            if float(rms_env[fi]) >= sustain_thresh:
                last_ring = fi
                dip = 0
            else:
                dip += 1
                if dip >= 5:
                    break

        ring_end_sec = float(rms_times[last_ring])
        if ring_end_sec - t_sec < 0.26:
            return min(115, max(55, gap - 20))
        ring_end_tick = grid.sec_to_tick(ring_end_sec)
        dur = min(gap - 30, max(120, ring_end_tick - q_tick), 4 * grid.tpb)
        return max(60, dur)

    def _build_guitar_lead_signal(
        self,
        stems_dir: Path,
        source_mode: str = "guitar",
    ) -> Tuple[np.ndarray, int]:
        """Build the mono signal charted onto `PART GUITAR` according to `source_mode`.

        Modes:
        - `guitar`: Pure `guitar.wav` (only falls back to `song.wav` if completely dead).
        - `synth_keys`: Pure `other.wav` (+ `piano.wav` if present separately) — Bohemian Rhapsody / synth-lead style!
        - `mix`: Frame-adaptive musical handoff between `guitar.wav` and `other.wav` (+ `piano.wav`):
          promotes `other` cleanly when guitar drops out (ducking noisy Demucs guitar bleed!) and
          promotes `guitar` cleanly whenever a real guitar riff/solo kicks in!
        """
        gtr_path = stems_dir / "guitar.wav"
        oth_path = stems_dir / "other.wav"
        piano_path = stems_dir / "piano.wav"

        y_gtr, sr = self._load_mono(gtr_path) if gtr_path.exists() else (np.zeros(0, dtype=np.float32), 22050)
        gtr_rms_all = float(np.sqrt(np.mean(y_gtr ** 2))) if len(y_gtr) else 0.0

        y_oth: Optional[np.ndarray] = None
        if oth_path.exists():
            try:
                y_oth, sr_o = self._load_mono(oth_path, target_sr=sr)
                sr = sr_o
            except Exception:
                y_oth = None
        if piano_path.exists():
            try:
                y_p, _ = self._load_mono(piano_path, target_sr=sr)
                if y_oth is None:
                    y_oth = y_p
                else:
                    ml = min(len(y_oth), len(y_p))
                    y_oth = (y_oth[:ml] + y_p[:ml]).astype(np.float32)
            except Exception:
                pass

        if y_oth is not None and len(y_gtr) > 0:
            min_len = min(len(y_gtr), len(y_oth))
            y_gtr = y_gtr[:min_len]
            y_oth = y_oth[:min_len]
        oth_rms_all = float(np.sqrt(np.mean(y_oth ** 2))) if (y_oth is not None and len(y_oth)) else 0.0

        if gtr_rms_all < 0.004 and oth_rms_all < 0.004:
            return self._load_mono(stems_dir / "song.wav", target_sr=sr)

        mode = normalize_guitar_source(source_mode)
        if mode == "synth_keys":
            if y_oth is not None and oth_rms_all >= 0.004:
                return y_oth, sr
            return (y_gtr, sr) if gtr_rms_all >= 0.004 else self._load_mono(stems_dir / "song.wav", target_sr=sr)

        if mode == "guitar":
            if gtr_rms_all >= 0.004:
                return y_gtr, sr
            return (y_oth, sr) if (y_oth is not None and oth_rms_all >= 0.004) else self._load_mono(stems_dir / "song.wav", target_sr=sr)

        # mode == "mix" (or fallback from "auto")
        if y_oth is None or oth_rms_all < 0.010:
            return y_gtr, sr
        if gtr_rms_all < 0.006:
            return y_oth, sr

        # Frame-adaptive lead handoff:
        # - When guitar is clearly playing (r_gtr >= 0.028 or louder than other), give guitar full focus
        #   and duck other to 0.20.
        # - When guitar drops out (r_gtr < 0.022) and other/synth/piano carries the song (r_oth > 0.016),
        #   give other full 1.0 focus AND duck Demucs guitar bleed to 0.15 so bleed never triggers fake hits!
        hop = 512
        r_gtr = librosa.feature.rms(y=y_gtr, frame_length=2048, hop_length=hop, center=True)[0]
        r_oth = librosa.feature.rms(y=y_oth, frame_length=2048, hop_length=hop, center=True)[0]
        n_f = min(len(r_gtr), len(r_oth))
        rg = r_gtr[:n_f]
        ro = r_oth[:n_f]
        keys_lead = (rg < 0.022) & (ro > 0.016)
        audible = np.maximum(rg, ro) > 0.016
        self.synth_share = float(np.mean(keys_lead[audible])) if np.any(audible) else 0.0
        shared_lead = (~keys_lead) & (ro > rg * 1.15)
        w_oth = np.where(keys_lead, 1.0, np.where(shared_lead, 0.72, 0.20))
        w_gtr = np.where(keys_lead, 0.15, 1.0)
        # Smooth weights over ~0.28s so transitions never click
        k = max(3, int(round(0.28 * sr / hop)))
        kernel = np.ones(k, dtype=np.float64) / float(k)
        w_oth = np.convolve(w_oth, kernel, mode="same")
        w_gtr = np.convolve(w_gtr, kernel, mode="same")
        frame_x = np.arange(n_f, dtype=np.float64) * hop
        sample_x = np.arange(len(y_gtr), dtype=np.float64)
        w_oth_full = np.interp(sample_x, frame_x, w_oth).astype(np.float32)
        w_gtr_full = np.interp(sample_x, frame_x, w_gtr).astype(np.float32)
        fused = (w_gtr_full * y_gtr + w_oth_full * y_oth).astype(np.float32)
        peak = float(np.max(np.abs(fused)))
        if peak > 0.98:
            fused = (fused * (0.95 / peak)).astype(np.float32)
        return fused, sr

    def _build_bass_signal(self, stems_dir: Path) -> Tuple[np.ndarray, int]:
        """Load `bass.wav`, falling back to low-passed harmonic mix if Demucs bass stem is nearly silent."""
        bass_path = stems_dir / "bass.wav"
        y_bas, sr = self._load_mono(bass_path)
        bas_rms = float(np.sqrt(np.mean(y_bas ** 2))) if len(y_bas) else 0.0
        if bas_rms >= 0.012:
            return y_bas, sr

        # Vintage mixes (e.g. 1969 recordings) sometimes leave bass inside other/guitar/song stems!
        # Extract clean low-end (38–230 Hz) from non-drum harmonic stems (guitar + other + bass), else song.wav
        parts: List[np.ndarray] = [y_bas]
        for st in ("other", "guitar"):
            sp = stems_dir / f"{st}.wav"
            if sp.exists():
                try:
                    ys, _ = self._load_mono(sp, target_sr=sr)
                    parts.append(ys)
                except Exception:
                    pass
        if len(parts) > 1:
            min_len = min(len(p) for p in parts)
            mix = sum(p[:min_len] for p in parts).astype(np.float32)
        else:
            mix, sr = self._load_mono(stems_dir / "song.wav", target_sr=sr)

        nyq = 0.5 * sr
        try:
            sos = signal.butter(4, [38.0 / nyq, 240.0 / nyq], btype="band", output="sos")
            low = signal.sosfiltfilt(sos, mix).astype(np.float32)
        except Exception:
            low = mix
        low_rms = float(np.sqrt(np.mean(low ** 2))) if len(low) else 0.0
        if low_rms < 0.004:
            # Final fallback: low-pass full song.wav
            song_y, sr = self._load_mono(stems_dir / "song.wav", target_sr=sr)
            sos = signal.butter(4, [38.0 / nyq, 240.0 / nyq], btype="band", output="sos")
            low = signal.sosfiltfilt(sos, song_y).astype(np.float32)
        peak = float(np.max(np.abs(low)))
        if peak > 1e-4:
            low = (low * (0.85 / peak)).astype(np.float32)
        return low, sr

    def _chart_guitar(
        self,
        stems_dir: Path,
        grid: TempoGrid,
        blueprint: SongBlueprint,
        subdivision: int,
        gen_sp: bool,
        inst_cfg: Optional[Dict[str, object]] = None,
    ) -> mido.MidiTrack:
        icfg = inst_cfg or {}
        enh = resolve_enhancement_settings(icfg)
        chords_style = str(enh["chords_style"])
        hopo_style = str(enh["hopo_style"])
        note_density = float(enh["note_density"])
        use_pattern_lock = bool(enh["pattern_consistency"])
        pattern_sim_threshold = float(enh["pattern_sim_threshold"])
        mark_solos = bool(enh["mark_solos"])
        rhythm_fill = str(enh["rhythm_fill"])
        loud_gap_fill = bool(enh["loud_gap_fill"])
        chord_boost = float(enh["chord_boost"])
        climax_3note = bool(enh["climax_3note"])
        hopo_boost = float(enh["hopo_boost"])
        sustain_scale = float(enh["sustain_scale"])

        # Density fader cleanly scales sensitivity (higher density -> lower delta thresholds)
        inv_d = 1.0 / note_density
        resolved_source, req_source, stem_rms_info = resolve_guitar_source(blueprint, stems_dir, icfg)
        is_keys_heavy = resolved_source in ("synth_keys", "mix") and (
            resolved_source == "synth_keys" or stem_rms_info.get("other_rms", 0.0) >= stem_rms_info.get("guitar_rms", 0.0) * 1.5
        )
        y, sr = self._build_guitar_lead_signal(stems_dir, source_mode=resolved_source)
        hop = 512
        base_attack = 0.068 if is_keys_heavy else 0.050
        base_cqt = 0.088 if is_keys_heavy else 0.072
        if rhythm_fill == "off":
            enable_rhythm_fill = False
            rf_strength = 1.0
        elif rhythm_fill == "full":
            enable_rhythm_fill = not is_keys_heavy
            rf_strength = max(1.15, chord_boost)
        else:
            enable_rhythm_fill = (note_density >= 0.85 and not is_keys_heavy)
            rf_strength = 1.0
        (
            onset_times,
            cqt_mag,
            chroma_cqt,
            rms_times,
            rms_env,
            frame_midi_pitch,
            silence_floor,
        ) = detect_multicue_note_onsets(
            y,
            sr,
            fmin_hz=float(librosa.note_to_hz("E2")),
            n_bins=60,  # E2 (MIDI 40) .. D#7 (MIDI 99)
            hop_length=hop,
            band_low_hz=85.0 if is_keys_heavy else 90.0,
            band_high_hz=5800.0,
            attack_delta=max(0.025, min(0.11, base_attack * inv_d)),
            cqt_delta=max(0.038, min(0.13, base_cqt * inv_d)),
            min_wait_frames=(3 if is_keys_heavy else 2) if note_density >= 1.2 else (4 if is_keys_heavy else 3),
            pitch_step_semitones=2.0 if is_keys_heavy else 1.5,
            silence_ratio=0.12 if is_keys_heavy else 0.11,
            enable_rhythm_grid_fill=enable_rhythm_fill,
            grid=grid,
            rhythm_subdivision=8,
            pad_shimmer_guard=True,
            rhythm_fill_strength=rf_strength,
        )

        # Fallback rhythmic grid if stem is very quiet/synthetic
        if len(onset_times) < 4 and grid.duration_sec > 2.0:
            bpm = float(grid.anchors[0][2])
            step = 60.0 / bpm
            onset_times = np.arange(0.5, max(1.0, grid.duration_sec - 0.5), step)

        # Attack envelope for Flow 1 mid-sustain re-trigger filtering and Flow 2 HOPO vs strum classification
        attack_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
        med_attack = float(np.median(attack_env[attack_env > 0.05])) if np.any(attack_env > 0.05) else 1.0
        tracker = SustainTracker(cqt_mag, float(sr) / float(hop))

        chord_prior = self._build_harmonic_chord_prior(blueprint)
        step_ticks = max(60, int(round((4.0 * grid.tpb) / max(16, subdivision))))

        # =====================================================================
        # FLOW 1 (Length First): segment note starts & dot-vs-sustain durations
        # =====================================================================
        quantized_ticks = snap_onsets_to_grid(onset_times, grid, max(16, subdivision))
        segments = segment_note_durations(
            onset_times,
            quantized_ticks,
            tracker,
            chroma_cqt,
            rms_env,
            attack_env,
            grid,
            min_step_ticks=step_ticks,
            sustain_scale=sustain_scale,
            is_bass=False,
        )
        if not segments:
            return _notes_to_track("PART GUITAR", [])

        # Flow 1b — Loud-Gap Guard: fill genuine fresh-attack quarter beats inside verified empty gaps
        # AFTER a note's true CQT sustain has ended (never chopping ringing sustains or pads!).
        cb = max(0.5, chord_boost)
        if loud_gap_fill and len(segments) >= 2 and len(rms_env) > 4:
            med_seg_rms = float(np.median([s.rms for s in segments]))
            gap_relax = max(1.0, cb) ** 0.35
            loud_fill_rms = max(silence_floor * (2.2 / gap_relax), med_seg_rms * (0.85 / gap_relax))
            added_cands: List[Tuple[int, float, float, float]] = []
            for si in range(len(segments) - 1):
                seg_a = segments[si]
                seg_b = segments[si + 1]
                empty_gap = seg_b.start_tick - seg_a.end_tick
                if empty_gap < grid.tpb:
                    continue
                fi_a = min(chroma_cqt.shape[1] - 1, max(0, librosa.time_to_frames(seg_a.start_sec, sr=sr, hop_length=hop)))
                prev_r_pc, prev_qual, _, _ = self._audio_chord_at_frame(chroma_cqt, fi_a, chord_prior)

                first_q = ((seg_a.end_tick + 120 + grid.tpb - 1) // grid.tpb) * grid.tpb
                for qt in range(first_q, seg_b.start_tick - 120, grid.tpb):
                    t_slot = _tick_to_sec_grid(grid, qt)
                    fi = min(chroma_cqt.shape[1] - 1, max(0, librosa.time_to_frames(t_slot, sr=sr, hop_length=hop)))
                    slot_rms = float(np.max(rms_env[max(0, fi - 1) : min(len(rms_env), fi + 3)]))
                    if slot_rms < loud_fill_rms:
                        continue
                    slot_att = float(np.max(attack_env[max(0, fi - 1) : min(len(attack_env), fi + 2)])) if len(attack_env) else 0.0
                    pre_att = float(np.mean(attack_env[max(0, fi - 6) : max(1, fi - 1)])) if len(attack_env) else 0.0
                    slot_prof = tracker.strike_profile(t_slot)
                    has_new_strike = bool(slot_prof is not None and slot_prof.is_new)
                    r_pc, qual, _, _ = self._audio_chord_at_frame(chroma_cqt, fi, chord_prior)
                    chord_changed = (r_pc, qual) != (prev_r_pc, prev_qual)
                    att_mul = (1.60 if is_keys_heavy else 1.38) / gap_relax
                    has_fresh_attack = (slot_att >= med_attack * att_mul) and (slot_att >= pre_att * 1.40)
                    if not (has_fresh_attack or (has_new_strike and chord_changed and slot_att >= med_attack * ((1.10 if is_keys_heavy else 0.92) / gap_relax))):
                        continue
                    added_cands.append((qt, float(t_slot), slot_rms, slot_att))
            if added_cands:
                merged = [(s.start_tick, s.start_sec, s.rms, s.attack_strength) for s in segments] + added_cands
                segments = classify_segmented_durations(
                    merged,
                    tracker,
                    grid,
                    sustain_scale=sustain_scale,
                )

        # =====================================================================
        # FLOW 2 (High / Low Second): steady-body pitch, chords & fret lanes
        # =====================================================================
        pitches_midi, body_windows = estimate_steady_body_pitches(
            segments,
            cqt_mag,
            base_midi=40.0,
            sr=sr,
            hop_length=hop,
            is_bass=False,
        )

        # Track sustained low-register harmonic bass voice (E2..Bb3) + 12-bin bass chroma
        # so stepping chord lines (e.g. Dm -> Dm/C# -> Dm/C -> Dm/B -> Gm6/Bb -> A7) stay crisp & correlated!
        bass_midi_track, low_chroma, low_scored = extract_low_register_bass_track(
            cqt_mag, base_midi=40.0, sr=sr, hop_length=hop, n_low_bins=19
        )

        # Measure steady-body chord identity, polyphony richness, and low-register anchor per note
        note_chords: List[Tuple[int, str, float, float]] = []
        prev_chord_idx: Optional[int] = None
        prev_half_bar = -1
        for seg, midi_p, (bf0, bf1) in zip(segments, pitches_midi, body_windows):
            bm_slice = bass_midi_track[bf0 : min(len(bass_midi_track), max(bf0 + 1, bf1))]
            raw_bm = float(np.percentile(bm_slice, 30)) if len(bm_slice) else min(midi_p, 52.0)
            half_bar = seg.start_tick // (2 * grid.tpb)
            hyst = 0.075 if half_bar == prev_half_bar else 0.03
            root_pc, quality, poly_richness, chord_idx = self._audio_chord_in_window(
                chroma_cqt, bf0, bf1, chord_prior, prev_chord_idx=prev_chord_idx, hysteresis=hyst
            )
            note_chords.append((root_pc, quality, poly_richness, raw_bm))
            prev_chord_idx = chord_idx
            prev_half_bar = half_bar

        # Smooth beat-level harmonic bass & build pitch-correlated, stepping-faithful chord grips
        smooth_bass = smooth_beat_harmonic_bass(
            [s.start_tick for s in segments],
            [nc[3] for nc in note_chords],
            tpb=grid.tpb,
            low_scored=low_scored,
            grid=grid,
            base_midi=40.0,
            sr=sr,
            hop_length=hop,
        )
        event_grips, _ = assign_correlated_chord_grips(
            [(s.start_tick, s.start_sec, bm, nc[0], nc[1]) for s, bm, nc in zip(segments, smooth_bass, note_chords)],
            blueprint=blueprint,
        )

        # Map continuous steady-body MIDI pitches -> 5-fret contour & correlate arpeggios with active chords
        raw_lanes = map_pitches_to_5_frets(pitches_midi, [s.start_sec for s in segments])
        lanes = correlate_single_lanes_with_chords(
            raw_lanes, pitches_midi, smooth_bass, event_grips
        )
        med_rms = float(np.median([s.rms for s in segments]))

        # Calibrate chord trigger thresholds by user's `chords_style` & `gameplay_enhancement` preset
        if chords_style == "low":
            poly_thr, rms_mul, climax_mul = 3.2, 1.15, 99.0  # mostly single notes, no 3-note chords
        elif chords_style == "high":
            poly_thr, rms_mul, climax_mul = 2.0, 0.72, 1.08  # rich 2-note & 3-note chords
        else:
            poly_thr, rms_mul, climax_mul = 2.4, 0.92, 1.24  # balanced: 2-note power chords + chorus 3-note climaxes

        if abs(cb - 1.0) > 1e-6:
            poly_thr = max(1.5, poly_thr / (cb ** 0.85))
            rms_mul = max(0.45, rms_mul / cb)
            if climax_mul < 50.0:
                climax_mul = max(0.85, climax_mul / (cb ** 0.6))
        if not climax_3note:
            climax_mul = 99.0

        # Emit Expert single notes & pitch-correlated 2-note/3-note chords with Flow 1's exact durations
        expert: List[NoteEvent] = []
        legato_ticks: Set[int] = set()
        hard_attack_ticks: Set[int] = set()
        legato_mul = 0.75 * hopo_boost
        hard_mul = 1.50 / max(0.5, hopo_boost)

        for idx, (seg, (_, _, poly_richness, _), lane, grip, bm) in enumerate(
            zip(segments, note_chords, lanes, event_grips, smooth_bass)
        ):
            q_tick = seg.start_tick
            end_tick = seg.end_tick
            next_tick = segments[idx + 1].start_tick if idx + 1 < len(segments) else grid.sec_to_tick(grid.duration_sec)
            if seg.attack_strength < med_attack * legato_mul:
                legato_ticks.add(q_tick)
            elif seg.attack_strength >= med_attack * hard_mul:
                hard_attack_ticks.add(q_tick)

            is_bar_downbeat = (q_tick % (4 * grid.tpb) == 0)
            is_half_bar = (q_tick % (2 * grid.tpb) == 0)
            is_chord_step_change = idx == 0 or abs(bm - smooth_bass[idx - 1]) >= 0.75
            is_fast_run = (next_tick - q_tick) < int(0.42 * grid.tpb)
            is_strong_chord = (
                (poly_richness >= poly_thr and seg.rms >= med_rms * rms_mul)
                or ((is_bar_downbeat or is_chord_step_change) and seg.rms >= med_rms * (rms_mul * 0.88) and poly_richness >= max(1.8, poly_thr - 0.4))
            )

            if is_strong_chord and not is_fast_run:
                is_climax_3note = (
                    climax_3note
                    and (is_bar_downbeat or ((chords_style == "high" or cb >= 1.25) and is_half_bar))
                    and seg.rms >= med_rms * climax_mul
                    and poly_richness >= 2.5
                    and (next_tick - q_tick) >= int(0.45 * grid.tpb)
                    and grip in _CLIMAX_3NOTE_MAP
                )
                chord_lanes: Sequence[int] = _CLIMAX_3NOTE_MAP[grip] if is_climax_3note else grip
                for cl in chord_lanes:
                    expert.append(NoteEvent(q_tick, end_tick, 96 + cl, 100))
            else:
                expert.append(NoteEvent(q_tick, end_tick, 96 + lane, 100))

        # Whole-song meter-aware & phase-invariant recurring pattern lock (preserves Flow 1 durations!)
        if use_pattern_lock:
            expert, _ = enforce_structural_pattern_consistency(
                expert,
                chroma_cqt,
                rms_env,
                rms_times,
                grid,
                sr=sr,
                hop_length=hop,
                sim_threshold=pattern_sim_threshold,
                low_chroma=low_chroma,
            )

        # Derive Forced HOPO/Strum (101/102), Solos (103), Hard/Medium/Easy & Star Power (116)
        hopo_markers = build_hopo_and_strum_markers(
            expert, legato_ticks, hard_attack_ticks, hopo_style=hopo_style, hopo_boost=hopo_boost
        )
        solos = detect_guitar_solo_sections(expert, stems_dir, grid) if mark_solos else []
        song_bpm = float(grid.anchors[0][2]) if grid.anchors else 120.0
        all_notes = _reduce_fret_difficulties(expert, tpb=grid.tpb, expert_hopo_markers=hopo_markers, bpm=song_bpm)
        all_notes.extend(hopo_markers)
        all_notes.extend(solos)
        if gen_sp:
            solo_spans = [(s.start_tick, s.end_tick) for s in solos]
            all_notes.extend(_add_star_power_phrases(expert, tpb=grid.tpb, solo_spans=solo_spans))
        return _notes_to_track("PART GUITAR", all_notes)

    def _chart_bass(
        self,
        stems_dir: Path,
        grid: TempoGrid,
        blueprint: SongBlueprint,
        subdivision: int,
        gen_sp: bool,
        inst_cfg: Optional[Dict[str, object]] = None,
    ) -> mido.MidiTrack:
        icfg = inst_cfg or {}
        enh = resolve_enhancement_settings(icfg)
        hopo_style = str(enh["hopo_style"])
        note_density = float(enh["note_density"])
        use_pattern_lock = bool(enh["pattern_consistency"])
        pattern_sim_threshold = min(0.96, float(enh["pattern_sim_threshold"]) + 0.01)
        rhythm_fill = str(enh["rhythm_fill"])
        hopo_boost = float(enh["hopo_boost"])
        sustain_scale = float(enh["sustain_scale"])
        inv_d = 1.0 / note_density

        if rhythm_fill == "off":
            enable_rf = False
            rf_strength = 1.0
        elif rhythm_fill == "full":
            enable_rf = True
            rf_strength = max(1.15, float(enh["chord_boost"]))
        else:
            enable_rf = (note_density >= 0.75)
            rf_strength = 1.0

        y, sr = self._build_bass_signal(stems_dir)
        hop = 512
        (
            onset_times,
            cqt_mag,
            chroma_cqt,
            rms_times,
            rms_env,
            frame_midi_pitch,
            silence_floor,
        ) = detect_multicue_note_onsets(
            y,
            sr,
            fmin_hz=float(librosa.note_to_hz("E1")),
            n_bins=40,  # E1 (MIDI 28) .. G4 (MIDI 67)
            hop_length=hop,
            band_low_hz=35.0,
            band_high_hz=480.0,
            attack_delta=max(0.020, min(0.080, 0.042 * inv_d)),
            cqt_delta=max(0.030, min(0.095, 0.058 * inv_d)),
            min_wait_frames=2 if note_density >= 1.25 else 3,
            # Decaying bass notes wobble in pitch, which this cue took for new notes (320 charted for 185
            # played on a generated line). Real pitch changes are still caught by the harmonic flux cue.
            pitch_step_semitones=99.0,
            pad_shimmer_guard=True,
            silence_ratio=0.12,
            enable_rhythm_grid_fill=enable_rf,
            grid=grid,
            rhythm_subdivision=8,
            rhythm_fill_strength=rf_strength,
        )

        if len(onset_times) < 4 and grid.duration_sec > 2.0:
            bpm = float(grid.anchors[0][2])
            step = 60.0 / bpm
            onset_times = np.arange(0.0, max(1.0, grid.duration_sec - 0.5), step)

        attack_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
        med_attack = float(np.median(attack_env[attack_env > 0.05])) if np.any(attack_env > 0.05) else 1.0
        tracker = SustainTracker(cqt_mag, float(sr) / float(hop))

        chord_prior = self._build_harmonic_chord_prior(blueprint)
        bass_sub = max(12, min(16, subdivision))
        min_step = max(90, int(round((4.0 * grid.tpb) / float(bass_sub))))

        # =====================================================================
        # FLOW 1 (Length First): segment bass note starts & dot-vs-sustain lengths
        # =====================================================================
        quantized_ticks = snap_onsets_to_grid(onset_times, grid, bass_sub)
        segments = segment_note_durations(
            onset_times,
            quantized_ticks,
            tracker,
            chroma_cqt,
            rms_env,
            attack_env,
            grid,
            min_step_ticks=min_step,
            sustain_scale=sustain_scale,
            is_bass=True,
        )
        if not segments:
            return _notes_to_track("PART BASS", [])

        # =====================================================================
        # FLOW 2 (High / Low Second): steady-body low-register pitch -> 5 frets
        # =====================================================================
        pitches_midi, body_windows = estimate_steady_body_pitches(
            segments,
            cqt_mag,
            base_midi=28.0,
            sr=sr,
            hop_length=hop,
            is_bass=True,
        )

        # Subtle chord-root 1-semitone stabilizer over each note's steady body chroma
        stabilized_pitches: List[float] = []
        for midi_p, (bf0, bf1) in zip(pitches_midi, body_windows):
            root_pc, _, _, _ = self._audio_chord_in_window(chroma_cqt, bf0, bf1, chord_prior)
            body_ch = np.mean(chroma_cqt[:, bf0:bf1], axis=1) if chroma_cqt.shape[1] else np.zeros(12)
            pc_diff = ((int(round(midi_p)) - root_pc + 6) % 12) - 6
            if abs(pc_diff) == 1 and float(body_ch[root_pc]) >= 0.72:
                midi_p -= float(pc_diff)
            stabilized_pitches.append(midi_p)

        lanes = map_pitches_to_5_frets(stabilized_pitches, [s.start_sec for s in segments])

        expert: List[NoteEvent] = []
        legato_ticks: Set[int] = set()
        hard_attack_ticks: Set[int] = set()
        legato_mul = 0.75 * hopo_boost
        hard_mul = 1.55 / max(0.5, hopo_boost)
        for seg, lane in zip(segments, lanes):
            q_tick = seg.start_tick
            if seg.attack_strength < med_attack * legato_mul:
                legato_ticks.add(q_tick)
            elif seg.attack_strength >= med_attack * hard_mul:
                hard_attack_ticks.add(q_tick)
            expert.append(NoteEvent(q_tick, seg.end_tick, 96 + lane, 100))

        # Structural pattern consistency on basslines (meter-aware & bass-register locked; preserves Flow 1 durations!)
        if use_pattern_lock:
            _, bass_low_chroma, _ = extract_low_register_bass_track(
                cqt_mag, base_midi=28.0, sr=sr, hop_length=hop, n_low_bins=20
            )
            expert, _ = enforce_structural_pattern_consistency(
                expert,
                chroma_cqt,
                rms_env,
                rms_times,
                grid,
                sr=sr,
                hop_length=hop,
                sim_threshold=pattern_sim_threshold,
                low_chroma=bass_low_chroma,
            )

        hopo_markers = build_hopo_and_strum_markers(
            expert, legato_ticks, hard_attack_ticks, hopo_style=hopo_style, hopo_boost=hopo_boost
        )
        song_bpm = float(grid.anchors[0][2]) if grid.anchors else 120.0
        all_notes = _reduce_fret_difficulties(expert, tpb=grid.tpb, expert_hopo_markers=hopo_markers, bpm=song_bpm)
        all_notes.extend(hopo_markers)
        if gen_sp:
            all_notes.extend(_add_star_power_phrases(expert, tpb=grid.tpb))
        return _notes_to_track("PART BASS", all_notes)

    def _band_onsets(
        self,
        y: np.ndarray,
        sr: int,
        lowcut: Optional[float],
        highcut: Optional[float],
        delta: float = 0.08,
        wait: int = 4,
    ) -> np.ndarray:
        nyq = 0.5 * sr
        if lowcut and highcut:
            b, a = signal.butter(4, [lowcut / nyq, min(0.98, highcut / nyq)], btype="band")
        elif highcut:
            b, a = signal.butter(4, min(0.98, highcut / nyq), btype="low")
        else:
            b, a = signal.butter(4, lowcut / nyq, btype="high")
        filtered = signal.filtfilt(b, a, y).astype(np.float32)
        if float(np.max(np.abs(filtered))) < 1e-4:
            return np.array([], dtype=np.float32)
        frames = librosa.onset.onset_detect(y=filtered, sr=sr, delta=delta, wait=wait)
        return librosa.frames_to_time(frames, sr=sr)

    def _chart_drums(
        self,
        stems_dir: Path,
        grid: TempoGrid,
        subdivision: int,
        gen_sp: bool,
        inst_cfg: Optional[Dict[str, object]] = None,
    ) -> mido.MidiTrack:
        enh = resolve_enhancement_settings(inst_cfg)
        note_density = float(enh["note_density"])
        level = str(enh["gameplay_enhancement"])
        level_scale = {"raw": 0.92, "subtle": 0.96, "balanced": 1.0, "enhanced": 1.06, "hero": 1.12}.get(level, 1.0)
        eff_d = max(0.55, min(1.55, note_density * level_scale))
        inv_d = 1.0 / eff_d

        wav_path = stems_dir / "drums.wav"
        y, sr = self._load_mono(wav_path)
        if float(np.max(np.abs(y))) < 5e-3:
            y, sr = self._load_mono(stems_dir / "song.wav")

        kick_t = self._band_onsets(y, sr, lowcut=30.0, highcut=145.0, delta=max(0.035, min(0.14, 0.07 * inv_d)), wait=5)
        snare_t = self._band_onsets(y, sr, lowcut=170.0, highcut=1800.0, delta=max(0.045, min(0.16, 0.09 * inv_d)), wait=5)
        hat_t = self._band_onsets(y, sr, lowcut=4500.0, highcut=10500.0, delta=max(0.040, min(0.15, 0.08 * inv_d)), wait=4)
        tom_t = self._band_onsets(y, sr, lowcut=1800.0, highcut=4400.0, delta=max(0.060, min(0.20, 0.12 * inv_d)), wait=6)

        expert: List[NoteEvent] = []
        note_len = 90
        crash_mod = (8 * grid.tpb) if level == "hero" else (16 * grid.tpb)

        def _add_hits(times: np.ndarray, pitch: int, sub: int = subdivision) -> None:
            seen: set[int] = set()
            for t in times:
                qt = grid.quantize_tick(grid.sec_to_tick(float(t)), subdivision=sub)
                if qt in seen:
                    continue
                seen.add(qt)
                # Upgrade strong phrase-start hi-hat accents to Green crash (100)
                actual_pitch = 100 if (pitch == 98 and qt % crash_mod == 0) else pitch
                expert.append(NoteEvent(qt, qt + note_len, actual_pitch, 100))

        _add_hits(kick_t, 96)
        _add_hits(snare_t, 97)
        _add_hits(hat_t, 98)
        _add_hits(tom_t, 99, sub=8)

        # Fallback basic rock beat if synthetic track had very sparse drum energy
        if len(expert) < 4 and grid.duration_sec > 2.0:
            bpm = float(grid.anchors[0][2])
            beat_sec = 60.0 / bpm
            n_beats = int(grid.duration_sec / beat_sec)
            for b in range(n_beats):
                qt = b * grid.tpb
                expert.append(NoteEvent(qt, qt + note_len, 98, 95))
                if b % 2 == 0:
                    expert.append(NoteEvent(qt, qt + note_len, 96, 105))
                else:
                    expert.append(NoteEvent(qt, qt + note_len, 97, 105))

        all_notes = _reduce_drum_difficulties(expert, tpb=grid.tpb)
        if gen_sp:
            all_notes.extend(_add_star_power_phrases(expert, tpb=grid.tpb))
        return _notes_to_track("PART DRUMS", all_notes)

    def chart_single_part(
        self,
        part: str,
        blueprint: SongBlueprint,
        stems_dir: Path,
        tempo_meta: Dict[str, object],
        cfg: Dict[str, object],
    ) -> mido.MidiTrack:
        """Chart ONLY a single instrument part ('guitar' | 'bass' | 'drums')."""
        inst_cfg = cfg.get("instruments", {})
        tpb = int(inst_cfg.get("ticks_per_beat", 480))
        subdivision = int(inst_cfg.get("grid_subdivision", 16))
        gen_sp = bool(inst_cfg.get("generate_star_power", True))
        grid = TempoGrid(tempo_meta, tpb=tpb)
        key = part.strip().lower()
        if key == "guitar":
            self.synth_share = None
            return self._chart_guitar(stems_dir, grid, blueprint, subdivision, gen_sp, inst_cfg=inst_cfg)
        if key == "bass":
            return self._chart_bass(stems_dir, grid, blueprint, subdivision, gen_sp, inst_cfg=inst_cfg)
        if key == "drums":
            return self._chart_drums(stems_dir, grid, subdivision, gen_sp, inst_cfg=inst_cfg)
        raise ValueError(f"Unsupported instrument part: {part!r}")

    def chart(
        self,
        blueprint: SongBlueprint,
        stems_dir: Path,
        tempo_meta: Dict[str, object],
        cfg: Dict[str, object],
    ) -> Dict[str, mido.MidiTrack]:
        inst_cfg = cfg.get("instruments", {})
        tpb = int(inst_cfg.get("ticks_per_beat", 480))
        subdivision = int(inst_cfg.get("grid_subdivision", 16))
        gen_sp = bool(inst_cfg.get("generate_star_power", True))
        grid = TempoGrid(tempo_meta, tpb=tpb)
        self.synth_share = None

        # Eagerly resolve librosa lazy submodules on the main thread before spawning workers
        _ = (librosa.cqt, librosa.feature.rms, librosa.onset.onset_strength, librosa.onset.onset_detect)

        with ThreadPoolExecutor(max_workers=3) as pool:
            fut_guitar = pool.submit(self._chart_guitar, stems_dir, grid, blueprint, subdivision, gen_sp, inst_cfg)
            fut_bass = pool.submit(self._chart_bass, stems_dir, grid, blueprint, subdivision, gen_sp, inst_cfg)
            fut_drums = pool.submit(self._chart_drums, stems_dir, grid, subdivision, gen_sp, inst_cfg)
            return {
                "PART GUITAR": fut_guitar.result(),
                "PART BASS": fut_bass.result(),
                "PART DRUMS": fut_drums.result(),
            }


def select_charter(blueprint: SongBlueprint, cfg: Dict[str, object]) -> InstrumentCharter:
    """Resolve the active InstrumentCharter backend."""
    if blueprint.meta.has_instruments_midi and blueprint.meta.instruments_midi_path:
        mid_path = Path(blueprint.meta.instruments_midi_path)
        if mid_path.exists():
            return PrebuiltMidiAdapter(mid_path)

    inst_cfg = cfg.get("instruments", {})
    backend = str(inst_cfg.get("backend", "auto")).lower()
    if backend == "fretformer_onnx":
        model_str = inst_cfg.get("fretformer_onnx_model")
        adapter = FretformerOnnxAdapter(Path(model_str) if model_str else None)
        if adapter.is_available():
            return adapter

    return LocalHeuristicCharter()


def run_chart_instruments(
    slug: str,
    config_path: Optional[Path] = None,
) -> Path:
    """Execute Stage 02 instrument charting for `slug`."""
    bootstrap_env()
    cfg = load_config(config_path)
    paths = resolve_paths(cfg)
    work_dir = paths["work"]
    song_work = work_dir / slug
    stems_dir = paths["ready_to_edit"] / slug / "stems"

    bp_path = song_work / "blueprint.json"
    tmeta_path = song_work / "tempo_meta.json"
    if not bp_path.exists() or not tmeta_path.exists():
        raise FileNotFoundError("Blueprint or tempo_meta missing. Run Stages 00 and 01 first.")

    blueprint = SongBlueprint.model_validate_json(bp_path.read_text(encoding="utf-8"))
    tempo_meta = json.loads(tmeta_path.read_text(encoding="utf-8"))

    manifest = load_manifest(work_dir, slug)
    mark_stage_running(work_dir, manifest, "02_chart_instruments")

    try:
        charter = select_charter(blueprint, cfg)
        tracks = charter.chart(blueprint, stems_dir, tempo_meta, cfg)

        tpb = int(cfg.get("instruments", {}).get("ticks_per_beat", 480))
        out_mid = song_work / "instruments_charted.mid"
        mid = mido.MidiFile(type=1, ticks_per_beat=tpb)

        # Include tempo track from Stage 01 as Track 0 so standalone file is playable
        tempo_mid_path = song_work / "tempo.mid"
        if tempo_mid_path.exists():
            tmid = mido.MidiFile(str(tempo_mid_path))
            mid.tracks.append(tmid.tracks[0])

        for name in ("PART GUITAR", "PART BASS", "PART DRUMS"):
            mid.tracks.append(tracks[name])

        mid.save(str(out_mid))

        note_counts = {
            name: sum(1 for m in tracks[name] if m.type == "note_on" and m.velocity > 0)
            for name in ("PART GUITAR", "PART BASS", "PART DRUMS")
        }
        resolved_gtr_src, req_gtr_src, stem_rms_info = resolve_guitar_source(
            blueprint, stems_dir, cfg.get("instruments", {})
        )
        prebuilt = not isinstance(charter, LocalHeuristicCharter)
        synth_share = {"guitar": 0.0, "synth_keys": 1.0}.get(resolved_gtr_src, getattr(charter, "synth_share", None))
        write_guitar_source_info(
            song_work,
            stem_rms_info,
            used="external_midi" if prebuilt else resolved_gtr_src,
            requested=req_gtr_src,
            synth_share=None if prebuilt else synth_share,
            recommended=blueprint.meta.checked_guitar_source,
        )
        notes = [
            f"Charter backend: {charter.name}",
            f"Guitar source: {resolved_gtr_src} (requested={req_gtr_src}, gtr_rms={stem_rms_info['guitar_rms']}, other_rms={stem_rms_info['other_rms']})",
            f"Note counts: {note_counts}",
        ]
        mark_stage_done(
            work_dir,
            manifest,
            "02_chart_instruments",
            artifacts={"instruments_midi": str(out_mid.resolve())},
            notes=notes,
        )
        return out_mid
    except Exception as exc:
        mark_stage_failed(work_dir, manifest, "02_chart_instruments", str(exc))
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 02: Instrument Charting (Guitar/Bass/Drums)")
    parser.add_argument("--song", required=True, help="Song slug")
    parser.add_argument("--config", type=Path, default=None, help="Optional config.yaml path")
    args = parser.parse_args()

    out = run_chart_instruments(args.song, config_path=args.config)
    print(f"[02_chart_instruments] Wrote: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
