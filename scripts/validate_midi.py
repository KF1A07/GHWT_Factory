"""Standalone GHWT / Rock Band MIDI validator and review_notes.md generator.

Validates:
- MIDI type 1, ticks_per_beat == 480
- Tempo map present on Track 0 (`set_tempo`, `time_signature`)
- Required tracks present: `EVENTS`, `PART GUITAR`, `PART BASS`, `PART DRUMS`, `PART VOCALS`
- Practice section markers (`[section ...]`) in `EVENTS`
- Zero overlapping notes on the same MIDI pitch within any track
- Zero negative/zero-length notes
- `PART VOCALS`: strictly monophonic melody, pitch in [36, 84], every vocal note covered by Note 105 phrase,
  no overlapping Note 105 phrases, optional Hungarian font glyph check (`ő`/`ű`/`Ő`/`Ű`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mido

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.common import QAFinding, QAReport, format_mmss, load_config

DEFAULT_REQUIRED_TRACKS = [
    "EVENTS",
    "PART GUITAR",
    "PART BASS",
    "PART DRUMS",
    "PART VOCALS",
]
_FORBIDDEN_GHWT_CHARS = set("őűŐŰ")


def _build_tick_to_sec_converter(mid: mido.MidiFile):
    """Build an accurate tick -> seconds converter from Track 0 tempo events."""
    tpb = mid.ticks_per_beat or 480
    anchors: List[Tuple[int, float, int]] = [(0, 0.0, 500000)]  # (tick, sec, tempo_us)
    if mid.tracks:
        abs_t = 0
        cur_sec = 0.0
        cur_tempo = 500000
        for msg in mid.tracks[0]:
            abs_t += msg.time
            if msg.type == "set_tempo":
                dt_ticks = abs_t - anchors[-1][0]
                cur_sec += (dt_ticks / float(tpb)) * (cur_tempo / 1_000_000.0)
                cur_tempo = msg.tempo
                anchors.append((abs_t, cur_sec, cur_tempo))

    def tick_to_sec(tick: int) -> float:
        a_tick, a_sec, a_tempo = anchors[0]
        for t, s, tmp in anchors:
            if tick >= t:
                a_tick, a_sec, a_tempo = t, s, tmp
            else:
                break
        return a_sec + ((tick - a_tick) / float(tpb)) * (a_tempo / 1_000_000.0)

    return tick_to_sec


def validate_midi_file(
    midi_path: Path,
    slug: Optional[str] = None,
    sanitize_hungarian_fonts: bool = True,
    required_tracks: Optional[List[str]] = None,
    extra_findings: Optional[List[Dict[str, object]]] = None,
) -> QAReport:
    """Validate a GHWT/RB `notes.mid` and return a structured QAReport."""
    findings: List[QAFinding] = []
    req_tracks = required_tracks or DEFAULT_REQUIRED_TRACKS
    slug_name = slug or midi_path.parent.name

    def add(severity: str, code: str, t_sec: float, track: str, message: str) -> None:
        findings.append(
            QAFinding(
                severity=severity,  # type: ignore[arg-type]
                code=code,
                timestamp_sec=round(float(t_sec), 2),
                timestamp_mmss=format_mmss(t_sec),
                track=track,
                message=message,
            )
        )

    if not midi_path.exists():
        add("error", "midi_missing", 0.0, "GLOBAL", f"MIDI file not found: {midi_path}")
        return QAReport(slug=slug_name, midi_path=str(midi_path), valid=False, error_count=1, findings=findings)

    try:
        try:
            mid = mido.MidiFile(str(midi_path), charset="utf-8")
        except UnicodeDecodeError:
            mid = mido.MidiFile(str(midi_path), charset="latin-1")
    except Exception as exc:
        add("error", "midi_parse_error", 0.0, "GLOBAL", f"Failed to parse MIDI: {exc}")
        return QAReport(slug=slug_name, midi_path=str(midi_path), valid=False, error_count=1, findings=findings)

    tick_to_sec = _build_tick_to_sec_converter(mid)

    # 1. Header & TPB check
    if mid.ticks_per_beat != 480:
        add("error", "invalid_tpb", 0.0, "GLOBAL", f"Expected ticks_per_beat=480, got {mid.ticks_per_beat}.")

    # 2. Tempo map check on Track 0
    tempo_count = 0
    timesig_count = 0
    if mid.tracks:
        for msg in mid.tracks[0]:
            if msg.type == "set_tempo":
                tempo_count += 1
            elif msg.type == "time_signature":
                timesig_count += 1
    if tempo_count == 0:
        add("error", "missing_tempo", 0.0, "TEMPO", "Track 0 has no set_tempo meta event.")
    if timesig_count == 0:
        add("warning", "missing_time_signature", 0.0, "TEMPO", "Track 0 has no time_signature meta event.")

    # 3. Map tracks by name
    tracks_by_name: Dict[str, mido.MidiTrack] = {}
    for tr in mid.tracks:
        tname = None
        for msg in tr:
            if msg.type == "track_name":
                tname = msg.name.strip()
                break
        if tname:
            tracks_by_name[tname] = tr

    for req in req_tracks:
        if req not in tracks_by_name:
            add("error", "missing_track", 0.0, req, f"Required track '{req}' is missing from notes.mid.")

    # 4. Validate EVENTS practice sections
    section_count = 0
    if "EVENTS" in tracks_by_name:
        abs_t = 0
        for msg in tracks_by_name["EVENTS"]:
            abs_t += msg.time
            if msg.type == "text":
                txt = msg.text.strip()
                if txt.startswith("[section ") and txt.endswith("]"):
                    section_count += 1
                elif txt.startswith("[") and not txt.endswith("]"):
                    add("error", "malformed_event", tick_to_sec(abs_t), "EVENTS", f"Malformed event marker: '{txt}'")
        if section_count == 0:
            add("warning", "no_practice_sections", 0.0, "EVENTS", "EVENTS track has no [section ...] practice markers.")

    # 5. Per-track note overlap & duration checks
    track_note_counts: Dict[str, int] = {}
    for tname in ("PART GUITAR", "PART BASS", "PART DRUMS", "PART VOCALS"):
        if tname not in tracks_by_name:
            continue
        tr = tracks_by_name[tname]
        abs_t = 0
        active: Dict[int, int] = {}
        notes_list: List[Tuple[int, int, int]] = []  # (start, end, pitch)

        for msg in tr:
            abs_t += msg.time
            if msg.type == "note_on" and msg.velocity > 0:
                if msg.note in active:
                    add(
                        "error",
                        "overlapping_note",
                        tick_to_sec(abs_t),
                        tname,
                        f"Overlapping note on MIDI pitch {msg.note} at tick {abs_t}.",
                    )
                active[msg.note] = abs_t
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                if msg.note in active:
                    st = active.pop(msg.note)
                    if abs_t <= st:
                        add(
                            "error",
                            "zero_length_note",
                            tick_to_sec(st),
                            tname,
                            f"Zero/negative duration note on pitch {msg.note} at tick {st}.",
                        )
                    notes_list.append((st, abs_t, msg.note))

        for pitch, st in active.items():
            add("error", "unclosed_note", tick_to_sec(st), tname, f"Note on pitch {pitch} at tick {st} has no note_off.")

        track_note_counts[tname] = len(notes_list)
        if len(notes_list) == 0:
            add("warning", "empty_track", 0.0, tname, f"Track '{tname}' contains 0 notes.")

        # 6. Dedicated PART VOCALS rules
        if tname == "PART VOCALS":
            melody_notes = [(s, e, p) for (s, e, p) in notes_list if p not in (105, 106, 116)]
            phrase_notes = sorted([(s, e) for (s, e, p) in notes_list if p == 105])

            # Check vocal pitch bounds 36..84
            for s, e, p in melody_notes:
                if not (36 <= p <= 84):
                    add(
                        "error",
                        "vocal_pitch_out_of_range",
                        tick_to_sec(s),
                        "PART VOCALS",
                        f"Vocal note MIDI pitch {p} is outside valid GHWT vocal range [36, 84].",
                    )

            # Check strict monophony across vocal melody notes
            melody_sorted = sorted(melody_notes, key=lambda x: (x[0], x[1]))
            for prev_n, cur_n in zip(melody_sorted, melody_sorted[1:]):
                if cur_n[0] < prev_n[1]:
                    add(
                        "error",
                        "vocal_polyphony",
                        tick_to_sec(cur_n[0]),
                        "PART VOCALS",
                        f"Overlapping vocal melody notes ({prev_n[2]} and {cur_n[2]}) at tick {cur_n[0]}.",
                    )

            # Check Note 105 phrases don't overlap
            for p_prev, p_cur in zip(phrase_notes, phrase_notes[1:]):
                if p_cur[0] < p_prev[1]:
                    add(
                        "error",
                        "overlapping_vocal_phrase",
                        tick_to_sec(p_cur[0]),
                        "PART VOCALS",
                        f"Overlapping Note 105 phrase markers at tick {p_cur[0]}.",
                    )

            # Check every vocal melody note lies inside a Note 105 phrase
            for s, e, p in melody_sorted:
                covered = any(ps <= s and e <= pe + 20 for (ps, pe) in phrase_notes)
                if not covered:
                    add(
                        "error",
                        "vocal_note_outside_phrase",
                        tick_to_sec(s),
                        "PART VOCALS",
                        f"Vocal note (pitch {p}) at tick {s} is not enclosed in a Note 105 phrase marker.",
                    )

            # Check lyrics & font sanitization
            abs_t = 0
            lyric_count = 0
            lyric_ticks: set[int] = set()
            for msg in tr:
                abs_t += msg.time
                if msg.type == "lyrics":
                    lyric_count += 1
                    if (msg.text or "").strip():
                        lyric_ticks.add(abs_t)
                    if sanitize_hungarian_fonts and any(ch in _FORBIDDEN_GHWT_CHARS for ch in msg.text):
                        add(
                            "warning",
                            "unsanitized_hu_glyph",
                            tick_to_sec(abs_t),
                            "PART VOCALS",
                            f"Lyric '{msg.text}' contains unsanitized ő/ű glyph (sanitize_hungarian_fonts=true).",
                        )
            if melody_sorted and lyric_count == 0:
                add("error", "missing_vocal_lyrics", 0.0, "PART VOCALS", "PART VOCALS has notes but 0 lyric events.")
            elif melody_sorted:
                for s, _e, p in melody_sorted:
                    if s not in lyric_ticks:
                        add(
                            "warning",
                            "vocal_note_missing_lyric",
                            tick_to_sec(s),
                            "PART VOCALS",
                            f"Vocal note (pitch {p}) at tick {s} has no lyric at its exact tick (auto-repaired on GHWT:DE export).",
                        )

    # Merge upstream QA findings (BPM drift, low-confidence vocals, pitch outliers)
    if extra_findings:
        for ef in extra_findings:
            sev = str(ef.get("severity", "warning"))
            if sev not in ("error", "warning", "info"):
                sev = "warning"
            t_sec = float(ef.get("timestamp_sec", 0.0))
            add(
                sev,
                str(ef.get("code", "upstream_note")),
                t_sec,
                str(ef.get("track", "GLOBAL")),
                str(ef.get("message", "")),
            )

    findings.sort(key=lambda f: (0 if f.severity == "error" else (1 if f.severity == "warning" else 2), f.timestamp_sec))

    err_n = sum(1 for f in findings if f.severity == "error")
    warn_n = sum(1 for f in findings if f.severity == "warning")
    info_n = sum(1 for f in findings if f.severity == "info")

    return QAReport(
        slug=slug_name,
        midi_path=str(midi_path.resolve()),
        valid=(err_n == 0),
        error_count=err_n,
        warning_count=warn_n,
        info_count=info_n,
        summary={
            "ticks_per_beat": mid.ticks_per_beat,
            "track_count": len(mid.tracks),
            "tracks_found": list(tracks_by_name.keys()),
            "section_count": section_count,
            "track_note_counts": track_note_counts,
        },
        findings=findings,
    )


def render_review_notes_md(report: QAReport, extra_meta: Optional[Dict[str, object]] = None) -> str:
    """Render human-readable `review_notes.md` with exact MM:SS timestamps for REAPER polish."""
    lines: List[str] = [
        f"# REAPER Review Notes — `{report.slug}`",
        "",
        f"- **MIDI Validation:** {'PASS (0 fatal errors)' if report.valid else f'FAIL ({report.error_count} fatal errors)'}",
        f"- **Summary:** {report.error_count} errors | {report.warning_count} warnings | {report.info_count} info",
        f"- **MIDI File:** `{report.midi_path}`",
    ]
    if extra_meta:
        if extra_meta.get("global_bpm"):
            lines.append(f"- **Estimated BPM:** {extra_meta['global_bpm']}")
        if extra_meta.get("duration_sec"):
            lines.append(f"- **Duration:** {format_mmss(float(extra_meta['duration_sec']))} ({extra_meta['duration_sec']}s)")
        if extra_meta.get("align_backend"):
            lines.append(f"- **Vocal Alignment Backend:** `{extra_meta['align_backend']}`")
        if extra_meta.get("vocal_sync_score") is not None:
            verdict = extra_meta.get("vocal_sync_verdict", "")
            lines.append(f"- **Vocal Sync Audit:** `{extra_meta['vocal_sync_score']}/100` ({verdict})")
        eml = extra_meta.get("vocal_early_mid_late") or {}
        if isinstance(eml, dict) and eml:
            prog_parts = [
                f"{k.upper()}: {v.get('mean_sync_score', 0):.0f}/100 (lag {v.get('mean_onset_lag_ms', 0):+.0f}ms)"
                for k, v in eml.items()
                if isinstance(v, dict)
            ]
            if prog_parts:
                lines.append(f"- **Vocal Sync Progression:** {' | '.join(prog_parts)}")

    lines.extend(["", "## Track Note Counts", ""])
    counts = report.summary.get("track_note_counts", {})
    for tname, cnt in counts.items():
        lines.append(f"- **{tname}:** {cnt} notes")
    lines.append(f"- **Practice Sections (`EVENTS`):** {report.summary.get('section_count', 0)}")

    errors = [f for f in report.findings if f.severity == "error"]
    warnings = [f for f in report.findings if f.severity == "warning"]

    lines.extend(["", "## Fatal Errors (Must Fix Before GH Toolkit Compile)", ""])
    if not errors:
        lines.append("_None — `notes.mid` passed all fatal GHWT/RB structural checks._")
    else:
        for f in errors:
            lines.append(f"- `[{f.timestamp_mmss}]` **[{f.track}]** `{f.code}` — {f.message}")

    lines.extend(["", "## Timestamped Polish Checklist (Warnings)", ""])
    if not warnings:
        lines.append("_No warnings flagged. Give vocals & guitar phrasing a quick pass in REAPER._")
    else:
        for f in warnings:
            lines.append(f"- `[{f.timestamp_mmss}]` **[{f.track}]** `{f.code}` — {f.message}")

    lines.extend(
        [
            "",
            "## Quick REAPER Polish Checklist",
            "",
            "1. Unmute `stems/song.wav` briefly to verify tempo grid alignment on bar downbeats.",
            "2. Solo `stems/vocals.wav` + `PART VOCALS` and inspect any flagged `MM:SS` timestamps above.",
            "3. Verify `#` talkie lines and `+` pitch slides play cleanly in REAPER MIDI editor.",
            "4. Export final `notes.mid` (File -> Export project MIDI) when ready for AddyMills' GH Toolkit.",
            "",
        ]
    )
    return "\n".join(lines)


def extract_chart_for_preview(midi_path: Path) -> Dict[str, object]:
    """Serialize `notes.mid` into millisecond-accurate JSON for the in-browser GHWT Highway Previewer."""
    try:
        mid = mido.MidiFile(str(midi_path), charset="utf-8")
    except UnicodeDecodeError:
        mid = mido.MidiFile(str(midi_path), charset="latin-1")

    tpb = mid.ticks_per_beat or 480
    tick_to_sec = _build_tick_to_sec_converter(mid)

    # Map named tracks
    tracks_by_name: Dict[str, mido.MidiTrack] = {}
    max_tick = 0
    for tr in mid.tracks:
        tname = None
        abs_t = 0
        for msg in tr:
            abs_t += msg.time
            if msg.type == "track_name" and tname is None:
                tname = msg.name.strip()
        if abs_t > max_tick:
            max_tick = abs_t
        if tname:
            tracks_by_name[tname] = tr

    # Build beat grid (every quarter note) for scrolling fretlines & tick-exact note editing
    beats: List[Dict[str, object]] = []
    for idx, bt in enumerate(range(0, max_tick + tpb, tpb)):
        beats.append({"t": round(tick_to_sec(bt), 4), "bar": (idx % 4 == 0), "tick": int(bt)})

    # Extract practice sections from EVENTS
    sections: List[Dict[str, object]] = []
    if "EVENTS" in tracks_by_name:
        abs_t = 0
        for msg in tracks_by_name["EVENTS"]:
            abs_t += msg.time
            if msg.type == "text" and msg.text.startswith("[section ") and msg.text.endswith("]"):
                sections.append(
                    {
                        "t": round(tick_to_sec(abs_t), 4),
                        "name": msg.text[len("[section ") : -1].strip(),
                    }
                )

    def _extract_instrument(track_name: str, is_drums: bool = False) -> Dict[str, object]:
        diffs: Dict[str, List[Dict[str, object]]] = {"expert": [], "hard": [], "medium": [], "easy": []}
        sp: List[Dict[str, float]] = []
        solos: List[Dict[str, float]] = []
        force_hopo_ticks: Dict[str, List[Tuple[int, int]]] = {"expert": [], "hard": [], "medium": [], "easy": []}
        force_strum_ticks: Dict[str, List[Tuple[int, int]]] = {"expert": [], "hard": [], "medium": [], "easy": []}
        tr = tracks_by_name.get(track_name)
        if not tr:
            return {"difficulties": diffs, "star_power": sp, "solos": solos}

        abs_t = 0
        active: Dict[int, int] = {}
        for msg in tr:
            abs_t += msg.time
            if msg.type == "note_on" and msg.velocity > 0:
                active[msg.note] = abs_t
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                if msg.note not in active:
                    continue
                st = active.pop(msg.note)
                t0 = round(tick_to_sec(st), 4)
                t1 = round(tick_to_sec(abs_t), 4)
                p = msg.note
                if p == 116:
                    sp.append({"t": t0, "e": t1})
                elif p == 103 and not is_drums:
                    solos.append({"t": t0, "e": t1})
                elif not is_drums and p == 101:
                    force_hopo_ticks["expert"].append((st, abs_t))
                elif not is_drums and p == 102:
                    force_strum_ticks["expert"].append((st, abs_t))
                elif not is_drums and p == 89:
                    force_hopo_ticks["hard"].append((st, abs_t))
                elif not is_drums and p == 90:
                    force_strum_ticks["hard"].append((st, abs_t))
                elif not is_drums and p == 77:
                    force_hopo_ticks["medium"].append((st, abs_t))
                elif not is_drums and p == 78:
                    force_strum_ticks["medium"].append((st, abs_t))
                elif 96 <= p <= 100:
                    diffs["expert"].append({"t": t0, "e": t1, "tick": int(st), "end_tick": int(abs_t), "lane": p - 96})
                elif 84 <= p <= 88:
                    diffs["hard"].append({"t": t0, "e": t1, "tick": int(st), "end_tick": int(abs_t), "lane": p - 84})
                elif 72 <= p <= (76 if is_drums else 75):
                    diffs["medium"].append({"t": t0, "e": t1, "tick": int(st), "end_tick": int(abs_t), "lane": p - 72})
                elif 60 <= p <= (64 if is_drums else 62):
                    diffs["easy"].append({"t": t0, "e": t1, "tick": int(st), "end_tick": int(abs_t), "lane": p - 60})

        # Resolve GHWT/RB HOPO flags for Guitar & Bass preview rendering (auto <= 170 ticks, overridden by 101/102)
        for k in diffs:
            diffs[k].sort(key=lambda x: (x["tick"], x["lane"]))
            if not is_drums and diffs[k]:
                by_t: Dict[int, List[Dict[str, object]]] = {}
                for item in diffs[k]:
                    by_t.setdefault(int(item["tick"]), []).append(item)
                ticks_sorted = sorted(by_t.keys())
                fh_spans = force_hopo_ticks[k]
                fs_spans = force_strum_ticks[k]
                for ti, cur_t in enumerate(ticks_sorted):
                    cur_group = by_t[cur_t]
                    is_forced_hopo = any(s <= cur_t <= e for s, e in fh_spans)
                    is_forced_strum = any(s <= cur_t <= e for s, e in fs_spans)
                    is_hopo = False
                    if ti > 0 and len(cur_group) == 1 and k != "easy":
                        prev_t = ticks_sorted[ti - 1]
                        prev_group = by_t[prev_t]
                        same_single = (len(prev_group) == 1 and prev_group[0]["lane"] == cur_group[0]["lane"])
                        if not same_single:
                            dt_ticks = cur_t - prev_t
                            is_hopo = (dt_ticks <= 170) or is_forced_hopo
                            if is_forced_strum:
                                is_hopo = False
                    for item in cur_group:
                        item["hopo"] = is_hopo
                        item["force_hopo"] = bool(is_forced_hopo)
                        item["force_strum"] = bool(is_forced_strum)

        return {"difficulties": diffs, "star_power": sp, "solos": solos}

    # Extract PART VOCALS (notes + aligned lyrics + Note 105 phrase brackets)
    vocals_notes: List[Dict[str, object]] = []
    vocals_phrases: List[Dict[str, float]] = []
    vtr = tracks_by_name.get("PART VOCALS")
    if vtr:
        abs_t = 0
        active_v: Dict[int, Tuple[int, str]] = {}
        pending_lyric_by_tick: Dict[int, str] = {}
        for msg in vtr:
            abs_t += msg.time
            if msg.type == "lyrics":
                pending_lyric_by_tick[abs_t] = msg.text
            elif msg.type == "note_on" and msg.velocity > 0:
                if msg.note == 105:
                    active_v[105] = (abs_t, "")
                elif 36 <= msg.note <= 84:
                    lyr = pending_lyric_by_tick.pop(abs_t, "")
                    active_v[msg.note] = (abs_t, lyr)
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                if msg.note not in active_v:
                    continue
                st, lyr = active_v.pop(msg.note)
                t0 = round(tick_to_sec(st), 4)
                t1 = round(tick_to_sec(abs_t), 4)
                if msg.note == 105:
                    vocals_phrases.append({"t": t0, "e": t1})
                else:
                    vocals_notes.append(
                        {
                            "t": t0,
                            "e": t1,
                            "pitch": msg.note,
                            "lyric": lyr,
                            "talkie": lyr.endswith("#"),
                            "slide": lyr == "+",
                        }
                    )
        vocals_notes.sort(key=lambda x: x["t"])
        vocals_phrases.sort(key=lambda x: x["t"])

    return {
        "ticks_per_beat": tpb,
        "duration_sec": round(tick_to_sec(max_tick), 3),
        "beats": beats,
        "sections": sections,
        "guitar": _extract_instrument("PART GUITAR", is_drums=False),
        "bass": _extract_instrument("PART BASS", is_drums=False),
        "drums": _extract_instrument("PART DRUMS", is_drums=True),
        "vocals": {
            "notes": vocals_notes,
            "phrases": vocals_phrases,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate GHWT/RB notes.mid and generate QA report")
    parser.add_argument("midi_path", type=Path, help="Path to notes.mid")
    parser.add_argument("--slug", default=None, help="Song slug")
    parser.add_argument("--config", type=Path, default=None, help="Optional config.yaml")
    parser.add_argument("--qa-json", type=Path, default=None, help="Write QAReport JSON to this path")
    parser.add_argument("--review-md", type=Path, default=None, help="Write review_notes.md to this path")
    parser.add_argument("--no-sanitize-check", action="store_true", help="Allow unsanitized ő/ű glyphs")
    args = parser.parse_args()

    sanitize = not args.no_sanitize_check
    req_tracks = DEFAULT_REQUIRED_TRACKS
    if args.config and args.config.exists():
        cfg = load_config(args.config)
        sanitize = bool(cfg.get("vocals", {}).get("sanitize_hungarian_fonts", sanitize))
        req_tracks = list(cfg.get("validation", {}).get("required_tracks", DEFAULT_REQUIRED_TRACKS))

    report = validate_midi_file(
        args.midi_path,
        slug=args.slug,
        sanitize_hungarian_fonts=sanitize,
        required_tracks=req_tracks,
    )
    if args.qa_json:
        args.qa_json.parent.mkdir(parents=True, exist_ok=True)
        args.qa_json.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    if args.review_md:
        args.review_md.parent.mkdir(parents=True, exist_ok=True)
        args.review_md.write_text(render_review_notes_md(report), encoding="utf-8")

    status = "PASS" if report.valid else "FAIL"
    print(f"[validate_midi] {status} | errors={report.error_count} warnings={report.warning_count} | {args.midi_path}")
    return 0 if report.valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
