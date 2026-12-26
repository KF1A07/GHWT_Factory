"""Interactive MIDI Note Editor & Region Re-Charter for GHWT_Factory.

Provides tick-exact note editing, difficulty cascading, backup/undo history,
and targeted time-window re-charting on `ready_to_edit/<slug>/notes.mid`.
"""

from __future__ import annotations

import importlib
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import mido
import soundfile as sf
import yaml

from scripts.common import (
    PROJECT_ROOT,
    SongBlueprint,
    TempoGrid,
    load_config,
    resolve_paths,
)
from scripts.validate_midi import (
    _build_tick_to_sec_converter,
    extract_chart_for_preview,
    render_review_notes_md,
    validate_midi_file,
)

MAX_MIDI_BACKUPS = 25
DEFAULT_MIN_LEAD_IN_SECONDS = 2.5

_PART_TO_TRACK: Dict[str, str] = {
    "guitar": "PART GUITAR",
    "part guitar": "PART GUITAR",
    "bass": "PART BASS",
    "part bass": "PART BASS",
    "drums": "PART DRUMS",
    "part drums": "PART DRUMS",
}

_PART_CANONICAL: Dict[str, str] = {
    "PART GUITAR": "guitar",
    "PART BASS": "bass",
    "PART DRUMS": "drums",
}

_DIFF_PITCH_SPEC: Dict[str, Tuple[int, int, int, Optional[int], Optional[int]]] = {
    # diff -> (base_pitch, max_lane_fret, max_lane_drums, force_hopo_pitch, force_strum_pitch)
    "expert": (96, 4, 4, 101, 102),
    "hard": (84, 4, 4, 89, 90),
    "medium": (72, 3, 4, 77, 78),
    "easy": (60, 2, 4, None, None),
}

_PRESET_OWNED_KEYS = (
    "pattern_consistency",
    "mark_solos",
    "rhythm_fill",
    "sustain_sensitivity",
)


def _inst_mod():
    return importlib.import_module("scripts.02_chart_instruments")


def _reaper_mod():
    return importlib.import_module("scripts.05_build_reaper")


def _normalize_part(part: str) -> Tuple[str, str]:
    key = str(part or "").strip().lower()
    track_name = _PART_TO_TRACK.get(key)
    if not track_name:
        raise ValueError(f"Unsupported part {part!r}; expected 'guitar', 'bass', or 'drums'.")
    return _PART_CANONICAL[track_name], track_name


def _normalize_difficulty(difficulty: str) -> str:
    diff = str(difficulty or "").strip().lower()
    if diff not in _DIFF_PITCH_SPEC:
        raise ValueError(f"Unsupported difficulty {difficulty!r}; expected 'expert', 'hard', 'medium', or 'easy'.")
    return diff


def _load_midi_file(midi_path: Path) -> mido.MidiFile:
    try:
        return mido.MidiFile(str(midi_path), charset="utf-8")
    except UnicodeDecodeError:
        return mido.MidiFile(str(midi_path), charset="latin-1")


def _get_track_name(tr: mido.MidiTrack) -> str:
    for msg in tr:
        if msg.type == "track_name":
            return msg.name.strip()
    return ""


def _extract_track_note_events(tr: mido.MidiTrack) -> List[Any]:
    """Parse all note_on/note_off pairs from a MidiTrack into NoteEvent objects."""
    NoteEvent = _inst_mod().NoteEvent
    abs_t = 0
    active: Dict[int, Tuple[int, int]] = {}
    notes: List[Any] = []
    for msg in tr:
        abs_t += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            if msg.note in active:
                st, vel = active.pop(msg.note)
                if abs_t > st:
                    notes.append(NoteEvent(st, abs_t, msg.note, vel))
            active[msg.note] = (abs_t, int(msg.velocity))
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            if msg.note in active:
                st, vel = active.pop(msg.note)
                notes.append(NoteEvent(st, max(st + 30, abs_t), msg.note, vel))
    for pitch, (st, vel) in active.items():
        notes.append(NoteEvent(st, st + 60, pitch, vel))
    return notes


def _tempo_grid_from_midi(mid: mido.MidiFile) -> TempoGrid:
    tpb = mid.ticks_per_beat or 480
    changes: List[Dict[str, Any]] = []
    if mid.tracks:
        abs_t = 0
        for msg in mid.tracks[0]:
            abs_t += msg.time
            if msg.type == "set_tempo":
                changes.append({"tick": abs_t, "bpm": float(mido.tempo2bpm(msg.tempo))})
    if not changes:
        changes.append({"tick": 0, "bpm": 120.0})
    elif changes[0]["tick"] != 0:
        changes.insert(0, {"tick": 0, "bpm": changes[0]["bpm"]})
    return TempoGrid({"global_bpm": changes[0]["bpm"], "tempo_changes": changes}, tpb=tpb)


def _load_tempo_grid(song_work: Path, mid: mido.MidiFile) -> Tuple[TempoGrid, Dict[str, Any]]:
    tmeta_path = song_work / "tempo_meta.json"
    if tmeta_path.is_file():
        try:
            tmeta = json.loads(tmeta_path.read_text(encoding="utf-8"))
            return TempoGrid(tmeta, tpb=mid.ticks_per_beat or 480), tmeta
        except Exception:
            pass
    grid = _tempo_grid_from_midi(mid)
    bpm = float(grid.anchors[0][2]) if grid.anchors else 120.0
    return grid, {"global_bpm": bpm}


def _backup_dir(slug: str, paths: Dict[str, Path]) -> Path:
    return paths["work"] / slug / "notes_mid_backups"


def list_midi_backups(slug: str, paths: Dict[str, Path]) -> List[Path]:
    """Return existing backup `.mid` files sorted oldest -> newest."""
    bdir = _backup_dir(slug, paths)
    if not bdir.is_dir():
        return []
    return sorted(p for p in bdir.glob("*.mid") if p.is_file())


def backup_notes_mid(slug: str, paths: Dict[str, Path]) -> Optional[Path]:
    """Save a timestamped backup copy of `ready_to_edit/<slug>/notes.mid` and prune to latest 25."""
    notes_mid = paths["ready_to_edit"] / slug / "notes.mid"
    if not notes_mid.is_file():
        return None

    bdir = _backup_dir(slug, paths)
    bdir.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    idx = 0
    while True:
        dst = bdir / f"notes_{stamp}_{idx:02d}.mid"
        if not dst.exists():
            break
        idx += 1

    shutil.copy2(notes_mid, dst)

    # Prune oldest backups beyond MAX_MIDI_BACKUPS
    backups = list_midi_backups(slug, paths)
    excess = len(backups) - MAX_MIDI_BACKUPS
    if excess > 0:
        for old in backups[:excess]:
            try:
                old.unlink()
            except OSError:
                pass

    return dst


def _validate_and_refresh_outputs(
    slug: str,
    cfg: Dict[str, Any],
    paths: Dict[str, Path],
    config_path: Optional[Path] = None,
):
    """Run MIDI validator, update `qa_report.json` + `review_notes.md`, and refresh `.rpp` if ready."""
    song_work = paths["work"] / slug
    ready_dir = paths["ready_to_edit"] / slug
    notes_mid = ready_dir / "notes.mid"

    sanitize = bool(cfg.get("vocals", {}).get("sanitize_hungarian_fonts", True))
    req_tracks = list(cfg.get("validation", {}).get("required_tracks", [])) or None
    report = validate_midi_file(
        notes_mid,
        slug=slug,
        sanitize_hungarian_fonts=sanitize,
        required_tracks=req_tracks,
    )

    song_work.mkdir(parents=True, exist_ok=True)
    qa_json_path = song_work / "qa_report.json"
    qa_json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    extra_meta: Dict[str, object] = {}
    tmeta_path = song_work / "tempo_meta.json"
    if tmeta_path.is_file():
        try:
            tmeta = json.loads(tmeta_path.read_text(encoding="utf-8"))
            extra_meta["global_bpm"] = tmeta.get("global_bpm")
            extra_meta["duration_sec"] = tmeta.get("duration_sec")
        except Exception:
            pass
    vqa_path = song_work / "vocals_qa.json"
    if vqa_path.is_file():
        try:
            vqa = json.loads(vqa_path.read_text(encoding="utf-8"))
            audit_meta = vqa.get("audit") if isinstance(vqa.get("audit"), dict) else {}
            extra_meta["align_backend"] = vqa.get("align_backend")
            extra_meta["vocal_sync_score"] = vqa.get("sync_score", audit_meta.get("overall_sync_score"))
            extra_meta["vocal_sync_verdict"] = vqa.get("sync_verdict", audit_meta.get("verdict"))
            extra_meta["vocal_early_mid_late"] = audit_meta.get("early_mid_late")
        except Exception:
            pass

    review_md_path = ready_dir / "review_notes.md"
    review_md_path.write_text(render_review_notes_md(report, extra_meta=extra_meta or None), encoding="utf-8")

    # Refresh REAPER `.rpp` project when blueprint & tempo metadata are present
    bp_path = song_work / "blueprint.json"
    if bp_path.is_file() and tmeta_path.is_file():
        try:
            _reaper_mod().run_build_reaper(slug, config_path=config_path)
        except Exception:
            pass

    return report


def apply_track_note_edits(
    slug: str,
    part: str,
    difficulty: str,
    notes: List[Dict[str, Any]],
    cascade_difficulties: bool = True,
    config_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Apply note edits to a single instrument track & difficulty inside `ready_to_edit/<slug>/notes.mid`.

    Preserves all other tracks (`TEMPO`, `EVENTS`, other instruments, `PART VOCALS`) untouched,
    preserves Star Power (116) and Solos (103) on the edited track, creates an automatic backup,
    re-validates MIDI, updates QA/review artifacts, and refreshes the `.rpp` project.
    """
    part_canon, track_name = _normalize_part(part)
    diff_key = _normalize_difficulty(difficulty)
    is_drums = (part_canon == "drums")

    cfg = load_config(config_path)
    cfg_root = config_path.resolve().parent if config_path is not None else PROJECT_ROOT
    paths = resolve_paths(cfg, root=cfg_root)
    song_work = paths["work"] / slug
    ready_dir = paths["ready_to_edit"] / slug
    notes_mid = ready_dir / "notes.mid"
    if not notes_mid.is_file():
        raise FileNotFoundError(f"MIDI file not found: {notes_mid}")

    inst = _inst_mod()
    NoteEvent = inst.NoteEvent

    mid = _load_midi_file(notes_mid)
    tpb = mid.ticks_per_beat or 480
    grid, tempo_meta = _load_tempo_grid(song_work, mid)
    song_bpm = float(tempo_meta.get("global_bpm", 120.0))

    # Backup before modifying
    backup_path = backup_notes_mid(slug, paths)

    # Locate existing target track
    target_idx: Optional[int] = None
    existing_notes: List[Any] = []
    for idx, tr in enumerate(mid.tracks):
        if _get_track_name(tr).upper() == track_name:
            target_idx = idx
            existing_notes = _extract_track_note_events(tr)
            break

    base_pitch, max_lane_fret, max_lane_drums, fh_pitch, fs_pitch = _DIFF_PITCH_SPEC[diff_key]
    max_lane = max_lane_drums if is_drums else max_lane_fret

    # Convert incoming note dicts to NoteEvents + optional force HOPO/Strum markers
    new_diff_notes: List[Any] = []
    force_hopo_ticks: Set[int] = set()
    force_strum_ticks: Set[int] = set()

    for nd in notes:
        if "tick" in nd and nd["tick"] is not None:
            st = int(round(float(nd["tick"])))
        elif "t" in nd and nd["t"] is not None:
            st = grid.sec_to_tick(float(nd["t"]))
        else:
            continue

        if "end_tick" in nd and nd["end_tick"] is not None:
            et = int(round(float(nd["end_tick"])))
        elif "e" in nd and nd["e"] is not None:
            et = grid.sec_to_tick(float(nd["e"]))
        else:
            et = st + 110

        st = max(0, st)
        et = max(st + 30, et)
        lane = max(0, min(max_lane, int(nd.get("lane", 0))))
        vel = max(1, min(127, int(nd.get("velocity", 100))))
        new_diff_notes.append(NoteEvent(st, et, base_pitch + lane, vel))

        if not is_drums:
            if bool(nd.get("force_strum")) and fs_pitch is not None:
                force_strum_ticks.add(st)
            elif bool(nd.get("force_hopo")) and fh_pitch is not None:
                force_hopo_ticks.add(st)

    new_force_markers: List[Any] = []
    if not is_drums:
        if fh_pitch is not None:
            for ft in sorted(force_hopo_ticks - force_strum_ticks):
                new_force_markers.append(NoteEvent(ft, ft + 45, fh_pitch, 100))
        if fs_pitch is not None:
            for ft in sorted(force_strum_ticks):
                new_force_markers.append(NoteEvent(ft, ft + 45, fs_pitch, 100))

    # Preserve Star Power (116), Solos (103), and any non-difficulty special events on the target track
    preserved_special = [
        n for n in existing_notes if n.pitch in (103, 116) or n.pitch < 60 or n.pitch > 102
    ]

    if diff_key == "expert" and cascade_difficulties:
        if is_drums:
            rebuilt = inst._reduce_drum_difficulties(new_diff_notes, tpb=tpb)
        else:
            rebuilt = inst._reduce_fret_difficulties(
                new_diff_notes,
                tpb=tpb,
                expert_hopo_markers=new_force_markers,
                bpm=song_bpm,
            )
            rebuilt.extend(new_force_markers)
        rebuilt.extend(preserved_special)
    elif diff_key == "hard" and cascade_difficulties:
        # Cascade Hard -> Medium & Easy while leaving Expert (96..102) and special events untouched!
        replace_pitches: Set[int] = set(range(60, 91))
        preserved_upper = [n for n in existing_notes if n.pitch not in replace_pitches]
        if is_drums:
            derived = inst._reduce_drum_from_hard(new_diff_notes, tpb=tpb)
        else:
            derived = inst._reduce_fret_from_hard(
                new_diff_notes,
                tpb=tpb,
                hard_hopo_markers=new_force_markers,
                bpm=song_bpm,
            )
        rebuilt = preserved_upper + derived
    else:
        replace_pitches: Set[int] = set(range(base_pitch, base_pitch + 5))
        if not is_drums:
            if fh_pitch is not None:
                replace_pitches.add(fh_pitch)
            if fs_pitch is not None:
                replace_pitches.add(fs_pitch)
        rebuilt = [n for n in existing_notes if n.pitch not in replace_pitches]
        rebuilt.extend(new_diff_notes)
        rebuilt.extend(new_force_markers)

    new_track = inst._notes_to_track(track_name, rebuilt)
    if target_idx is not None:
        mid.tracks[target_idx] = new_track
    else:
        mid.tracks.append(new_track)

    # Atomic save to notes.mid
    tmp_mid = notes_mid.with_suffix(".mid.tmp")
    mid.save(str(tmp_mid))
    tmp_mid.replace(notes_mid)

    report = _validate_and_refresh_outputs(slug, cfg, paths, config_path=config_path)

    return {
        "ok": True,
        "backup_path": str(backup_path) if backup_path else None,
        "backups_remaining": len(list_midi_backups(slug, paths)),
        "qa": report.model_dump(),
        "chart": extract_chart_for_preview(notes_mid),
    }


def _track_diff_notes_to_dicts(
    track_notes: Sequence[Any],
    is_drums: bool,
    difficulty: str = "expert",
) -> List[Dict[str, Any]]:
    """Convert NoteEvents (+ optional force HOPO/Strum markers) for `difficulty` into editor note dicts."""
    diff_key = _normalize_difficulty(difficulty)
    base_pitch, _, _, fh_pitch, fs_pitch = _DIFF_PITCH_SPEC[diff_key]
    fh_spans = [(n.start_tick, n.end_tick) for n in track_notes if not is_drums and fh_pitch is not None and n.pitch == fh_pitch]
    fs_spans = [(n.start_tick, n.end_tick) for n in track_notes if not is_drums and fs_pitch is not None and n.pitch == fs_pitch]

    out: List[Dict[str, Any]] = []
    for n in track_notes:
        if not (base_pitch <= n.pitch <= base_pitch + 4):
            continue
        item: Dict[str, Any] = {
            "tick": int(n.start_tick),
            "end_tick": int(n.end_tick),
            "lane": int(n.pitch - base_pitch),
            "velocity": int(n.velocity),
        }
        if not is_drums:
            item["force_hopo"] = any(s <= n.start_tick <= e for s, e in fh_spans)
            item["force_strum"] = any(s <= n.start_tick <= e for s, e in fs_spans)
        out.append(item)
    out.sort(key=lambda d: (d["tick"], d["lane"]))
    return out


def _track_expert_notes_to_dicts(
    track_notes: Sequence[Any],
    is_drums: bool,
) -> List[Dict[str, Any]]:
    """Convert Expert NoteEvents (+ 101/102 force markers) into editor note dicts."""
    return _track_diff_notes_to_dicts(track_notes, is_drums=is_drums, difficulty="expert")


def rechart_song_region(
    slug: str,
    part: str,
    start_sec: float,
    end_sec: float,
    overrides: Optional[Dict[str, Any]] = None,
    cascade_difficulties: bool = True,
    base_difficulty: str = "expert",
    config_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Re-chart ONLY `[start_sec, end_sec]` for `part` using `overrides`, splicing cleanly into `notes.mid`."""
    part_canon, track_name = _normalize_part(part)
    base_diff = _normalize_difficulty(base_difficulty)
    if base_diff not in ("expert", "hard"):
        base_diff = "expert"
    is_drums = (part_canon == "drums")
    s_sec = max(0.0, float(start_sec))
    e_sec = float(end_sec)
    if e_sec <= s_sec:
        raise ValueError(f"end_sec ({e_sec}) must be greater than start_sec ({s_sec}).")

    cfg = load_config(config_path)
    cfg_root = config_path.resolve().parent if config_path is not None else PROJECT_ROOT
    paths = resolve_paths(cfg, root=cfg_root)
    song_work = paths["work"] / slug
    ready_dir = paths["ready_to_edit"] / slug
    stems_dir = ready_dir / "stems"
    notes_mid = ready_dir / "notes.mid"
    bp_path = song_work / "blueprint.json"
    tmeta_path = song_work / "tempo_meta.json"

    for req in (bp_path, tmeta_path, notes_mid):
        if not req.is_file():
            raise FileNotFoundError(f"Missing required artifact for region re-chart: {req}")

    blueprint = SongBlueprint.model_validate_json(bp_path.read_text(encoding="utf-8"))
    tempo_meta = json.loads(tmeta_path.read_text(encoding="utf-8"))

    # Merge user overrides into instruments config; if gameplay_enhancement is overridden,
    # let the chosen preset control preset-owned defaults unless explicitly overridden too.
    inst_cfg = dict(cfg.get("instruments", {}))
    ov = dict(overrides or {})
    if "gameplay_enhancement" in ov:
        for k in _PRESET_OWNED_KEYS:
            if k not in ov:
                inst_cfg.pop(k, None)
    inst_cfg.update(ov)
    run_cfg = {**cfg, "instruments": inst_cfg}

    mid = _load_midi_file(notes_mid)
    tpb = mid.ticks_per_beat or int(inst_cfg.get("ticks_per_beat", 480))
    grid = TempoGrid(tempo_meta, tpb=tpb)
    start_tick = grid.sec_to_tick(s_sec)
    end_tick = grid.sec_to_tick(e_sec)

    # Chart ONLY the requested instrument with the new settings
    charter = _inst_mod().LocalHeuristicCharter()
    fresh_track = charter.chart_single_part(part_canon, blueprint, stems_dir, tempo_meta, run_cfg)
    fresh_events = _extract_track_note_events(fresh_track)
    fresh_dicts = _track_diff_notes_to_dicts(fresh_events, is_drums=is_drums, difficulty=base_diff)
    new_region_notes = [d for d in fresh_dicts if start_tick <= d["tick"] <= end_tick]

    # Extract existing base-difficulty notes from notes.mid and keep everything strictly outside [start_tick, end_tick]
    existing_events: List[Any] = []
    for tr in mid.tracks:
        if _get_track_name(tr).upper() == track_name:
            existing_events = _extract_track_note_events(tr)
            break
    existing_dicts = _track_diff_notes_to_dicts(existing_events, is_drums=is_drums, difficulty=base_diff)
    kept_notes = [d for d in existing_dicts if d["tick"] < start_tick or d["tick"] > end_tick]
    replaced_count = len(existing_dicts) - len(kept_notes)

    spliced_notes = kept_notes + new_region_notes
    spliced_notes.sort(key=lambda d: (d["tick"], d["lane"]))

    result = apply_track_note_edits(
        slug=slug,
        part=part_canon,
        difficulty=base_diff,
        notes=spliced_notes,
        cascade_difficulties=cascade_difficulties,
        config_path=config_path,
    )
    result["region"] = {
        "part": part_canon,
        "base_difficulty": base_diff,
        "start_sec": s_sec,
        "end_sec": e_sec,
        "start_tick": start_tick,
        "end_tick": end_tick,
        "replaced_count": replaced_count,
        "added_count": len(new_region_notes),
    }
    return result


def undo_last_midi_edit(
    slug: str,
    config_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Restore the most recent backup from `work/<slug>/notes_mid_backups/`, re-validate, and refresh `.rpp`."""
    cfg = load_config(config_path)
    cfg_root = config_path.resolve().parent if config_path is not None else PROJECT_ROOT
    paths = resolve_paths(cfg, root=cfg_root)
    ready_dir = paths["ready_to_edit"] / slug
    notes_mid = ready_dir / "notes.mid"

    backups = list_midi_backups(slug, paths)
    if not backups:
        return {
            "ok": False,
            "error": "No MIDI edit backups available to undo.",
            "backups_remaining": 0,
        }

    latest = backups[-1]
    ready_dir.mkdir(parents=True, exist_ok=True)
    tmp_mid = notes_mid.with_suffix(".mid.tmp")
    shutil.copy2(latest, tmp_mid)
    tmp_mid.replace(notes_mid)

    try:
        latest.unlink()
    except OSError:
        pass

    report = _validate_and_refresh_outputs(slug, cfg, paths, config_path=config_path)
    remaining = list_midi_backups(slug, paths)

    return {
        "ok": True,
        "restored_from": str(latest),
        "backups_remaining": len(remaining),
        "qa": report.model_dump(),
        "chart": extract_chart_for_preview(notes_mid),
    }


def _tempo_us_at_tick(mid: mido.MidiFile, target_tick: int) -> int:
    """Return active MIDI tempo (microseconds per beat) at `target_tick` from Track 0."""
    tempo_us = 500000
    if not mid.tracks:
        return tempo_us
    abs_t = 0
    for msg in mid.tracks[0]:
        abs_t += msg.time
        if abs_t > target_tick:
            break
        if msg.is_meta and msg.type == "set_tempo":
            tempo_us = int(msg.tempo)
    return tempo_us


def _probe_song_audio_duration(notes_mid_path: Path, song_work: Optional[Path] = None) -> float:
    """Read source song duration from `stems/song.wav`, falling back to `tempo_meta.json`."""
    song_wav = notes_mid_path.parent / "stems" / "song.wav"
    if song_wav.is_file():
        try:
            info = sf.info(str(song_wav))
            if info.samplerate:
                return float(info.frames) / float(info.samplerate)
        except Exception:
            pass
    if song_work is not None:
        tmeta_p = song_work / "tempo_meta.json"
        if tmeta_p.is_file():
            try:
                tmeta = json.loads(tmeta_p.read_text(encoding="utf-8"))
                d = float(tmeta.get("duration_sec") or 0.0)
                if d > 0.0:
                    return d
            except Exception:
                pass
    return 0.0


def compute_song_timing_plan(
    notes_mid_path: Path,
    blueprint: Optional[SongBlueprint] = None,
    *,
    audio_duration_sec: Optional[float] = None,
    song_work: Optional[Path] = None,
    default_min_lead_in_sec: float = DEFAULT_MIN_LEAD_IN_SECONDS,
    lead_in_override_sec: Optional[float] = None,
    start_trim_override_sec: Optional[float] = None,
    outro_override_sec: Optional[float] = None,
    song_end_override_sec: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute unified start/end timing bounds for Note Editor preview, GHWT:DE compile, and Clone Hero export.

    Respects the project's default `>= 2.5s` bar-aligned lead-in rule whenever `lead_in_sec` is `None` (`AUTO`),
    while allowing per-song overrides for:
    - `lead_in_sec`: custom lead-in runway before the first playable note (`0.0` disables extra lead-in)
    - `start_trim_sec`: trim unwanted dead intro audio/silence from the beginning of the song
    - `outro_sec`: desired seconds after the last playable note (trims long glitch tails or pads silence)
    - `song_end_sec`: explicit cut point in source timeline seconds (overrides `outro_sec`)
    """
    mid = _load_midi_file(notes_mid_path)
    tpb = mid.ticks_per_beat or 480
    tick_to_sec = _build_tick_to_sec_converter(mid)
    grid = _tempo_grid_from_midi(mid)

    playable_tracks = {"PART GUITAR", "PART BASS", "PART DRUMS", "PART VOCALS"}
    playable_starts: List[int] = []
    last_note_end_tick: Optional[int] = None
    midi_end_tick = 0
    events_end_tick: Optional[int] = None

    for tr in mid.tracks:
        tname = _get_track_name(tr).upper()
        abs_t = 0
        for msg in tr:
            abs_t += msg.time
            if tname == "EVENTS" and msg.is_meta and msg.type == "text":
                if msg.text.strip().lower() == "[end]":
                    events_end_tick = abs_t
            if tname in playable_tracks:
                if msg.type == "note_on" and msg.velocity > 0:
                    if (tname == "PART VOCALS" and 36 <= msg.note <= 84) or (
                        tname != "PART VOCALS" and 60 <= msg.note <= 100
                    ):
                        playable_starts.append(abs_t)
                elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                    if (tname == "PART VOCALS" and 36 <= msg.note <= 84) or (
                        tname != "PART VOCALS" and 60 <= msg.note <= 100
                    ):
                        if last_note_end_tick is None or abs_t > last_note_end_tick:
                            last_note_end_tick = abs_t
        if abs_t > midi_end_tick:
            midi_end_tick = abs_t

    playable_starts.sort()
    first_note_tick: Optional[int] = playable_starts[0] if playable_starts else None
    first_note_sec = float(tick_to_sec(first_note_tick)) if first_note_tick is not None else 0.0
    last_note_sec = float(tick_to_sec(last_note_end_tick)) if last_note_end_tick is not None else 0.0
    midi_end_sec = float(tick_to_sec(events_end_tick if events_end_tick is not None else midi_end_tick))

    raw_audio_dur = float(audio_duration_sec) if (audio_duration_sec is not None and audio_duration_sec > 0.0) else 0.0
    if raw_audio_dur <= 0.0:
        raw_audio_dur = _probe_song_audio_duration(notes_mid_path, song_work=song_work)
    if raw_audio_dur <= 0.0:
        raw_audio_dur = max(midi_end_sec, last_note_sec, 1.0)

    # Resolve effective settings (explicit override > blueprint.meta > defaults)
    meta = blueprint.meta if blueprint is not None else None
    cfg_lead_in = (
        float(lead_in_override_sec)
        if lead_in_override_sec is not None
        else (float(meta.lead_in_sec) if (meta is not None and meta.lead_in_sec is not None) else None)
    )
    if cfg_lead_in is not None:
        cfg_lead_in = max(0.0, min(30.0, cfg_lead_in))

    cfg_start_trim = (
        float(start_trim_override_sec)
        if start_trim_override_sec is not None
        else (float(meta.start_trim_sec or 0.0) if meta is not None else 0.0)
    )
    cfg_start_trim = max(0.0, min(max(0.0, raw_audio_dur - 1.0), cfg_start_trim))

    cfg_outro = (
        float(outro_override_sec)
        if outro_override_sec is not None
        else (float(meta.outro_sec) if (meta is not None and meta.outro_sec is not None) else None)
    )
    if cfg_outro is not None:
        cfg_outro = max(0.0, min(60.0, cfg_outro))

    cfg_song_end = (
        float(song_end_override_sec)
        if song_end_override_sec is not None
        else (float(meta.song_end_sec) if (meta is not None and meta.song_end_sec is not None) else None)
    )

    # 1. Start trim (quantized cleanly to exact MIDI tick so audio & MIDI stay locked < 0.1 ms)
    if cfg_start_trim <= 1e-4:
        trim_start_tick = 0
        actual_trim_start_sec = 0.0
    else:
        trim_start_tick = max(0, grid.sec_to_tick(cfg_start_trim))
        actual_trim_start_sec = float(tick_to_sec(trim_start_tick))

    # First playable note at or after trim_start_tick
    first_after_trim_tick = next((tk for tk in playable_starts if tk >= trim_start_tick), None)
    if first_after_trim_tick is not None:
        post_trim_first_sec: Optional[float] = max(0.0, float(tick_to_sec(first_after_trim_tick)) - actual_trim_start_sec)
    else:
        post_trim_first_sec = None

    # 2. Lead-in padding (bar-aligned whole 4/4 bars using the active tempo at start)
    tempo_us_start = _tempo_us_at_tick(mid, trim_start_tick)
    bar_ticks = 4 * tpb
    bar_sec = float(mido.tick2second(bar_ticks, tpb, tempo_us_start))
    if bar_sec <= 0.1:
        bar_sec = 2.0

    target_lead_in_sec = float(default_min_lead_in_sec) if cfg_lead_in is None else cfg_lead_in
    if post_trim_first_sec is None or target_lead_in_sec <= 1e-4 or post_trim_first_sec >= target_lead_in_sec - 1e-4:
        pad_bars = 0
        pad_ticks = 0
        pad_sec = 0.0
    else:
        pad_bars = max(1, int(math.ceil((target_lead_in_sec - post_trim_first_sec) / bar_sec)))
        pad_ticks = pad_bars * bar_ticks
        pad_sec = float(mido.tick2second(pad_ticks, tpb, tempo_us_start))

    # 3. Song end / outro trim or pad
    if cfg_song_end is not None:
        effective_end_sec = max(actual_trim_start_sec + 1.0, float(cfg_song_end))
        end_mode = "explicit"
    elif cfg_outro is not None:
        anchor_end = last_note_sec if (last_note_end_tick is not None and last_note_sec > actual_trim_start_sec) else raw_audio_dur
        effective_end_sec = max(actual_trim_start_sec + 1.0, anchor_end + cfg_outro)
        end_mode = "outro"
    else:
        effective_end_sec = max(raw_audio_dur, actual_trim_start_sec + 1.0)
        end_mode = "auto"

    effective_end_tick = max(trim_start_tick + bar_ticks, grid.sec_to_tick(effective_end_sec))
    target_audio_end_sec: Optional[float] = effective_end_sec if end_mode != "auto" else None

    raw_tail_sec = max(0.0, raw_audio_dur - last_note_sec) if last_note_end_tick is not None else 0.0
    effective_tail_sec = max(0.0, effective_end_sec - last_note_sec) if last_note_end_tick is not None else 0.0
    exported_duration_sec = max(0.0, effective_end_sec - actual_trim_start_sec) + pad_sec
    exported_first_note_sec = (post_trim_first_sec if post_trim_first_sec is not None else 0.0) + pad_sec
    exported_last_note_sec = (
        max(0.0, min(effective_end_sec, last_note_sec) - actual_trim_start_sec) + pad_sec
        if last_note_end_tick is not None
        else 0.0
    )

    return {
        "ticks_per_beat": int(tpb),
        "bar_sec": round(bar_sec, 3),
        "audio_duration_sec": round(raw_audio_dur, 3),
        "midi_end_sec": round(midi_end_sec, 3),
        "first_note_sec": round(first_note_sec, 3),
        "last_note_sec": round(last_note_sec, 3),
        "raw_tail_sec": round(raw_tail_sec, 3),
        "default_min_lead_in_sec": round(float(default_min_lead_in_sec), 3),
        "lead_in_sec": round(cfg_lead_in, 3) if cfg_lead_in is not None else None,
        "lead_in_is_auto": cfg_lead_in is None,
        "target_lead_in_sec": round(target_lead_in_sec, 3),
        "start_trim_sec": round(actual_trim_start_sec, 3),
        "start_trim_tick": int(trim_start_tick),
        "outro_sec": round(cfg_outro, 3) if cfg_outro is not None else None,
        "song_end_sec": round(float(cfg_song_end), 3) if cfg_song_end is not None else None,
        "end_mode": end_mode,
        "pad_bars": int(pad_bars),
        "pad_ticks": int(pad_ticks),
        "pad_sec": round(pad_sec, 3),
        "effective_end_sec": round(effective_end_sec, 3),
        "effective_end_tick": int(effective_end_tick),
        "target_audio_end_sec": round(target_audio_end_sec, 3) if target_audio_end_sec is not None else None,
        "effective_tail_sec": round(effective_tail_sec, 3),
        "tail_trimmed_sec": round(max(0.0, raw_audio_dur - effective_end_sec), 3),
        "tail_padded_sec": round(max(0.0, effective_end_sec - raw_audio_dur), 3),
        "exported_first_note_sec": round(exported_first_note_sec, 3),
        "exported_last_note_sec": round(exported_last_note_sec, 3),
        "exported_duration_sec": round(exported_duration_sec, 3),
        "tail_glitch_warning": bool(end_mode == "auto" and raw_tail_sec > 6.0),
    }


def get_song_timing(slug: str, config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Return current & computed song start/end timing plan for `slug`."""
    cfg = load_config(config_path)
    cfg_root = config_path.resolve().parent if config_path is not None else PROJECT_ROOT
    paths = resolve_paths(cfg, root=cfg_root)
    song_work = paths["work"] / slug
    notes_mid = paths["ready_to_edit"] / slug / "notes.mid"
    if not notes_mid.is_file():
        raise FileNotFoundError(f"MIDI file not found: {notes_mid}")

    blueprint: Optional[SongBlueprint] = None
    bp_path = song_work / "blueprint.json"
    if bp_path.is_file():
        try:
            blueprint = SongBlueprint.model_validate_json(bp_path.read_text(encoding="utf-8"))
        except Exception:
            blueprint = None

    return compute_song_timing_plan(notes_mid, blueprint=blueprint, song_work=song_work)


def _rewrite_events_end_markers(mid: mido.MidiFile, end_tick: int) -> None:
    """Update `[music_end]` and `[end]` in the `EVENTS` track to match `end_tick`, clamping trailing sections."""
    tpb = mid.ticks_per_beat or 480
    safe_end = max(4 * tpb, int(end_tick))
    music_end = max(tpb, safe_end - tpb)

    ev_idx: Optional[int] = None
    for idx, tr in enumerate(mid.tracks):
        if _get_track_name(tr).upper() == "EVENTS":
            ev_idx = idx
            break
    if ev_idx is None:
        return

    src_tr = mid.tracks[ev_idx]
    kept: List[Tuple[int, int, mido.MetaMessage]] = []
    has_music_start = False
    abs_t = 0
    for order_i, msg in enumerate(src_tr):
        abs_t += msg.time
        if msg.is_meta and msg.type in ("track_name", "end_of_track"):
            continue
        if msg.is_meta and msg.type == "text":
            low = msg.text.strip().lower()
            if low in ("[music_end]", "[end]"):
                continue
            if low == "[music_start]":
                has_music_start = True
                kept.append((min(abs_t, max(0, music_end - tpb)), order_i, msg.copy(time=0)))
                continue
            if low.startswith("[section ") and low.endswith("]"):
                clamped_t = min(abs_t, max(0, music_end - 120))
                kept.append((clamped_t, order_i, msg.copy(time=0)))
                continue
        kept.append((min(abs_t, music_end), order_i, msg.copy(time=0)))

    if not has_music_start:
        kept.append((min(tpb, safe_end // 8), -1, mido.MetaMessage("text", text="[music_start]", time=0)))
    kept.append((music_end, 1_000_000, mido.MetaMessage("text", text="[music_end]", time=0)))
    kept.append((safe_end, 1_000_001, mido.MetaMessage("text", text="[end]", time=0)))
    kept.sort(key=lambda item: (item[0], item[1]))

    new_tr = mido.MidiTrack()
    new_tr.append(mido.MetaMessage("track_name", name="EVENTS", time=0))
    last_t = 0
    for tk, _, msg in kept:
        new_tr.append(msg.copy(time=max(0, tk - last_t)))
        last_t = tk
    new_tr.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks[ev_idx] = new_tr


def update_song_timing(
    slug: str,
    *,
    lead_in_sec: Optional[float] = None,
    start_trim_sec: float = 0.0,
    outro_sec: Optional[float] = None,
    song_end_sec: Optional[float] = None,
    config_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Persist per-song before/after timing bounds in `blueprint.json` (+ `meta.yaml`) and sync `EVENTS` in `notes.mid`."""
    cfg = load_config(config_path)
    cfg_root = config_path.resolve().parent if config_path is not None else PROJECT_ROOT
    paths = resolve_paths(cfg, root=cfg_root)
    song_work = paths["work"] / slug
    ready_dir = paths["ready_to_edit"] / slug
    notes_mid = ready_dir / "notes.mid"
    bp_path = song_work / "blueprint.json"

    if not notes_mid.is_file():
        raise FileNotFoundError(f"MIDI file not found: {notes_mid}")
    if not bp_path.is_file():
        raise FileNotFoundError(f"Blueprint file not found: {bp_path}")

    def _opt_nonneg(val: Any, name: str, upper: float) -> Optional[float]:
        if val is None or val == "":
            return None
        try:
            f = float(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a number or null.") from exc
        if math.isnan(f) or math.isinf(f) or f < 0.0 or f > upper:
            raise ValueError(f"{name} must be between 0 and {upper:g} seconds.")
        return round(f, 3)

    clean_lead_in = _opt_nonneg(lead_in_sec, "lead_in_sec", 30.0)
    clean_start_trim = _opt_nonneg(start_trim_sec, "start_trim_sec", 3600.0) or 0.0
    clean_outro = _opt_nonneg(outro_sec, "outro_sec", 60.0)
    clean_song_end = _opt_nonneg(song_end_sec, "song_end_sec", 7200.0)

    if clean_song_end is not None and clean_song_end <= clean_start_trim + 1.0:
        raise ValueError("song_end_sec must be at least 1.0 second after start_trim_sec.")

    blueprint = SongBlueprint.model_validate_json(bp_path.read_text(encoding="utf-8"))
    raw_audio_dur = _probe_song_audio_duration(notes_mid, song_work=song_work)
    if raw_audio_dur > 1.0 and clean_start_trim >= raw_audio_dur - 1.0:
        raise ValueError(f"start_trim_sec ({clean_start_trim:.2f}s) must be less than audio duration ({raw_audio_dur:.2f}s).")

    blueprint.meta.lead_in_sec = clean_lead_in
    blueprint.meta.start_trim_sec = clean_start_trim
    blueprint.meta.outro_sec = clean_outro
    blueprint.meta.song_end_sec = clean_song_end

    # Atomically write blueprint.json
    tmp_bp = bp_path.with_suffix(".json.tmp")
    tmp_bp.write_text(blueprint.model_dump_json(indent=2), encoding="utf-8")
    tmp_bp.replace(bp_path)

    # Also mirror into inbox/<slug>/meta.yaml if it exists so a future Stage 00 intake keeps timing intact
    meta_yaml = paths["inbox"] / slug / "meta.yaml"
    if meta_yaml.is_file():
        try:
            m_obj = yaml.safe_load(meta_yaml.read_text(encoding="utf-8")) or {}
            if isinstance(m_obj, dict):
                for k, v in (
                    ("lead_in_sec", clean_lead_in),
                    ("start_trim_sec", clean_start_trim if clean_start_trim > 0.0 else None),
                    ("outro_sec", clean_outro),
                    ("song_end_sec", clean_song_end),
                ):
                    if v is None:
                        m_obj.pop(k, None)
                    else:
                        m_obj[k] = v
                meta_yaml.write_text(yaml.safe_dump(m_obj, sort_keys=False, allow_unicode=True), encoding="utf-8")
        except Exception:
            pass

    plan = compute_song_timing_plan(notes_mid, blueprint=blueprint, song_work=song_work)

    # Backup notes.mid and sync EVENTS [music_end] / [end] so REAPER & Note Editor reflect the updated end time
    backup_path = backup_notes_mid(slug, paths)
    mid = _load_midi_file(notes_mid)
    _rewrite_events_end_markers(mid, plan["effective_end_tick"])
    tmp_mid = notes_mid.with_suffix(".mid.tmp")
    mid.save(str(tmp_mid))
    tmp_mid.replace(notes_mid)

    report = _validate_and_refresh_outputs(slug, cfg, paths, config_path=config_path)
    updated_plan = compute_song_timing_plan(notes_mid, blueprint=blueprint, song_work=song_work)

    return {
        "ok": True,
        "timing": updated_plan,
        "backup_path": str(backup_path) if backup_path else None,
        "backups_remaining": len(list_midi_backups(slug, paths)),
        "qa": report.model_dump(),
        "chart": extract_chart_for_preview(notes_mid),
    }
