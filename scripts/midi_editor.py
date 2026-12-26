"""Interactive MIDI Note Editor & Region Re-Charter for GHWT_Factory.

Provides tick-exact note editing, difficulty cascading, backup/undo history,
and targeted time-window re-charting on `ready_to_edit/<slug>/notes.mid`.
"""

from __future__ import annotations

import importlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import mido

from scripts.common import (
    PROJECT_ROOT,
    SongBlueprint,
    TempoGrid,
    load_config,
    resolve_paths,
)
from scripts.validate_midi import (
    extract_chart_for_preview,
    render_review_notes_md,
    validate_midi_file,
)

MAX_MIDI_BACKUPS = 25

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
