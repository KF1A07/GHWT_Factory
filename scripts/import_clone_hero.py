"""Import a Clone Hero / YARG `.zip` song package into GHWT_Factory ready for editing and GHWT:DE export.

Supports:
- Both `notes.mid` (any TPB -> normalized to strict 480 TPB) and Moonscraper/FeedBack `notes.chart`!
- Both multi-stem packs (`guitar`, `bass`/`rhythm`, `drums`/`drums_1..4`, `vocals`, `keys`, `song`)
  and single-audio-track packs (`song.ogg` / `song.mp3` / `song.opus` / `song.wav`).
- `song.ini` metadata (`name`, `artist`, `album`, `genre`, `year`, `delay`, `preview_start_time`) with
  Clone Hero rich-text tag stripping (`<color=...>`, `<b>`, `<i>`).
- Positive/negative `delay` (ms) / `Offset` (s) sync alignment between audio and MIDI.
- Auto-generation of missing Hard / Medium / Easy difficulties when an imported chart only has Expert
  (or Medium / Easy when only Hard is present), so you can edit Hard immediately in the Note Editor
  and compile straight to GHWT:DE (`06_compile_ghwt.py`).

CLI usage:
    python scripts/import_clone_hero.py path/to/song.zip [--slug my_slug]
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import mido
import numpy as np
import soundfile as sf
import yaml

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.chord_analyzer import make_clean_slug, strip_download_junk
from scripts.hu_syllabify import sanitize_ghwt_text
from scripts.common import (
    CHART_VERSION,
    PROJECT_ROOT,
    STAGE_ORDER,
    SongBlueprint,
    SongMeta,
    bootstrap_env,
    load_config,
    load_manifest,
    mark_stage_done,
    resolve_paths,
    save_manifest,
)
from scripts.validate_midi import (
    _build_tick_to_sec_converter,
    render_review_notes_md,
    validate_midi_file,
)

TARGET_TPB = 480
TARGET_SR = 44100
_AUDIO_EXTS = (".ogg", ".opus", ".mp3", ".wav", ".flac", ".m4a")
_RICH_TAG_RE = re.compile(r"</?(?:color|b|i|size|material|quad)[^>]*>", re.IGNORECASE)
_CHART_KV_RE = re.compile(r"^\s*([^=\s]+)\s*=\s*(.*?)\s*$")
_CHART_EVENT_RE = re.compile(r"^\s*(\d+)\s*=\s*([A-Za-z]+)\s+(.*?)\s*$")


def _inst_mod():
    return importlib.import_module("scripts.02_chart_instruments")


def _stage1_mod():
    return importlib.import_module("scripts.01_stems_and_tempo")


def _reaper_mod():
    return importlib.import_module("scripts.05_build_reaper")


def _clean_ch_text(val: str) -> str:
    """Strip Clone Hero rich-text markup (`<color=#fff>...</color>`, `<b>`) and outer quotes."""
    s = _RICH_TAG_RE.sub("", str(val or "")).strip()
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        s = s[1:-1].strip()
    return s


def _read_text_flexible(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="replace")


def parse_clone_hero_song_ini(ini_path: Path) -> Dict[str, str]:
    """Parse a Clone Hero `song.ini` cleanly (case-insensitive keys, interpolation-free)."""
    out: Dict[str, str] = {}
    if not ini_path.is_file():
        return out
    for raw_line in _read_text_flexible(ini_path).splitlines():
        line = raw_line.strip()
        if not line or line.startswith((";", "#", "[")):
            continue
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        key = k.strip().lower()
        val = _clean_ch_text(v)
        if key and key not in out:
            out[key] = val
    return out


def _safe_extract_zip(zip_path: Path, dst_dir: Path) -> List[Path]:
    """Safely extract `zip_path` into `dst_dir`, rejecting Zip Slip paths and ignoring `__MACOSX`."""
    extracted: List[Path] = []
    dst_resolved = dst_dir.resolve()
    with zipfile.ZipFile(str(zip_path), "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            raw_name = info.filename.replace("\\", "/")
            if not raw_name or raw_name.startswith("/") or "__MACOSX/" in raw_name or raw_name.startswith("__MACOSX"):
                continue
            parts = [p for p in raw_name.split("/") if p and p != "."]
            if any(p == ".." for p in parts) or any(":" in p for p in parts):
                raise ValueError(f"Unsafe path in ZIP archive: {info.filename!r}")
            target = (dst_resolved / Path(*parts)).resolve()
            if not str(target).startswith(str(dst_resolved)):
                raise ValueError(f"Zip Slip path detected: {info.filename!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src_f, target.open("wb") as out_f:
                shutil.copyfileobj(src_f, out_f)
            extracted.append(target)
    return extracted


def _find_song_root(extracted_root: Path) -> Path:
    """Locate the directory inside the extracted ZIP containing `notes.mid` / `notes.chart` / `song.ini`."""
    candidates: List[Tuple[int, int, Path]] = []
    seen: Set[Path] = set()
    for p in [extracted_root] + [d for d in extracted_root.rglob("*") if d.is_dir()]:
        if p in seen or p.name == "__MACOSX":
            continue
        seen.add(p)
        names = {f.name.lower() for f in p.iterdir() if f.is_file()}
        score = 0
        if "notes.mid" in names or any(n.endswith(".mid") for n in names):
            score += 4
        if "notes.chart" in names or any(n.endswith(".chart") for n in names):
            score += 4
        if "song.ini" in names:
            score += 3
        if any(Path(n).suffix.lower() in _AUDIO_EXTS for n in names):
            score += 2
        if score > 0:
            depth = len(p.relative_to(extracted_root).parts)
            candidates.append((-score, depth, p))
    if not candidates:
        raise ValueError("ZIP does not contain a Clone Hero chart (`notes.mid` or `notes.chart`) or audio files.")
    candidates.sort(key=lambda item: (item[0], item[1]))
    return candidates[0][2]


def _decode_audio_to_wav(src_path: Path, dst_wav: Path, target_sr: int = TARGET_SR) -> Tuple[int, int]:
    """Decode any audio file (`.ogg`, `.opus`, `.mp3`, `.wav`, `.flac`, `.m4a`) to 44.1 kHz 16-bit stereo WAV."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        proc = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(src_path),
                "-ar",
                str(target_sr),
                "-ac",
                "2",
                "-sample_fmt",
                "s16",
                str(dst_wav),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and dst_wav.is_file() and dst_wav.stat().st_size > 44:
            info = sf.info(str(dst_wav))
            return int(info.frames), int(info.samplerate)

    # Fallback via soundfile + scipy resample (covers WAV/FLAC/OGG when ffmpeg is absent)
    from scipy import signal

    data, sr = sf.read(str(src_path), dtype="float32", always_2d=True)
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    if sr != target_sr and len(data) > 0:
        g = math.gcd(int(target_sr), int(sr))
        data = signal.resample_poly(data, target_sr // g, int(sr) // g, axis=0).astype(np.float32)
        sr = target_sr
    sf.write(str(dst_wav), data, sr, subtype="PCM_16")
    return int(len(data)), int(sr)


def _mix_wavs(src_paths: Sequence[Path], dst_wav: Path, lead_silence_sec: float = 0.0) -> float:
    """Sum one or more 44.1 kHz stereo WAVs safely (peak-clamped to -0.5 dB) with optional lead-in silence."""
    arrays: List[np.ndarray] = []
    sr = TARGET_SR
    max_len = 0
    for p in src_paths:
        if not p.is_file():
            continue
        arr, s_rate = sf.read(str(p), dtype="float32", always_2d=True)
        if arr.shape[1] == 1:
            arr = np.repeat(arr, 2, axis=1)
        elif arr.shape[1] > 2:
            arr = arr[:, :2]
        sr = s_rate
        arrays.append(arr)
        max_len = max(max_len, len(arr))

    if not arrays or max_len == 0:
        return 0.0

    pad_frames = max(0, int(round(max(0.0, lead_silence_sec) * sr)))
    out = np.zeros((pad_frames + max_len, 2), dtype=np.float32)
    for arr in arrays:
        out[pad_frames : pad_frames + len(arr)] += arr
    peak = float(np.max(np.abs(out)))
    if peak > 0.94:
        out *= (0.94 / peak)
    sf.write(str(dst_wav), out, sr, subtype="PCM_16")
    return float(len(out)) / float(sr)


def _prepend_silence_inplace(wav_path: Path, pad_sec: float) -> float:
    if pad_sec <= 1e-4 or not wav_path.is_file():
        info = sf.info(str(wav_path))
        return float(info.frames) / float(info.samplerate) if info.samplerate else 0.0
    data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    pad_frames = int(round(pad_sec * sr))
    if pad_frames > 0:
        padded = np.vstack([np.zeros((pad_frames, data.shape[1]), dtype=np.float32), data])
        sf.write(str(wav_path), padded, sr, subtype="PCM_16")
        return float(len(padded)) / float(sr)
    return float(len(data)) / float(sr)


def parse_chart_to_midi(chart_path: Path) -> Tuple[mido.MidiFile, Dict[str, Any]]:
    """Convert a Moonscraper / FeedBack `.chart` file into a 480 TPB Type-1 `mido.MidiFile` + parsed metadata."""
    text = _read_text_flexible(chart_path)
    sections: Dict[str, List[str]] = {}
    cur_sec: Optional[str] = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line == "{":
            continue
        if line == "}":
            cur_sec = None
            continue
        if line.startswith("[") and line.endswith("]"):
            cur_sec = line[1:-1].strip()
            sections.setdefault(cur_sec, [])
            continue
        if cur_sec is not None:
            sections[cur_sec].append(line)

    # 1. [Song] header metadata
    song_meta: Dict[str, str] = {}
    for line in sections.get("Song", []):
        m = _CHART_KV_RE.match(line)
        if m:
            song_meta[m.group(1).strip().lower()] = _clean_ch_text(m.group(2))

    try:
        resolution = max(24, int(float(song_meta.get("resolution", "192"))))
    except ValueError:
        resolution = 192
    try:
        offset_sec = float(song_meta.get("offset", "0") or 0.0)
    except ValueError:
        offset_sec = 0.0

    scale = float(TARGET_TPB) / float(resolution)

    def _st(raw_tick: int) -> int:
        return max(0, int(round(raw_tick * scale)))

    # 2. [SyncTrack] -> Track 0 TEMPO
    tempo_events: List[Tuple[int, int, mido.MetaMessage]] = []
    has_tempo_0 = False
    has_ts_0 = False
    for line in sections.get("SyncTrack", []):
        m = _CHART_EVENT_RE.match(line)
        if not m:
            continue
        tick = _st(int(m.group(1)))
        kind = m.group(2).upper()
        parts = m.group(3).split()
        if kind == "B" and parts:
            try:
                mbpm = int(parts[0])
                bpm = max(20.0, min(400.0, mbpm / 1000.0))
                tempo_events.append((tick, 1, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0)))
                if tick == 0:
                    has_tempo_0 = True
            except ValueError:
                pass
        elif kind == "TS" and parts:
            try:
                num = max(1, min(32, int(parts[0])))
                denom_exp = int(parts[1]) if len(parts) >= 2 else 2
                denom = max(1, min(32, 2 ** denom_exp))
                tempo_events.append(
                    (tick, 0, mido.MetaMessage("time_signature", numerator=num, denominator=denom, time=0))
                )
                if tick == 0:
                    has_ts_0 = True
            except ValueError:
                pass

    if not has_ts_0:
        tempo_events.append((0, 0, mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0)))
    if not has_tempo_0:
        tempo_events.append((0, 1, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120.0), time=0)))
    tempo_events.sort(key=lambda x: (x[0], x[1]))

    t0 = mido.MidiTrack()
    t0.append(mido.MetaMessage("track_name", name="TEMPO", time=0))
    last_t = 0
    for tk, _, msg in tempo_events:
        t0.append(msg.copy(time=max(0, tk - last_t)))
        last_t = tk
    t0.append(mido.MetaMessage("end_of_track", time=0))

    # 3. [Events] -> EVENTS track (+ optional lyrics for PART VOCALS)
    ev_items: List[Tuple[int, str]] = []
    lyric_items: List[Tuple[int, str]] = []
    phrase_bounds: List[Tuple[int, str]] = []
    for line in sections.get("Events", []):
        m = _CHART_EVENT_RE.match(line)
        if not m:
            continue
        tick = _st(int(m.group(1)))
        kind = m.group(2).upper()
        body = _clean_ch_text(m.group(3))
        if kind != "E" or not body:
            continue
        low = body.lower()
        if low.startswith("section "):
            sec_name = re.sub(r"[^a-z0-9_]+", "_", body[8:].strip().lower()).strip("_") or "section"
            ev_items.append((tick, f"[section {sec_name}]"))
        elif low.startswith("lyric "):
            lyr = body[6:].strip()
            if lyr:
                lyric_items.append((tick, lyr))
        elif low in ("phrase_start", "phrase_end"):
            phrase_bounds.append((tick, low))

    # 4. Instrument sections -> NoteEvent lists
    inst = _inst_mod()
    NoteEvent = inst.NoteEvent

    def _parse_inst_group(sec_map: Dict[str, Tuple[int, int]], is_drums: bool) -> List[Any]:
        notes: List[Any] = []
        sp_spans: List[Tuple[int, int]] = []
        solo_spans: List[Tuple[int, int]] = []

        for sec_name, (base_pitch, max_lane) in sec_map.items():
            lines = sections.get(sec_name)
            if not lines:
                continue
            raw_notes: List[Tuple[int, int, int]] = []
            hopo_ticks: Set[int] = set()
            solo_start: Optional[int] = None

            for line in lines:
                m = _CHART_EVENT_RE.match(line)
                if not m:
                    continue
                tick = _st(int(m.group(1)))
                kind = m.group(2).upper()
                parts = m.group(3).split()
                if kind == "N" and len(parts) >= 2:
                    try:
                        fret = int(parts[0])
                        sus = _st(int(parts[1]))
                    except ValueError:
                        continue
                    if is_drums:
                        if fret in (0, 1, 2, 3, 4):
                            lane = fret
                        elif fret == 5:
                            lane = 4
                        else:
                            continue
                        dur = max(60, sus) if sus > 0 else 90
                        raw_notes.append((tick, lane, dur))
                    else:
                        if 0 <= fret <= 4:
                            lane = min(max_lane, fret)
                            dur = max(60, sus) if sus > 0 else 110
                            raw_notes.append((tick, lane, dur))
                        elif fret == 7:
                            # Clone Hero Open note -> map cleanly to Green (lane 0) for GHWT
                            dur = max(60, sus) if sus > 0 else 110
                            raw_notes.append((tick, 0, dur))
                        elif fret in (5, 6):
                            hopo_ticks.add(tick)
                elif kind == "S" and len(parts) >= 2:
                    try:
                        stype = int(parts[0])
                        slen = _st(int(parts[1]))
                    except ValueError:
                        continue
                    if stype == 2 and slen >= 60:
                        sp_spans.append((tick, tick + slen))
                elif kind == "E" and parts:
                    tok = _clean_ch_text(parts[0]).lower()
                    if tok == "solo":
                        solo_start = tick
                    elif tok == "soloend" and solo_start is not None and tick > solo_start:
                        solo_spans.append((solo_start, tick))
                        solo_start = None

            for tk, lane, dur in raw_notes:
                notes.append(NoteEvent(tk, tk + dur, base_pitch + lane, 100))
            if not is_drums and base_pitch in (96, 84, 72):
                fh_pitch = base_pitch + 5
                for ht in sorted(hopo_ticks):
                    notes.append(NoteEvent(ht, ht + 45, fh_pitch, 100))

        # Deduplicate Star Power (116) & Solo (103) across difficulties
        seen_sp: Set[int] = set()
        for s0, s1 in sorted(sp_spans):
            if s0 not in seen_sp and s1 > s0:
                notes.append(NoteEvent(s0, s1, 116, 100))
                seen_sp.add(s0)
        seen_solo: Set[int] = set()
        for s0, s1 in sorted(solo_spans):
            if s0 not in seen_solo and s1 > s0:
                notes.append(NoteEvent(s0, s1, 103, 100))
                seen_solo.add(s0)
        return notes

    gtr_notes = _parse_inst_group(
        {"ExpertSingle": (96, 4), "HardSingle": (84, 4), "MediumSingle": (72, 3), "EasySingle": (60, 2)},
        is_drums=False,
    )
    bass_sec = (
        {"ExpertDoubleBass": (96, 4), "HardDoubleBass": (84, 4), "MediumDoubleBass": (72, 3), "EasyDoubleBass": (60, 2)}
        if any(k in sections for k in ("ExpertDoubleBass", "HardDoubleBass", "MediumDoubleBass", "EasyDoubleBass"))
        else {"ExpertDoubleRhythm": (96, 4), "HardDoubleRhythm": (84, 4), "MediumDoubleRhythm": (72, 3), "EasyDoubleRhythm": (60, 2)}
    )
    bass_notes = _parse_inst_group(bass_sec, is_drums=False)
    drum_notes = _parse_inst_group(
        {"ExpertDrums": (96, 4), "HardDrums": (84, 4), "MediumDrums": (72, 4), "EasyDrums": (60, 4)},
        is_drums=True,
    )

    mid = mido.MidiFile(type=1, ticks_per_beat=TARGET_TPB, charset="utf-8")
    mid.tracks.append(t0)

    ev_tr = mido.MidiTrack()
    ev_tr.append(mido.MetaMessage("track_name", name="EVENTS", time=0))
    ev_items.sort(key=lambda x: x[0])
    last_ev = 0
    for tk, txt in ev_items:
        ev_tr.append(mido.MetaMessage("text", text=txt, time=max(0, tk - last_ev)))
        last_ev = tk
    ev_tr.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(ev_tr)

    mid.tracks.append(inst._notes_to_track("PART GUITAR", gtr_notes))
    mid.tracks.append(inst._notes_to_track("PART BASS", bass_notes))
    mid.tracks.append(inst._notes_to_track("PART DRUMS", drum_notes))

    # Optional vocal lyrics track if `.chart` had `[Events]` lyrics
    voc_tr = mido.MidiTrack()
    voc_tr.append(mido.MetaMessage("track_name", name="PART VOCALS", time=0))
    if lyric_items:
        lyric_items.sort(key=lambda x: x[0])
        # Build monophonic talkie vocal notes (pitch 60) grouped into Note 105 phrases
        raw_v: List[Tuple[int, int, mido.Message]] = []
        phrase_open: Optional[int] = None
        last_end = 0
        for idx, (tk, txt) in enumerate(lyric_items):
            nxt = lyric_items[idx + 1][0] if idx + 1 < len(lyric_items) else tk + 240
            dur = max(60, min(240, nxt - tk - 20))
            if phrase_open is None:
                phrase_open = tk
                raw_v.append((tk, 0, mido.Message("note_on", note=105, velocity=100, time=0)))
            elif tk - last_end > 2 * TARGET_TPB:
                raw_v.append((last_end + 15, 0, mido.Message("note_off", note=105, velocity=0, time=0)))
                phrase_open = tk
                raw_v.append((tk, 0, mido.Message("note_on", note=105, velocity=100, time=0)))
            raw_v.append((tk, 1, mido.MetaMessage("lyrics", text=txt, time=0)))
            raw_v.append((tk, 2, mido.Message("note_on", note=60, velocity=100, time=0)))
            raw_v.append((tk + dur, 0, mido.Message("note_off", note=60, velocity=0, time=0)))
            last_end = tk + dur
        if phrase_open is not None:
            raw_v.append((last_end + 15, 0, mido.Message("note_off", note=105, velocity=0, time=0)))
        raw_v.sort(key=lambda x: (x[0], x[1]))
        lt = 0
        for tk, _, msg in raw_v:
            voc_tr.append(msg.copy(time=max(0, tk - lt)))
            lt = tk
    voc_tr.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(voc_tr)

    return mid, {"song_meta": song_meta, "offset_sec": offset_sec}


def _extract_notes_from_track(tr: mido.MidiTrack, scale: float, shift_ticks: int) -> List[Any]:
    inst = _inst_mod()
    NoteEvent = inst.NoteEvent
    abs_t = 0
    active: Dict[int, Tuple[int, int]] = {}
    out: List[Any] = []
    for msg in tr:
        abs_t += msg.time
        scaled = max(0, int(round(abs_t * scale)) + shift_ticks)
        if msg.type == "note_on" and msg.velocity > 0:
            if msg.note in active:
                st, vel = active.pop(msg.note)
                if scaled > st:
                    out.append(NoteEvent(st, max(st + 30, scaled), msg.note, vel))
            active[msg.note] = (scaled, int(msg.velocity))
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            if msg.note in active:
                st, vel = active.pop(msg.note)
                out.append(NoteEvent(st, max(st + 30, scaled), msg.note, vel))
    for pitch, (st, vel) in active.items():
        out.append(NoteEvent(st, st + 90, pitch, vel))
    return out


def _autofill_missing_difficulties(notes: List[Any], is_drums: bool, bpm: float) -> List[Any]:
    """If an imported Clone Hero chart only charted Expert (or only Hard), derive missing lower difficulties."""
    inst = _inst_mod()
    has_exp = any(96 <= n.pitch <= 100 for n in notes)
    has_hard = any(84 <= n.pitch <= 88 for n in notes)
    has_med = any(72 <= n.pitch <= 76 for n in notes)
    has_easy = any(60 <= n.pitch <= 64 for n in notes)

    special = [n for n in notes if n.pitch in (103, 116)]
    if has_exp and not (has_hard or has_med or has_easy):
        exp_only = [n for n in notes if 96 <= n.pitch <= 100]
        exp_markers = [n for n in notes if not is_drums and n.pitch in (101, 102)]
        if is_drums:
            derived = inst._reduce_drum_difficulties(exp_only, tpb=TARGET_TPB)
        else:
            derived = inst._reduce_fret_difficulties(exp_only, tpb=TARGET_TPB, expert_hopo_markers=exp_markers, bpm=bpm)
            derived.extend(exp_markers)
        return derived + special

    if has_hard and not (has_med or has_easy):
        keep_upper = [n for n in notes if n.pitch >= 96]
        hard_only = [n for n in notes if 84 <= n.pitch <= 88]
        hard_markers = [n for n in notes if not is_drums and n.pitch in (89, 90)]
        if is_drums:
            derived = inst._reduce_drum_from_hard(hard_only, tpb=TARGET_TPB)
        else:
            derived = inst._reduce_fret_from_hard(hard_only, tpb=TARGET_TPB, hard_hopo_markers=hard_markers, bpm=bpm)
        return keep_upper + derived
    return notes


def _sanitize_vocals_track(
    tr: Optional[mido.MidiTrack],
    scale: float,
    shift_ticks: int,
    sanitize_fonts: bool = True,
) -> mido.MidiTrack:
    """Normalize an imported `PART VOCALS` track: 480 TPB, pitch 36..84, monophonic, wrapped in Note 105 phrases."""
    out = mido.MidiTrack()
    out.append(mido.MetaMessage("track_name", name="PART VOCALS", time=0))
    if tr is None:
        out.append(mido.MetaMessage("end_of_track", time=0))
        return out

    abs_t = 0
    active: Dict[int, Tuple[int, int]] = {}
    voc_notes: List[Tuple[int, int, int, int]] = []  # (start, end, pitch, vel)
    phrases: List[Tuple[int, int]] = []
    lyrics: List[Tuple[int, str]] = []

    for msg in tr:
        abs_t += msg.time
        tk = max(0, int(round(abs_t * scale)) + shift_ticks)
        if msg.is_meta and msg.type == "lyrics":
            txt = (msg.text or "").strip()
            if sanitize_fonts and txt:
                txt = sanitize_ghwt_text(txt)
            if txt:
                lyrics.append((tk, txt))
        elif msg.is_meta and msg.type == "text":
            txt = (msg.text or "").strip()
            if txt and not (txt.startswith("[") and txt.endswith("]")):
                if sanitize_fonts:
                    txt = sanitize_ghwt_text(txt)
                if txt:
                    lyrics.append((tk, txt))
        elif msg.type == "note_on" and msg.velocity > 0:
            if msg.note == 105:
                active[105] = (tk, 100)
            elif 36 <= msg.note <= 84:
                if msg.note in active:
                    st, vel = active.pop(msg.note)
                    if tk > st:
                        voc_notes.append((st, max(st + 30, tk), int(msg.note), vel))
                active[msg.note] = (tk, int(msg.velocity))
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            if msg.note == 105 and 105 in active:
                st, _ = active.pop(105)
                if tk > st:
                    phrases.append((st, max(st + 60, tk)))
            elif msg.note in active:
                st, vel = active.pop(msg.note)
                voc_notes.append((st, max(st + 30, tk), int(msg.note), vel))

    if not voc_notes:
        out.append(mido.MetaMessage("end_of_track", time=0))
        return out

    # Enforce strict monophony on vocal melody notes
    voc_notes.sort(key=lambda x: (x[0], x[1]))
    mono: List[Tuple[int, int, int, int]] = []
    for st, en, pitch, vel in voc_notes:
        if mono:
            p_st, p_en, p_p, p_v = mono[-1]
            if st < p_en + 15:
                if st <= p_st + 30:
                    continue
                mono[-1] = (p_st, max(p_st + 30, st - 15), p_p, p_v)
        mono.append((st, max(st + 30, en), pitch, vel))

    # Build clean non-overlapping Note 105 phrases (use imported ones if they cover all notes, else auto-wrap)
    clean_phrases: List[Tuple[int, int]] = []
    for ps, pe in sorted(phrases):
        if clean_phrases and ps < clean_phrases[-1][1] + 20:
            clean_phrases[-1] = (clean_phrases[-1][0], max(clean_phrases[-1][1], pe))
        else:
            clean_phrases.append((ps, pe))

    covered = all(any(ps <= st and en <= pe + 30 for ps, pe in clean_phrases) for st, en, _, _ in mono)
    if not clean_phrases or not covered:
        clean_phrases = []
        p_start = mono[0][0]
        p_end = mono[0][1]
        for st, en, _, _ in mono[1:]:
            if st - p_end > 2 * TARGET_TPB:
                clean_phrases.append((p_start, p_end + 15))
                p_start = st
            p_end = max(p_end, en)
        clean_phrases.append((p_start, p_end + 15))

    # Pair every vocal melody note 1-to-1 with a non-empty lyric (snap ±60 ticks, '+' for slides, 'oh' fallback)
    lyrics.sort(key=lambda x: x[0])
    used_l = [False] * len(lyrics)
    by_tk: Dict[int, List[int]] = {}
    for li, (ltk, _) in enumerate(lyrics):
        by_tk.setdefault(ltk, []).append(li)
    note_lyrics: List[Optional[str]] = [None] * len(mono)
    for mi, (st, _, _, _) in enumerate(mono):
        for li in by_tk.get(st, []):
            if not used_l[li]:
                used_l[li] = True
                note_lyrics[mi] = lyrics[li][1]
                break
    for mi, (st, _, _, _) in enumerate(mono):
        if note_lyrics[mi] is not None:
            continue
        best_li, best_d = -1, 61
        for li, (ltk, _) in enumerate(lyrics):
            if used_l[li]:
                continue
            d = abs(ltk - st)
            if d <= 60 and d < best_d:
                best_d, best_li = d, li
        if best_li >= 0:
            used_l[best_li] = True
            note_lyrics[mi] = lyrics[best_li][1]
    for mi, (st, _, _, _) in enumerate(mono):
        if note_lyrics[mi] is None:
            same_p = mi > 0 and any(ps <= mono[mi - 1][1] <= pe + 30 and ps <= st <= pe + 30 for ps, pe in clean_phrases)
            note_lyrics[mi] = "+" if (same_p and (st - mono[mi - 1][1]) <= 2 * TARGET_TPB) else "oh"
    for ps, pe in clean_phrases:
        for mi, (st, _, _, _) in enumerate(mono):
            if ps <= st <= pe + 30:
                if note_lyrics[mi] == "+":
                    note_lyrics[mi] = "oh"
                break

    raw_evs: List[Tuple[int, int, mido.Message]] = []
    for ps, pe in clean_phrases:
        raw_evs.append((ps, 1, mido.Message("note_on", note=105, velocity=100, time=0)))
        raw_evs.append((pe, 0, mido.Message("note_off", note=105, velocity=0, time=0)))
    for (st, en, pitch, vel), lyr in zip(mono, note_lyrics):
        raw_evs.append((st, 2, mido.MetaMessage("lyrics", text=lyr or "oh", time=0)))
        raw_evs.append((st, 3, mido.Message("note_on", note=pitch, velocity=vel, time=0)))
        raw_evs.append((en, 0, mido.Message("note_off", note=pitch, velocity=0, time=0)))
    raw_evs.sort(key=lambda x: (x[0], x[1]))

    last_t = 0
    for tk, _, msg in raw_evs:
        out.append(msg.copy(time=max(0, tk - last_t)))
        last_t = tk
    out.append(mido.MetaMessage("end_of_track", time=0))
    return out


def normalize_imported_midi(
    src_mid: mido.MidiFile,
    *,
    delay_ms: float = 0.0,
    duration_sec: float = 0.0,
    sanitize_fonts: bool = True,
) -> Tuple[mido.MidiFile, Dict[str, Any]]:
    """Normalize any Clone Hero MIDI into a strict 480 TPB GHWT_Factory `notes.mid` + `tempo_meta` dict."""
    inst = _inst_mod()
    src_tpb = src_mid.ticks_per_beat or TARGET_TPB
    scale = float(TARGET_TPB) / float(src_tpb)

    # Extract tempo & time-signature events from Track 0 (or any track carrying them)
    tempo_raw: List[Tuple[int, int, mido.MetaMessage]] = []
    first_tempo_us = 500000
    for tr in src_mid.tracks:
        abs_t = 0
        for msg in tr:
            abs_t += msg.time
            if msg.is_meta and msg.type == "set_tempo":
                if not any(m.type == "set_tempo" for _, _, m in tempo_raw):
                    first_tempo_us = msg.tempo
                tempo_raw.append((int(round(abs_t * scale)), 1, msg.copy(time=0)))
            elif msg.is_meta and msg.type == "time_signature":
                tempo_raw.append((int(round(abs_t * scale)), 0, msg.copy(time=0)))

    initial_bpm = float(mido.tempo2bpm(first_tempo_us)) if first_tempo_us > 0 else 120.0
    shift_ticks = max(0, int(round((max(0.0, delay_ms) / 1000.0) * (initial_bpm / 60.0) * TARGET_TPB)))

    # Rebuild Track 0 (keep tick-0 initial tempo/TS anchored at 0; shift subsequent changes by shift_ticks)
    t0_events: List[Tuple[int, int, mido.MetaMessage]] = []
    has_t0 = False
    has_ts0 = False
    for tk, prio, msg in sorted(tempo_raw, key=lambda x: (x[0], x[1])):
        if tk == 0 and msg.type == "set_tempo" and not has_t0:
            t0_events.append((0, 1, msg))
            has_t0 = True
        elif tk == 0 and msg.type == "time_signature" and not has_ts0:
            t0_events.append((0, 0, msg))
            has_ts0 = True
        else:
            t0_events.append((tk + shift_ticks, prio, msg))

    if not has_ts0:
        t0_events.append((0, 0, mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0)))
    if not has_t0:
        t0_events.append((0, 1, mido.MetaMessage("set_tempo", tempo=first_tempo_us, time=0)))
    t0_events.sort(key=lambda x: (x[0], x[1]))

    t0 = mido.MidiTrack()
    t0.append(mido.MetaMessage("track_name", name="TEMPO", time=0))
    last_t = 0
    for tk, _, msg in t0_events:
        t0.append(msg.copy(time=max(0, tk - last_t)))
        last_t = tk
    t0.append(mido.MetaMessage("end_of_track", time=0))

    # Locate named tracks (supporting common Clone Hero aliases like PART RHYTHM / T1 GEMS)
    by_name: Dict[str, mido.MidiTrack] = {}
    for tr in src_mid.tracks:
        tname = ""
        for msg in tr:
            if msg.type == "track_name":
                tname = msg.name.strip().upper()
                break
        if tname and tname not in by_name:
            by_name[tname] = tr

    gtr_src = by_name.get("PART GUITAR") or by_name.get("T1 GEMS")
    bass_src = by_name.get("PART BASS") or by_name.get("PART RHYTHM")
    drum_src = by_name.get("PART DRUMS")
    voc_src = by_name.get("PART VOCALS") or by_name.get("HARM1")
    ev_src = by_name.get("EVENTS")

    gtr_notes = _extract_notes_from_track(gtr_src, scale, shift_ticks) if gtr_src is not None else []
    bass_notes = _extract_notes_from_track(bass_src, scale, shift_ticks) if bass_src is not None else []
    drum_notes = _extract_notes_from_track(drum_src, scale, shift_ticks) if drum_src is not None else []

    # Filter instrument tracks strictly to GHWT-legal pitches (60..103, 116)
    def _filter_inst(notes: List[Any], is_drums: bool) -> List[Any]:
        valid: List[Any] = []
        for n in notes:
            if n.pitch in (103, 116):
                valid.append(n)
            elif 60 <= n.pitch <= 102:
                if is_drums and n.pitch in (65, 66, 67, 68, 77, 78, 89, 90, 101, 102):
                    continue
                valid.append(n)
        return _autofill_missing_difficulties(valid, is_drums=is_drums, bpm=initial_bpm)

    gtr_clean = _filter_inst(gtr_notes, is_drums=False)
    bass_clean = _filter_inst(bass_notes, is_drums=False)
    drum_clean = _filter_inst(drum_notes, is_drums=True)

    voc_track = _sanitize_vocals_track(voc_src, scale, shift_ticks, sanitize_fonts=sanitize_fonts)

    # Determine end tick across all tracks
    all_end_ticks = [n.end_tick for n in (gtr_clean + bass_clean + drum_clean)]
    v_abs = 0
    for msg in voc_track:
        v_abs += msg.time
    all_end_ticks.append(v_abs)
    max_note_tick = max(all_end_ticks) if all_end_ticks else 4 * TARGET_TPB

    # Rebuild EVENTS track cleanly with [music_start], sections, [music_end], [end]
    ev_list: List[Tuple[int, str]] = []
    if ev_src is not None:
        abs_t = 0
        for msg in ev_src:
            abs_t += msg.time
            if msg.is_meta and msg.type == "text":
                txt = (msg.text or "").strip()
                if not txt:
                    continue
                tk = max(0, int(round(abs_t * scale)) + shift_ticks)
                low = txt.lower()
                if low.startswith("[section ") or low.startswith("[prc_"):
                    ev_list.append((tk, txt))
    has_section = any(t.lower().startswith(("[section ", "[prc_")) for _, t in ev_list)
    if not has_section:
        ev_list.append((0, "[section intro]"))
    ev_list.insert(0, (0, "[music_start]"))
    end_tick = max(max_note_tick + TARGET_TPB, 4 * TARGET_TPB)
    ev_list.append((end_tick, "[music_end]"))
    ev_list.append((end_tick + TARGET_TPB, "[end]"))
    ev_list.sort(key=lambda x: x[0])

    ev_track = mido.MidiTrack()
    ev_track.append(mido.MetaMessage("track_name", name="EVENTS", time=0))
    last_ev = 0
    for tk, txt in ev_list:
        ev_track.append(mido.MetaMessage("text", text=txt, time=max(0, tk - last_ev)))
        last_ev = tk
    ev_track.append(mido.MetaMessage("end_of_track", time=0))

    out_mid = mido.MidiFile(type=1, ticks_per_beat=TARGET_TPB, charset="utf-8")
    out_mid.tracks.append(t0)
    out_mid.tracks.append(ev_track)
    out_mid.tracks.append(inst._notes_to_track("PART GUITAR", gtr_clean))
    out_mid.tracks.append(inst._notes_to_track("PART BASS", bass_clean))
    out_mid.tracks.append(inst._notes_to_track("PART DRUMS", drum_clean))
    out_mid.tracks.append(voc_track)

    # Build tempo_meta.json matching Stage 01 format
    tick_to_sec = _build_tick_to_sec_converter(out_mid)
    tempo_changes: List[Dict[str, Any]] = []
    abs_t = 0
    for msg in t0:
        abs_t += msg.time
        if msg.type == "set_tempo":
            bpm = round(float(mido.tempo2bpm(msg.tempo)), 3)
            tempo_changes.append({"tick": abs_t, "time_sec": round(float(tick_to_sec(abs_t)), 4), "bpm": bpm})
    if not tempo_changes:
        tempo_changes = [{"tick": 0, "time_sec": 0.0, "bpm": round(initial_bpm, 3)}]

    midi_dur_sec = float(tick_to_sec(end_tick))
    eff_dur = max(float(duration_sec), midi_dur_sec, 1.0)
    beat_times: List[float] = []
    bt = 0
    while True:
        sec = float(tick_to_sec(bt))
        if sec > eff_dur + 0.01:
            break
        beat_times.append(round(sec, 4))
        bt += TARGET_TPB

    tempo_meta: Dict[str, Any] = {
        "chart_version": CHART_VERSION,
        "global_bpm": tempo_changes[0]["bpm"],
        "duration_sec": round(eff_dur, 4),
        "beat_times": beat_times,
        "tempo_changes": tempo_changes,
        "source": "clone_hero_import",
    }
    return out_mid, tempo_meta


def _resolve_unique_slug(base_slug: str, paths: Dict[str, Path]) -> str:
    slug = re.sub(r"[^a-z0-9_-]+", "_", (base_slug or "imported_song").lower()).strip("_") or "imported_song"
    candidate = slug
    idx = 2
    while (
        (paths["ready_to_edit"] / candidate).exists()
        or (paths["work"] / candidate).exists()
        or (paths["inbox"] / candidate).exists()
    ):
        candidate = f"{slug}_{idx}"
        idx += 1
    return candidate


def import_clone_hero_zip(
    zip_path: Path,
    *,
    slug: Optional[str] = None,
    config_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Import a Clone Hero `.zip` into `inbox/`, `work/`, and `ready_to_edit/` ready for editing & GHWT:DE export."""
    bootstrap_env()
    zip_path = Path(zip_path)
    if not zip_path.is_file():
        raise FileNotFoundError(f"Clone Hero ZIP not found: {zip_path}")
    if not zipfile.is_zipfile(str(zip_path)):
        raise ValueError(f"File is not a valid ZIP archive: {zip_path.name}")

    cfg = load_config(config_path)
    cfg_root = config_path.resolve().parent if config_path is not None else PROJECT_ROOT
    paths = resolve_paths(cfg, root=cfg_root)

    with tempfile.TemporaryDirectory(prefix="ghwt_ch_import_") as tmp_s:
        tmp_dir = Path(tmp_s)
        extract_dir = tmp_dir / "extracted"
        extract_dir.mkdir(parents=True, exist_ok=True)
        _safe_extract_zip(zip_path, extract_dir)
        song_root = _find_song_root(extract_dir)

        files_by_lower: Dict[str, Path] = {
            f.name.lower(): f for f in song_root.iterdir() if f.is_file()
        }

        # 1. Read song.ini metadata
        ini_data = parse_clone_hero_song_ini(files_by_lower.get("song.ini", song_root / "song.ini"))

        # 2. Locate chart file (prefer notes.mid if present, else notes.chart)
        chart_mid_path = files_by_lower.get("notes.mid") or next(
            (p for name, p in sorted(files_by_lower.items()) if name.endswith(".mid")),
            None,
        )
        chart_txt_path = files_by_lower.get("notes.chart") or next(
            (p for name, p in sorted(files_by_lower.items()) if name.endswith(".chart")),
            None,
        )
        if chart_mid_path is None and chart_txt_path is None:
            raise ValueError("Clone Hero ZIP is missing both `notes.mid` and `notes.chart`.")

        chart_format = "mid"
        chart_meta: Dict[str, str] = {}
        offset_sec = 0.0
        if chart_mid_path is not None:
            try:
                raw_mid = mido.MidiFile(str(chart_mid_path), charset="utf-8")
            except UnicodeDecodeError:
                raw_mid = mido.MidiFile(str(chart_mid_path), charset="latin-1")
        else:
            assert chart_txt_path is not None
            chart_format = "chart"
            raw_mid, parsed_extra = parse_chart_to_midi(chart_txt_path)
            chart_meta = parsed_extra.get("song_meta", {})
            offset_sec = float(parsed_extra.get("offset_sec", 0.0) or 0.0)

        # Combine song.ini delay (ms) + chart Offset (s)
        delay_ms = 0.0
        if "delay" in ini_data:
            try:
                delay_ms = float(ini_data["delay"])
            except ValueError:
                delay_ms = 0.0
        delay_ms += offset_sec * 1000.0
        audio_lead_silence = abs(delay_ms) / 1000.0 if delay_ms < 0.0 else 0.0

        # Resolve Artist / Title / Year / Genre
        artist = strip_download_junk(ini_data.get("artist") or chart_meta.get("artist") or "")
        title = strip_download_junk(ini_data.get("name") or chart_meta.get("name") or "")
        if not title:
            fallback_name = song_root.name if song_root != extract_dir else zip_path.stem
            if " - " in fallback_name and not artist:
                a_part, t_part = fallback_name.split(" - ", 1)
                artist, title = a_part.strip(), t_part.strip()
            else:
                title = fallback_name.strip() or "Imported Song"
        if not artist:
            artist = "Unknown Artist"

        year: Optional[int] = None
        raw_year = ini_data.get("year") or chart_meta.get("year") or ""
        ym = re.search(r"(19\d{2}|20\d{2})", raw_year)
        if ym:
            year = int(ym.group(1))
        genre = (ini_data.get("genre") or chart_meta.get("genre") or "Rock").strip() or "Rock"

        # Resolve destination slug
        if slug:
            final_slug = re.sub(r"[^a-z0-9_-]+", "_", slug.strip().lower()).strip("_") or "imported_song"
        else:
            final_slug = _resolve_unique_slug(make_clean_slug(artist, title, fallback=zip_path.stem), paths)

        # 3. Decode audio files inside the ZIP to 44.1 kHz 16-bit stereo WAV
        decoded_dir = tmp_dir / "decoded"
        decoded_dir.mkdir(parents=True, exist_ok=True)

        audio_files: Dict[str, Path] = {}
        for lname, fpath in sorted(files_by_lower.items()):
            stem_key = Path(lname).stem.lower()
            ext = Path(lname).suffix.lower()
            if ext not in _AUDIO_EXTS or stem_key == "preview":
                continue
            if stem_key not in audio_files:
                audio_files[stem_key] = fpath

        if not audio_files:
            raise ValueError("Clone Hero ZIP contains no supported audio files (.ogg/.opus/.mp3/.wav/.flac).")

        decoded_wavs: Dict[str, Path] = {}
        for stem_key, src_audio in audio_files.items():
            dst_w = decoded_dir / f"{stem_key}.wav"
            _decode_audio_to_wav(src_audio, dst_w, target_sr=TARGET_SR)
            decoded_wavs[stem_key] = dst_w

        # Prepare destination workspace folders
        in_dir = paths["inbox"] / final_slug
        work_dir = paths["work"] / final_slug
        ready_dir = paths["ready_to_edit"] / final_slug
        stems_dir = ready_dir / "stems"
        for d in (in_dir, work_dir, stems_dir):
            d.mkdir(parents=True, exist_ok=True)

        # Group stems cleanly into GHWT_Factory stem slots
        guitar_srcs = [decoded_wavs[k] for k in ("guitar",) if k in decoded_wavs]
        bass_srcs = [decoded_wavs[k] for k in ("bass",) if k in decoded_wavs]
        if not bass_srcs and "rhythm" in decoded_wavs:
            bass_srcs = [decoded_wavs["rhythm"]]
        drum_srcs = [
            decoded_wavs[k]
            for k in ("drums", "drums_1", "drums_2", "drums_3", "drums_4")
            if k in decoded_wavs
        ]
        vocal_srcs = [decoded_wavs[k] for k in ("vocals", "vocals_1", "vocals_2") if k in decoded_wavs]
        backing_srcs = [decoded_wavs[k] for k in ("song", "keys", "crowd", "backing") if k in decoded_wavs]
        # Catch any other audio filename (e.g. `audio.ogg`) if none of the standard names matched
        used_keys = {"guitar", "bass", "rhythm", "drums", "drums_1", "drums_2", "drums_3", "drums_4", "vocals", "vocals_1", "vocals_2", "song", "keys", "crowd", "backing"}
        other_extra = [p for k, p in decoded_wavs.items() if k not in used_keys]
        if other_extra and not backing_srcs:
            backing_srcs.extend(other_extra)

        has_separated_stems = bool(guitar_srcs or bass_srcs or drum_srcs or vocal_srcs)
        duration_sec = 0.0
        staged_stems: List[str] = []

        if has_separated_stems:
            if guitar_srcs:
                duration_sec = max(duration_sec, _mix_wavs(guitar_srcs, stems_dir / "guitar.wav", audio_lead_silence))
                staged_stems.append("guitar.wav")
            if bass_srcs:
                duration_sec = max(duration_sec, _mix_wavs(bass_srcs, stems_dir / "bass.wav", audio_lead_silence))
                staged_stems.append("bass.wav")
            if drum_srcs:
                duration_sec = max(duration_sec, _mix_wavs(drum_srcs, stems_dir / "drums.wav", audio_lead_silence))
                staged_stems.append("drums.wav")
            if vocal_srcs:
                duration_sec = max(duration_sec, _mix_wavs(vocal_srcs, stems_dir / "vocals.wav", audio_lead_silence))
                staged_stems.append("vocals.wav")
            if backing_srcs:
                duration_sec = max(duration_sec, _mix_wavs(backing_srcs, stems_dir / "other.wav", audio_lead_silence))
                staged_stems.append("other.wav")

            mix_inputs = [stems_dir / s for s in staged_stems]
            duration_sec = max(duration_sec, _mix_wavs(mix_inputs, stems_dir / "song.wav", lead_silence_sec=0.0))
            staged_stems.append("song.wav")
        else:
            # Single-track Clone Hero song: place full mix in both `other.wav` (GHWT backing bus + GUI playback)
            # and `song.wav` (master mix for preview/duration/Demucs if ever re-run).
            single_srcs = backing_srcs or list(decoded_wavs.values())
            duration_sec = _mix_wavs(single_srcs, stems_dir / "other.wav", audio_lead_silence)
            shutil.copy2(stems_dir / "other.wav", stems_dir / "song.wav")
            staged_stems.extend(["other.wav", "song.wav"])

        # Copy master audio into inbox/<slug>/audio.wav for clean project completeness
        inbox_audio = in_dir / "audio.wav"
        shutil.copy2(stems_dir / "song.wav", inbox_audio)

        # 4. Normalize MIDI -> 480 TPB GHWT notes.mid & tempo_meta.json
        sanitize = bool(cfg.get("vocals", {}).get("sanitize_hungarian_fonts", True))
        norm_mid, tempo_meta = normalize_imported_midi(
            raw_mid,
            delay_ms=max(0.0, delay_ms),
            duration_sec=duration_sec,
            sanitize_fonts=sanitize,
        )
        notes_mid_path = ready_dir / "notes.mid"
        norm_mid.save(str(notes_mid_path))

        # Write tempo_meta.json & tempo.mid
        (work_dir / "tempo_meta.json").write_text(json.dumps(tempo_meta, indent=2), encoding="utf-8")
        _stage1_mod().write_tempo_midi(tempo_meta, work_dir / "tempo.mid")

        # 5. Write inbox meta.yaml & work blueprint.json
        meta_yaml = {
            "artist": artist,
            "title": title,
            "genre": genre,
            "language": "auto",
            "guitar_source": "guitar",
            "imported_from": f"clone_hero_zip:{zip_path.name}",
        }
        if year is not None:
            meta_yaml["year"] = year
        (in_dir / "meta.yaml").write_text(yaml.safe_dump(meta_yaml, allow_unicode=True, sort_keys=False), encoding="utf-8")

        blueprint = SongBlueprint(
            meta=SongMeta(
                slug=final_slug,
                artist=artist,
                title=title,
                year=year,
                genre=genre,
                language="auto",
                guitar_source="guitar",
                source_audio=str(inbox_audio.resolve()),
                has_instruments_midi=True,
                instruments_midi_path=str(notes_mid_path.resolve()),
            )
        )
        (work_dir / "blueprint.json").write_text(blueprint.model_dump_json(indent=2), encoding="utf-8")

        # 6. Validate MIDI, write QA report + review_notes.md, and build REAPER (.rpp) + GHWT song.ini
        req_tracks = list(cfg.get("validation", {}).get("required_tracks", [])) or None
        qa_report = validate_midi_file(
            notes_mid_path,
            slug=final_slug,
            sanitize_hungarian_fonts=sanitize,
            required_tracks=req_tracks,
        )
        (work_dir / "qa_report.json").write_text(qa_report.model_dump_json(indent=2), encoding="utf-8")
        (ready_dir / "review_notes.md").write_text(
            render_review_notes_md(
                qa_report,
                extra_meta={
                    "global_bpm": tempo_meta.get("global_bpm"),
                    "duration_sec": tempo_meta.get("duration_sec"),
                },
            ),
            encoding="utf-8",
        )

        # Mark stages 00..04 done so Stage 05 and the GUI see a complete, ready-to-edit song
        manifest = load_manifest(paths["work"], final_slug)
        import_note = (
            f"Imported from Clone Hero ZIP '{zip_path.name}' "
            f"(format=.{chart_format}, stems={len(staged_stems)}, delay_ms={round(delay_ms, 1)})"
        )
        for st_name in STAGE_ORDER[:-1]:
            mark_stage_done(paths["work"], manifest, st_name, artifacts={}, notes=[import_note])

        # Stage 05: Generate REAPER project & GHWT song.ini (respects config_path!)
        rpp_path = _reaper_mod().run_build_reaper(final_slug, config_path=config_path)

        # Reload manifest to ensure stage 05 recorded cleanly
        manifest = load_manifest(paths["work"], final_slug)
        save_manifest(paths["work"], manifest)

        # Count Expert & Hard notes per instrument for quick user feedback
        track_counts: Dict[str, int] = {}
        for tr in norm_mid.tracks:
            tn = next((m.name.strip().upper() for m in tr if m.type == "track_name"), "")
            if tn in ("PART GUITAR", "PART BASS", "PART DRUMS", "PART VOCALS"):
                track_counts[tn] = sum(1 for m in tr if m.type == "note_on" and m.velocity > 0)

        return {
            "ok": True,
            "slug": final_slug,
            "artist": artist,
            "title": title,
            "year": year,
            "genre": genre,
            "chart_format": chart_format,
            "delay_ms": round(delay_ms, 1),
            "duration_sec": round(duration_sec, 3),
            "global_bpm": tempo_meta.get("global_bpm"),
            "has_separated_stems": has_separated_stems,
            "stems": staged_stems,
            "track_counts": track_counts,
            "notes_mid": str(notes_mid_path.resolve()),
            "reaper_rpp": str(rpp_path.resolve()),
            "qa": qa_report.model_dump(),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Import a Clone Hero ZIP song into GHWT_Factory")
    parser.add_argument("zip_file", type=Path, help="Path to Clone Hero .zip archive")
    parser.add_argument("--slug", default=None, help="Optional custom song slug")
    parser.add_argument("--config", type=Path, default=None, help="Optional config.yaml path")
    args = parser.parse_args()

    res = import_clone_hero_zip(args.zip_file, slug=args.slug, config_path=args.config)
    print(
        f"[import_clone_hero] PASS | slug={res['slug']} | {res['artist']} - {res['title']} | "
        f"format=.{res['chart_format']} | stems={len(res['stems'])} | QA valid={res['qa']['valid']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
