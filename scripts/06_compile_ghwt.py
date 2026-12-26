"""Stage 06: Compile a playable Guitar Hero World Tour: Definitive Edition (GHWT:DE) song mod.

Converts a finished `ready_to_edit/<slug>/` REAPER project (`notes.mid` + `stems/*.wav`)
into a drop-in GHWT:DE mod folder matching the exact structure loaded by `DATA\\MODS\\`:

    exports/GHWT_DE/<checksum>/
      song.ini                                  ([ModInfo] + [SongInfo], 100% pure ASCII)
      Content/
        a<checksum>_song.pak.xen                (Neversoft compiled chart / QB / venue PAK)
        Music/
          <checksum>_1.fsb.xen                  (FMOD FSB4: Drums)
          <checksum>_2.fsb.xen                  (FMOD FSB4: Guitar / Bass / Vocals)
          <checksum>_3.fsb.xen                  (FMOD FSB4: Backing / Synth / Crowd)
          <checksum>_preview.fsb.xen            (FMOD FSB4: 30s Song Select Preview)

GHWT:DE Compatibility Guarantees:
- Formats ALL accented text to 100% pure ASCII (default `creative` mode: `Pa'l Utcai Fiu'k`,
  `O''szi vila'gve'ge`, `o:`, `o''`; configurable via `vocals.ghwt_accent_mode`:
  `creative` | `digraph` | `plain`) in `song.ini` and in every `PART VOCALS` / `EVENTS`
  MIDI text/lyric event before compiling `.pak.xen` so band names never truncate on
  non-ASCII bytes and lyrics stay readable in-game.
- Guarantees a bar-aligned lead-in runway (`>= 2.5s`, always >= 2.0s minimum) before the first
  playable note by prepending silent frames to staged WAV stems and shifting MIDI ticks cleanly.
- Uses AddyMills' open-source `Honeycomb-CLI` cached inside `./.cache/tools/honeycomb-cli/`
  (zero `C:` bloat) + FFmpeg.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib
import math
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import mido
import numpy as np
import soundfile as sf

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.chord_analyzer import make_clean_slug, strip_download_junk
from scripts.common import PROJECT_ROOT, SongBlueprint, bootstrap_env, load_config, resolve_paths
from scripts.hu_syllabify import format_ghwt_ascii, strip_accents_ascii
from scripts.midi_editor import compute_song_timing_plan
from scripts.validate_midi import _build_tick_to_sec_converter

HONEYCOMB_CLI_URL = (
    "https://github.com/AddyMills/Honeycomb-CLI/releases/download/"
    "20251010/Honeycomb-CLI-Windows-2025-10-10_Release.7z"
)
MIN_LEAD_IN_SECONDS = 2.5


def make_ghwt_checksum(artist: str, title: str, fallback: str = "ghwtsong") -> str:
    """Create a strict GHWT:DE-safe ASCII alphanumeric checksum (<= 24 chars, non-digit start)."""
    clean_artist = strip_download_junk(artist or "")
    clean_title = strip_download_junk(title or "")
    raw_slug = make_clean_slug(clean_artist, clean_title, fallback=fallback)
    alnum = re.sub(r"[^a-z0-9]+", "", raw_slug.lower())
    if not alnum:
        alnum = re.sub(r"[^a-z0-9]+", "", (fallback or "ghwtsong").lower()) or "ghwtsong"
    if alnum[0].isdigit():
        alnum = f"s{alnum}"
    return alnum[:24]


def detect_preview_start_ms(notes_mid_path: Path, duration_sec: float) -> int:
    """Pick a good 30-second song-select preview start time (first chorus or ~25% into track)."""
    max_start_sec = max(0.0, duration_sec - 35.0)
    try:
        mid = mido.MidiFile(str(notes_mid_path), charset="utf-8")
    except Exception:
        try:
            mid = mido.MidiFile(str(notes_mid_path), charset="latin-1")
        except Exception:
            mid = None

    if mid is not None:
        tick_to_sec = _build_tick_to_sec_converter(mid)
        for tr in mid.tracks:
            tname = ""
            for msg in tr:
                if msg.type == "track_name":
                    tname = msg.name.strip()
                    break
            if tname != "EVENTS":
                continue
            abs_t = 0
            for msg in tr:
                abs_t += msg.time
                if msg.type == "text" and msg.text.startswith("[section ") and msg.text.endswith("]"):
                    sec_name = msg.text[len("[section ") : -1].strip().lower()
                    if any(k in sec_name for k in ("chorus", "refr", "hook", "main_riff")):
                        sec_t = tick_to_sec(abs_t)
                        if 5.0 <= sec_t <= max_start_sec:
                            return int(round(sec_t * 1000.0))

    default_sec = min(max_start_sec, max(0.0, duration_sec * 0.25))
    return int(round(default_sec * 1000.0))


def compute_lead_in_padding(
    notes_mid_path: Path,
    min_lead_in_sec: float = MIN_LEAD_IN_SECONDS,
) -> Tuple[int, float, float]:
    """Return `(pad_ticks, pad_sec, first_note_sec)` needed so the first note starts >= `min_lead_in_sec`.

    Pads by whole 4/4 bars at the song's initial tempo so Beat 1 barlines remain 100% grid-aligned.
    """
    try:
        mid = mido.MidiFile(str(notes_mid_path), charset="utf-8")
    except UnicodeDecodeError:
        mid = mido.MidiFile(str(notes_mid_path), charset="latin-1")

    tpb = mid.ticks_per_beat or 480
    tick_to_sec = _build_tick_to_sec_converter(mid)

    initial_tempo = 500000  # 120 BPM default
    if mid.tracks:
        for msg in mid.tracks[0]:
            if msg.type == "set_tempo":
                initial_tempo = msg.tempo
                break

    first_note_sec: Optional[float] = None
    playable_tracks = {"PART GUITAR", "PART BASS", "PART DRUMS", "PART VOCALS"}
    for tr in mid.tracks:
        tname = ""
        for msg in tr:
            if msg.type == "track_name":
                tname = msg.name.strip().upper()
                break
        if tname not in playable_tracks:
            continue
        abs_t = 0
        for msg in tr:
            abs_t += msg.time
            if msg.type == "note_on" and msg.velocity > 0:
                if tname == "PART VOCALS" and not (36 <= msg.note <= 84):
                    continue
                if tname != "PART VOCALS" and not (60 <= msg.note <= 100):
                    continue
                sec = tick_to_sec(abs_t)
                if first_note_sec is None or sec < first_note_sec:
                    first_note_sec = sec
                break

    if first_note_sec is None or first_note_sec >= min_lead_in_sec:
        return 0, 0.0, float(first_note_sec or 0.0)

    bar_ticks = 4 * tpb
    bar_sec = float(mido.tick2second(bar_ticks, tpb, initial_tempo))
    if bar_sec <= 0.1:
        bar_sec = 2.0
    pad_bars = max(1, int(math.ceil((min_lead_in_sec - first_note_sec) / bar_sec)))
    pad_ticks = pad_bars * bar_ticks
    pad_sec = float(mido.tick2second(pad_ticks, tpb, initial_tempo))
    return pad_ticks, pad_sec, float(first_note_sec)


def repair_ghwt_vocals_track(
    tr: mido.MidiTrack,
    *,
    tpb: int = 480,
    strip_accents: bool = True,
    accent_mode: str = "creative",
) -> mido.MidiTrack:
    """Repair a `PART VOCALS` track so Honeycomb-CLI never fails with missing-lyric vocal notes.

    Guarantees:
    - Every vocal melody note (MIDI 36..84) has a non-empty `lyrics` MetaMessage at its EXACT
      `note_on` tick (snapping slightly offset lyrics within ±60 ticks, converting adjacent
      lyric-less melisma/slide notes to `+`, dropping isolated clamped percussion hits at 84,
      and falling back to `oh` for phrase-initial notes whose lyric was missing/stripped).
    - Strict monophony on melody notes and non-overlapping Note 105 phrases enclosing all notes.
    - No phrase starts on a `+` slide marker.
    """
    track_name = "PART VOCALS"
    abs_t = 0
    active: Dict[Tuple[int, int], Tuple[int, int]] = {}  # (ch, pitch) -> (st, vel)
    intervals: List[Tuple[int, int, int, int, int]] = []  # (st, en, pitch, vel, ch)
    lyrics_raw: List[Tuple[int, str]] = []
    text_fallback_lyrics: List[Tuple[int, str]] = []
    other_metas: List[Tuple[int, int, mido.Message]] = []

    def _clean_lyric_text(raw_txt: str) -> str:
        t = (raw_txt or "").strip()
        if not t:
            return ""
        if strip_accents:
            t = format_ghwt_ascii(t, mode=accent_mode).strip()
        return t

    for order_i, msg in enumerate(tr):
        abs_t += msg.time
        if msg.is_meta and msg.type == "track_name":
            track_name = format_ghwt_ascii(msg.name, mode="plain") if strip_accents else msg.name
            continue
        if msg.is_meta and msg.type == "end_of_track":
            continue
        if msg.is_meta and msg.type == "lyrics":
            cleaned = _clean_lyric_text(msg.text)
            if cleaned:
                lyrics_raw.append((abs_t, cleaned))
            continue
        if msg.is_meta and msg.type == "text":
            raw_t = (msg.text or "").strip()
            if raw_t and not (raw_t.startswith("[") and raw_t.endswith("]")):
                cleaned = _clean_lyric_text(raw_t)
                if cleaned:
                    text_fallback_lyrics.append((abs_t, cleaned))
                continue
            nm = msg.copy(time=0)
            if strip_accents:
                nm = nm.copy(text=format_ghwt_ascii(nm.text, mode=accent_mode))
            other_metas.append((abs_t, order_i, nm))
            continue
        if msg.type == "note_on" and msg.velocity > 0:
            key = (int(getattr(msg, "channel", 0)), int(msg.note))
            if key in active:
                st_old, vel_old = active.pop(key)
                if abs_t > st_old:
                    intervals.append((st_old, abs_t, key[1], vel_old, key[0]))
            active[key] = (abs_t, int(msg.velocity))
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            key = (int(getattr(msg, "channel", 0)), int(msg.note))
            if key in active:
                st_old, vel_old = active.pop(key)
                if abs_t > st_old:
                    intervals.append((st_old, abs_t, key[1], vel_old, key[0]))
        else:
            other_metas.append((abs_t, order_i, msg.copy(time=0)))

    for (ch, pitch), (st_old, vel_old) in active.items():
        intervals.append((st_old, st_old + 60, pitch, vel_old, ch))

    melody_raw = sorted([n for n in intervals if 36 <= n[2] <= 84], key=lambda x: (x[0], x[1]))
    phrases_raw = sorted([n for n in intervals if n[2] == 105], key=lambda x: (x[0], x[1]))
    special_notes = [n for n in intervals if n[2] in (106, 116)]

    # Enforce strict monophony on melody notes
    melody: List[Tuple[int, int, int, int, int]] = []
    for st, en, pitch, vel, ch in melody_raw:
        if melody:
            pst, pen, pp, pv, pch = melody[-1]
            if st < pen + 4:
                if st <= pst + 15:
                    continue
                melody[-1] = (pst, max(pst + 15, st - 4), pp, pv, pch)
        melody.append((st, max(st + 15, en), pitch, vel, ch))

    out_tr = mido.MidiTrack()
    out_tr.append(mido.MetaMessage("track_name", name=track_name or "PART VOCALS", time=0))
    if not melody:
        out_tr.append(mido.MetaMessage("end_of_track", time=0))
        return out_tr

    # Merge explicit `lyrics` with fallback non-bracketed `text` events where no lyric tick exists
    lyric_ticks_seen = {tk for tk, _ in lyrics_raw}
    all_lyrics: List[Tuple[int, str]] = list(lyrics_raw)
    for tk, txt in text_fallback_lyrics:
        if tk not in lyric_ticks_seen:
            all_lyrics.append((tk, txt))
            lyric_ticks_seen.add(tk)
    all_lyrics.sort(key=lambda x: x[0])

    # Build clean phrase boundaries first so we know whether two notes share a phrase
    clean_phrases: List[Tuple[int, int, int, int, int]] = []
    for ps, pe, pp, pv, pch in phrases_raw:
        if clean_phrases and ps < clean_phrases[-1][1] + 15:
            prev = clean_phrases[-1]
            clean_phrases[-1] = (prev[0], max(prev[1], pe), prev[2], prev[3], prev[4])
        else:
            clean_phrases.append((ps, pe, pp, pv, pch))

    def _same_phrase(prev_en: int, cur_st: int) -> bool:
        if not clean_phrases:
            return (cur_st - prev_en) <= 2 * tpb
        for ps, pe, _, _, _ in clean_phrases:
            if ps <= prev_en <= pe + 20 and ps <= cur_st <= pe + 20:
                return True
        return False

    # Pass 1 & 2: Match lyrics to melody notes (exact tick first, then nearest within ±60 ticks)
    used_lyr = [False] * len(all_lyrics)
    assigned_lyrics: List[Optional[str]] = [None] * len(melody)

    # Pass 1: exact tick match
    by_tick: Dict[int, List[int]] = {}
    for l_idx, (ltk, _) in enumerate(all_lyrics):
        by_tick.setdefault(ltk, []).append(l_idx)
    for m_idx, (st, _, _, _, _) in enumerate(melody):
        cand_list = by_tick.get(st)
        if cand_list:
            for l_idx in cand_list:
                if not used_lyr[l_idx]:
                    used_lyr[l_idx] = True
                    assigned_lyrics[m_idx] = all_lyrics[l_idx][1]
                    break

    # Pass 2: snap nearest unused lyric within ±60 ticks (1/8 beat)
    snap_tol = max(30, int(round(tpb / 8)))
    for m_idx, (st, _, _, _, _) in enumerate(melody):
        if assigned_lyrics[m_idx] is not None:
            continue
        best_l = -1
        best_dist = snap_tol + 1
        for l_idx, (ltk, _) in enumerate(all_lyrics):
            if used_lyr[l_idx]:
                continue
            d = abs(ltk - st)
            if d <= snap_tol and d < best_dist:
                best_dist = d
                best_l = l_idx
        if best_l >= 0:
            used_lyr[best_l] = True
            assigned_lyrics[m_idx] = all_lyrics[best_l][1]

    # Pass 3: Resolve any remaining lyric-less melody notes
    final_melody: List[Tuple[int, int, int, int, int]] = []
    final_lyrics: List[str] = []
    for m_idx, note_t in enumerate(melody):
        st, en, pitch, vel, ch = note_t
        lyr = assigned_lyrics[m_idx]
        if lyr is None:
            prev_gap = (st - final_melody[-1][1]) if final_melody else 999999
            next_gap = (melody[m_idx + 1][0] - en) if (m_idx + 1 < len(melody)) else 999999
            # Drop isolated short pitch-84 hits with no lyric (clamped Rock Band MIDI 96 tambourine)
            if pitch == 84 and (en - st) <= 180 and prev_gap > 240 and next_gap > 240:
                continue
            if final_melody and prev_gap <= 2 * tpb and _same_phrase(final_melody[-1][1], st):
                lyr = "+"
            else:
                lyr = "oh"
        final_melody.append(note_t)
        final_lyrics.append(lyr)

    if not final_melody:
        out_tr.append(mido.MetaMessage("end_of_track", time=0))
        return out_tr

    # Rebuild/validate Note 105 phrases enclosing every surviving melody note
    surviving_phrases: List[Tuple[int, int, int, int, int]] = []
    for ps, pe, pp, pv, pch in clean_phrases:
        if any(ps <= m[0] and m[1] <= pe + 20 for m in final_melody):
            surviving_phrases.append((ps, pe, pp, pv, pch))

    if not surviving_phrases or not all(
        any(ps <= m[0] and m[1] <= pe + 20 for ps, pe, _, _, _ in surviving_phrases) for m in final_melody
    ):
        surviving_phrases = []
        p_st, p_en = final_melody[0][0], final_melody[0][1]
        for m in final_melody[1:]:
            if m[0] - p_en > 2 * tpb:
                surviving_phrases.append((p_st, p_en + 15, 105, 100, 0))
                p_st = m[0]
            p_en = max(p_en, m[1])
        surviving_phrases.append((p_st, p_en + 15, 105, 100, 0))

    # Never allow the first note of a Note 105 phrase to be a '+' pitch-slide marker
    for ps, pe, _, _, _ in surviving_phrases:
        for idx_m, m in enumerate(final_melody):
            if ps <= m[0] <= pe + 20:
                if final_lyrics[idx_m] == "+":
                    final_lyrics[idx_m] = "oh"
                break

    # Emit sorted events: 0=note_off, 1=phrase 105 note_on, 2=lyrics/meta, 3=melody/special note_on
    tr_evs: List[Tuple[int, int, mido.Message]] = []
    for ps, pe, pp, pv, pch in surviving_phrases:
        tr_evs.append((ps, 1, mido.Message("note_on", note=pp, velocity=pv, channel=pch, time=0)))
        tr_evs.append((pe, 0, mido.Message("note_off", note=pp, velocity=0, channel=pch, time=0)))
    for ev_t, _, nm in other_metas:
        tr_evs.append((ev_t, 2, nm))
    for (st, en, pitch, vel, ch), lyr in zip(final_melody, final_lyrics):
        tr_evs.append((st, 2, mido.MetaMessage("lyrics", text=lyr, time=0)))
        tr_evs.append((st, 3, mido.Message("note_on", note=pitch, velocity=vel, channel=ch, time=0)))
        tr_evs.append((en, 0, mido.Message("note_off", note=pitch, velocity=0, channel=ch, time=0)))
    for st, en, pitch, vel, ch in special_notes:
        tr_evs.append((st, 3, mido.Message("note_on", note=pitch, velocity=vel, channel=ch, time=0)))
        tr_evs.append((en, 0, mido.Message("note_off", note=pitch, velocity=0, channel=ch, time=0)))

    tr_evs.sort(key=lambda x: (x[0], x[1]))
    last_t = 0
    for ev_t, _, ev_msg in tr_evs:
        out_tr.append(ev_msg.copy(time=max(0, ev_t - last_t)))
        last_t = ev_t
    out_tr.append(mido.MetaMessage("end_of_track", time=0))
    return out_tr


def prepare_ghwt_midi(
    src_mid_path: Path,
    dst_mid_path: Path,
    pad_ticks: int = 0,
    strip_accents: bool = True,
    accent_mode: str = "creative",
    trim_start_ticks: int = 0,
    end_tick: Optional[int] = None,
) -> None:
    """Copy `notes.mid` to `dst_mid_path`, formatting accents, shifting by `pad_ticks - trim_start_ticks`, and trimming at `end_tick`."""
    try:
        src = mido.MidiFile(str(src_mid_path), charset="utf-8")
    except UnicodeDecodeError:
        src = mido.MidiFile(str(src_mid_path), charset="latin-1")

    tpb = src.ticks_per_beat or 480
    pad_t = max(0, int(pad_ticks))
    trim_t = max(0, int(trim_start_ticks))
    cut_end_t = int(end_tick) if end_tick is not None else None
    out = mido.MidiFile(type=src.type, ticks_per_beat=tpb, charset="utf-8")

    def _clean_meta(msg: mido.Message) -> mido.Message:
        new_msg = msg.copy(time=0)
        if strip_accents and new_msg.is_meta:
            if new_msg.type in ("lyrics", "text"):
                new_msg = new_msg.copy(text=format_ghwt_ascii(new_msg.text, mode=accent_mode))
            elif new_msg.type == "track_name":
                new_msg = new_msg.copy(name=format_ghwt_ascii(new_msg.name, mode="plain"))
        return new_msg

    # Fast, exact path when neither start-trim nor end-cut is active
    if trim_t <= 0 and cut_end_t is None:
        for tr_idx, tr in enumerate(src.tracks):
            tname = ""
            for msg in tr:
                if msg.type == "track_name":
                    tname = msg.name.strip().upper()
                    break

            abs_events: List[Tuple[int, int, mido.Message]] = []
            abs_t = 0
            for order_i, msg in enumerate(tr):
                abs_t += msg.time
                if msg.type == "end_of_track":
                    continue

                new_msg = _clean_meta(msg)
                shifted_t = abs_t
                if pad_t > 0:
                    keep_at_zero = (
                        (new_msg.is_meta and new_msg.type == "track_name")
                        or (
                            tr_idx == 0
                            and abs_t == 0
                            and new_msg.is_meta
                            and new_msg.type in ("set_tempo", "time_signature")
                        )
                        or (
                            tname == "EVENTS"
                            and abs_t == 0
                            and new_msg.is_meta
                            and new_msg.type == "text"
                            and new_msg.text.strip().lower() == "[music_start]"
                        )
                    )
                    if not keep_at_zero:
                        shifted_t = abs_t + pad_t

                abs_events.append((shifted_t, order_i, new_msg))

            abs_events.sort(key=lambda x: (x[0], x[1]))
            new_tr = mido.MidiTrack()
            last_t = 0
            for ev_t, _, ev_msg in abs_events:
                new_tr.append(ev_msg.copy(time=max(0, ev_t - last_t)))
                last_t = ev_t
            new_tr.append(mido.MetaMessage("end_of_track", time=0))
            if tname == "PART VOCALS":
                new_tr = repair_ghwt_vocals_track(
                    new_tr,
                    tpb=tpb,
                    strip_accents=strip_accents,
                    accent_mode=accent_mode,
                )
            out.tracks.append(new_tr)

        out.save(str(dst_mid_path))
        return

    # Full start-trim / end-trim path: preserves paired notes, Track 0 tempo state at trim_t, and valid EVENTS/VOCALS
    exported_end_t: Optional[int] = (
        max(4 * tpb, (cut_end_t - trim_t) + pad_t) if cut_end_t is not None else None
    )

    def _map_tick(src_t: int) -> int:
        return max(0, (src_t - trim_t) + pad_t)

    for tr_idx, tr in enumerate(src.tracks):
        tname = ""
        track_name_msg: Optional[mido.Message] = None
        for msg in tr:
            if msg.type == "track_name":
                tname = msg.name.strip().upper()
                track_name_msg = _clean_meta(msg)
                break

        # Track 0: TEMPO map
        if tr_idx == 0:
            active_tempo: Optional[mido.Message] = None
            active_ts: Optional[mido.Message] = None
            later_evs: List[Tuple[int, int, mido.Message]] = []
            abs_t = 0
            for order_i, msg in enumerate(tr):
                abs_t += msg.time
                if msg.is_meta and msg.type in ("track_name", "end_of_track"):
                    continue
                nm = _clean_meta(msg)
                if nm.is_meta and nm.type == "set_tempo":
                    if abs_t <= trim_t:
                        active_tempo = nm
                    elif cut_end_t is None or abs_t <= cut_end_t:
                        later_evs.append((_map_tick(abs_t), order_i, nm))
                elif nm.is_meta and nm.type == "time_signature":
                    if abs_t <= trim_t:
                        active_ts = nm
                    elif cut_end_t is None or abs_t <= cut_end_t:
                        later_evs.append((_map_tick(abs_t), order_i, nm))
                elif abs_t >= trim_t and (cut_end_t is None or abs_t <= cut_end_t):
                    later_evs.append((_map_tick(abs_t), order_i, nm))

            t0_evs: List[Tuple[int, int, mido.Message]] = []
            if track_name_msg is not None:
                t0_evs.append((0, -10, track_name_msg))
            if active_ts is not None:
                t0_evs.append((0, -5, active_ts))
            else:
                t0_evs.append((0, -5, mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0)))
            if active_tempo is not None:
                t0_evs.append((0, -4, active_tempo))
            else:
                t0_evs.append((0, -4, mido.MetaMessage("set_tempo", tempo=500000, time=0)))
            t0_evs.extend(later_evs)
            t0_evs.sort(key=lambda x: (x[0], x[1]))

            new_tr = mido.MidiTrack()
            last_t = 0
            for ev_t, _, ev_msg in t0_evs:
                new_tr.append(ev_msg.copy(time=max(0, ev_t - last_t)))
                last_t = ev_t
            new_tr.append(mido.MetaMessage("end_of_track", time=0))
            out.tracks.append(new_tr)
            continue

        # Track: EVENTS
        if tname == "EVENTS":
            ev_list: List[Tuple[int, int, mido.Message]] = []
            has_section = False
            abs_t = 0
            music_end_t = (
                max(tpb, exported_end_t - tpb) if exported_end_t is not None else None
            )
            for order_i, msg in enumerate(tr):
                abs_t += msg.time
                if msg.is_meta and msg.type in ("track_name", "end_of_track"):
                    continue
                nm = _clean_meta(msg)
                if nm.is_meta and nm.type == "text":
                    low = nm.text.strip().lower()
                    if low == "[music_start]":
                        ev_list.append((0, -5, nm))
                        continue
                    if low in ("[music_end]", "[end]") and exported_end_t is not None:
                        continue
                    mapped_t = _map_tick(abs_t)
                    if low.startswith("[section ") and low.endswith("]"):
                        if cut_end_t is not None and abs_t > cut_end_t:
                            continue
                        if music_end_t is not None:
                            mapped_t = min(mapped_t, max(0, music_end_t - 120))
                        has_section = True
                        ev_list.append((mapped_t, order_i, nm))
                        continue
                    if cut_end_t is not None and abs_t > cut_end_t:
                        continue
                    ev_list.append((mapped_t, order_i, nm))
                elif cut_end_t is None or abs_t <= cut_end_t:
                    ev_list.append((_map_tick(abs_t), order_i, nm))

            if not any(m.is_meta and m.type == "text" and m.text.strip().lower() == "[music_start]" for _, _, m in ev_list):
                ev_list.append((0, -5, mido.MetaMessage("text", text="[music_start]", time=0)))
            if not has_section:
                ev_list.append((0, -4, mido.MetaMessage("text", text="[section intro]", time=0)))
            if exported_end_t is not None and music_end_t is not None:
                ev_list.append((music_end_t, 1_000_000, mido.MetaMessage("text", text="[music_end]", time=0)))
                ev_list.append((exported_end_t, 1_000_001, mido.MetaMessage("text", text="[end]", time=0)))

            ev_list.sort(key=lambda x: (x[0], x[1]))
            new_tr = mido.MidiTrack()
            if track_name_msg is not None:
                new_tr.append(track_name_msg.copy(time=0))
            last_t = 0
            for ev_t, _, ev_msg in ev_list:
                new_tr.append(ev_msg.copy(time=max(0, ev_t - last_t)))
                last_t = ev_t
            new_tr.append(mido.MetaMessage("end_of_track", time=0))
            out.tracks.append(new_tr)
            continue

        # Instrument & Vocal tracks: pair notes cleanly, clip to [trim_t, cut_end_t], then shift by pad_t
        abs_t = 0
        active_notes: Dict[Tuple[int, int], Tuple[int, int]] = {}  # (ch, pitch) -> (start_tick, vel)
        intervals: List[Tuple[int, int, int, int, int]] = []  # (st, et, pitch, vel, ch)
        other_metas: List[Tuple[int, int, mido.Message]] = []

        for order_i, msg in enumerate(tr):
            abs_t += msg.time
            if msg.is_meta and msg.type in ("track_name", "end_of_track"):
                continue
            if msg.type == "note_on" and msg.velocity > 0:
                key = (int(getattr(msg, "channel", 0)), int(msg.note))
                if key in active_notes:
                    st_old, vel_old = active_notes.pop(key)
                    if abs_t > st_old:
                        intervals.append((st_old, abs_t, key[1], vel_old, key[0]))
                active_notes[key] = (abs_t, int(msg.velocity))
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                key = (int(getattr(msg, "channel", 0)), int(msg.note))
                if key in active_notes:
                    st_old, vel_old = active_notes.pop(key)
                    if abs_t > st_old:
                        intervals.append((st_old, abs_t, key[1], vel_old, key[0]))
            else:
                other_metas.append((abs_t, order_i, _clean_meta(msg)))

        for (ch, pitch), (st_old, vel_old) in active_notes.items():
            intervals.append((st_old, st_old + 60, pitch, vel_old, ch))

        end_limit = (cut_end_t - 30) if cut_end_t is not None else None
        kept_notes: List[Tuple[int, int, int, int, int]] = []
        for st_s, et_s, pitch, vel, ch in intervals:
            if trim_t > 0:
                if et_s <= trim_t + 30:
                    continue
                st_s = max(trim_t, st_s)
            if end_limit is not None:
                if st_s >= end_limit - 30:
                    continue
                et_s = min(end_limit, et_s)
            if et_s <= st_s + 15:
                continue
            new_st = _map_tick(st_s)
            new_et = max(new_st + 30, _map_tick(et_s))
            kept_notes.append((new_st, new_et, pitch, vel, ch))

        # On PART VOCALS, ensure Note 105 phrases stay non-overlapping and enclose every surviving vocal melody note
        if tname == "PART VOCALS":
            melody = sorted(
                [n for n in kept_notes if 36 <= n[2] <= 84],
                key=lambda x: (x[0], x[1]),
            )
            phrases = sorted(
                [n for n in kept_notes if n[2] == 105],
                key=lambda x: (x[0], x[1]),
            )
            special_v = [n for n in kept_notes if n[2] not in (105,) and not (36 <= n[2] <= 84)]

            # Drop phrases that contain no surviving melody notes and ensure every melody note is covered
            clean_phrases: List[Tuple[int, int, int, int, int]] = []
            for ps, pe, p_pitch, p_vel, p_ch in phrases:
                enclosed = [m for m in melody if ps <= m[0] and m[1] <= pe + 20]
                if not enclosed:
                    continue
                if clean_phrases and ps < clean_phrases[-1][1] + 15:
                    prev = clean_phrases[-1]
                    clean_phrases[-1] = (prev[0], max(prev[1], pe), prev[2], prev[3], prev[4])
                else:
                    clean_phrases.append((ps, pe, p_pitch, p_vel, p_ch))

            if melody and not all(any(ps <= m[0] and m[1] <= pe + 20 for ps, pe, _, _, _ in clean_phrases) for m in melody):
                clean_phrases = []
                p_st, p_en = melody[0][0], melody[0][1]
                for m in melody[1:]:
                    if m[0] - p_en > 2 * tpb:
                        clean_phrases.append((p_st, p_en + 15, 105, 100, 0))
                        p_st = m[0]
                    p_en = max(p_en, m[1])
                clean_phrases.append((p_st, p_en + 15, 105, 100, 0))

            kept_notes = clean_phrases + melody + special_v

            # Keep lyric events only within the surviving vocal window (matching surviving notes)
            melody_starts = {m[0] for m in melody}
            filtered_metas: List[Tuple[int, int, mido.Message]] = []
            for src_t, order_i, nm in other_metas:
                if nm.is_meta and nm.type == "lyrics":
                    if src_t < trim_t or (end_limit is not None and src_t >= end_limit - 30):
                        continue
                    mt = _map_tick(src_t)
                    if melody_starts and mt not in melody_starts:
                        # Keep if within 30 ticks of a surviving melody note start
                        if not any(abs(mt - ms) <= 30 for ms in melody_starts):
                            continue
                    filtered_metas.append((mt, order_i, nm))
                elif src_t >= trim_t and (cut_end_t is None or src_t <= cut_end_t):
                    filtered_metas.append((_map_tick(src_t), order_i, nm))
            other_metas = filtered_metas
        else:
            other_metas = [
                (_map_tick(src_t), order_i, nm)
                for src_t, order_i, nm in other_metas
                if src_t >= trim_t and (cut_end_t is None or src_t <= cut_end_t)
            ]

        # Enforce zero same-pitch overlaps after clipping
        by_pitch: Dict[Tuple[int, int], List[Tuple[int, int, int, int, int]]] = {}
        for item in kept_notes:
            by_pitch.setdefault((item[4], item[2]), []).append(item)
        dedup_notes: List[Tuple[int, int, int, int, int]] = []
        for grp in by_pitch.values():
            grp.sort(key=lambda x: (x[0], x[1]))
            for item in grp:
                if dedup_notes and dedup_notes[-1][2] == item[2] and dedup_notes[-1][4] == item[4]:
                    prev = dedup_notes[-1]
                    if item[0] < prev[1]:
                        if item[0] <= prev[0] + 15:
                            continue
                        dedup_notes[-1] = (prev[0], max(prev[0] + 15, item[0] - 5), prev[2], prev[3], prev[4])
                dedup_notes.append(item)

        tr_evs: List[Tuple[int, int, mido.Message]] = []
        for ev_t, order_i, nm in other_metas:
            prio = 1 if (nm.is_meta and nm.type == "lyrics") else 2
            tr_evs.append((ev_t, prio, nm))
        for st_n, et_n, pitch, vel, ch in dedup_notes:
            tr_evs.append((st_n, 3, mido.Message("note_on", note=pitch, velocity=vel, channel=ch, time=0)))
            tr_evs.append((et_n, 0, mido.Message("note_off", note=pitch, velocity=0, channel=ch, time=0)))

        tr_evs.sort(key=lambda x: (x[0], x[1]))
        new_tr = mido.MidiTrack()
        if track_name_msg is not None:
            new_tr.append(track_name_msg.copy(time=0))
        last_t = 0
        for ev_t, _, ev_msg in tr_evs:
            new_tr.append(ev_msg.copy(time=max(0, ev_t - last_t)))
            last_t = ev_t
        new_tr.append(mido.MetaMessage("end_of_track", time=0))
        if tname == "PART VOCALS":
            new_tr = repair_ghwt_vocals_track(
                new_tr,
                tpb=tpb,
                strip_accents=strip_accents,
                accent_mode=accent_mode,
            )
        out.tracks.append(new_tr)

    out.save(str(dst_mid_path))


def _shape_audio_array(
    data: np.ndarray,
    sr: int,
    *,
    pad_sec: float = 0.0,
    trim_start_sec: float = 0.0,
    target_end_sec: Optional[float] = None,
    fade_out_sec: float = 0.35,
) -> np.ndarray:
    """Apply optional start trim, end trim (with smooth cosine fade-out) or end silence pad, and lead-in silence."""
    n_frames = int(data.shape[0])
    n_ch = int(data.shape[1]) if data.ndim == 2 else 1
    s0 = min(n_frames, max(0, int(round(max(0.0, float(trim_start_sec)) * float(sr)))))

    trimmed_end = False
    if target_end_sec is not None:
        e_target = max(s0 + max(1, sr // 10), int(round(max(0.0, float(target_end_sec)) * float(sr))))
        if e_target < n_frames:
            seg = data[s0:e_target].copy()
            trimmed_end = True
        else:
            seg = data[s0:n_frames].copy()
            tail_pad = e_target - n_frames
            if tail_pad > 0:
                seg = np.vstack([seg, np.zeros((tail_pad, n_ch), dtype=np.float32)])
    else:
        seg = data[s0:].copy()

    # Tiny 15ms fade-in when cutting inside audio so there is never an abrupt click
    if s0 > 0 and len(seg) > 16:
        fi_n = min(int(round(0.015 * float(sr))), len(seg) // 4)
        if fi_n > 1:
            ramp = np.linspace(0.0, 1.0, fi_n, dtype=np.float32)[:, None]
            seg[:fi_n] *= ramp

    # Smooth raised-cosine fade-out when trimming trailing audio
    if trimmed_end and len(seg) > 32 and fade_out_sec > 0.0:
        fo_n = min(int(round(float(fade_out_sec) * float(sr))), len(seg) // 4)
        if fo_n > 1:
            t_fade = np.linspace(0.0, np.pi, fo_n, dtype=np.float32)
            ramp = (0.5 * (1.0 + np.cos(t_fade)))[:, None]
            seg[-fo_n:] *= ramp

    pad_frames = max(0, int(round(max(0.0, float(pad_sec)) * float(sr))))
    if pad_frames > 0:
        silence = np.zeros((pad_frames, n_ch), dtype=np.float32)
        seg = np.vstack([silence, seg])
    return seg


def shape_wav_for_export(
    src_wav: Path,
    dst_wav: Path,
    *,
    pad_sec: float = 0.0,
    trim_start_sec: float = 0.0,
    target_end_sec: Optional[float] = None,
    fade_out_sec: float = 0.35,
) -> None:
    """Write `dst_wav` shaped with optional start trim, end trim/pad, and lead-in silence."""
    if pad_sec <= 1e-4 and trim_start_sec <= 1e-4 and target_end_sec is None:
        _link_or_copy(src_wav, dst_wav)
        return
    data, sr = sf.read(str(src_wav), dtype="float32", always_2d=True)
    shaped = _shape_audio_array(
        data,
        sr,
        pad_sec=pad_sec,
        trim_start_sec=trim_start_sec,
        target_end_sec=target_end_sec,
        fade_out_sec=fade_out_sec,
    )
    sf.write(str(dst_wav), shaped, sr, subtype="PCM_16")


def prepend_silence_to_wav(src_wav: Path, dst_wav: Path, pad_sec: float) -> None:
    """Write `dst_wav` with `pad_sec` seconds of digital silence prepended to `src_wav`."""
    shape_wav_for_export(src_wav, dst_wav, pad_sec=pad_sec)


def write_mixed_wav_with_lead_in(
    src_wavs: List[Tuple[Path, float]],
    dst_wav: Path,
    pad_sec: float,
    target_sr: int = 44100,
    trim_start_sec: float = 0.0,
    target_end_sec: Optional[float] = None,
    fade_out_sec: float = 0.35,
) -> bool:
    """Mix weighted stereo WAV stems cleanly with optional start/end trim and `pad_sec` lead-in silence (zero clipping)."""
    tracks: List[Tuple[np.ndarray, float]] = []
    sr = target_sr
    for path, weight in src_wavs:
        if not path.is_file() or weight <= 0.0:
            continue
        data, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
        if data.shape[1] == 1:
            data = np.repeat(data, 2, axis=1)
        elif data.shape[1] > 2:
            data = data[:, :2]
        sr = file_sr
        tracks.append((data, float(weight)))
    if not tracks:
        return False
    max_len = max(arr.shape[0] for arr, _ in tracks)
    mixed = np.zeros((max_len, 2), dtype=np.float32)
    for arr, w in tracks:
        mixed[: arr.shape[0]] += arr * w
    peak = float(np.max(np.abs(mixed))) if mixed.size else 0.0
    if peak > 0.98:
        mixed *= 0.98 / peak
    shaped = _shape_audio_array(
        mixed,
        sr,
        pad_sec=pad_sec,
        trim_start_sec=trim_start_sec,
        target_end_sec=target_end_sec,
        fade_out_sec=fade_out_sec,
    )
    sf.write(str(dst_wav), shaped, sr, subtype="PCM_16")
    return True


def write_silent_wav(dst_wav: Path, duration_sec: float, sr: int = 44100) -> None:
    """Write a short/matching stereo digital-silence WAV (prevents stem doubling on `mix` mode)."""
    frames = max(sr // 10, int(round(max(0.1, duration_sec) * float(sr))))
    sf.write(str(dst_wav), np.zeros((frames, 2), dtype=np.float32), sr, subtype="PCM_16")


def build_wtde_mod_song_ini(
    blueprint: SongBlueprint,
    checksum: str,
    sanitize_fonts: bool = True,
    singer: str = "Male",
    drum_kit: str = "classicrock",
    accent_mode: str = "creative",
) -> str:
    """Build the exact GHWT:DE `song.ini` (`[ModInfo]` + `[SongInfo]`) in 100% pure ASCII."""
    clean_artist = strip_download_junk(blueprint.meta.artist or "Unknown Artist")
    clean_title = strip_download_junk(blueprint.meta.title or blueprint.meta.slug)
    # GHWT:DE truncates song.ini strings at non-ASCII bytes (e.g. "Pál" -> "P"), so always ASCII-clean!
    in_game_artist = format_ghwt_ascii(clean_artist, mode=accent_mode) or "Unknown Artist"
    in_game_title = format_ghwt_ascii(clean_title, mode=accent_mode) or checksum
    year_val = int(blueprint.meta.year or 2026)
    genre_val = format_ghwt_ascii(blueprint.meta.genre or "Alternative Rock", mode=accent_mode) or "Alternative Rock"

    lines = [
        "[ModInfo]",
        f"Name={checksum}",
        "Description=Generated with GHWT_Factory",
        "Author=GHWT_Factory",
        "Version=1",
        "",
        "[SongInfo]",
        f"Checksum={checksum}",
        f"Title={in_game_title}",
        f"Artist={in_game_artist}",
        f"Year={year_val}",
        "ArtistText=artist_text_by",
        "OriginalArtist=1",
        "Leaderboard=1",
        f"Singer={singer}",
        f"Genre={genre_val}",
        "Countoff=HiHat01",
        "Volume=0",
        "UseNewClips=1",
        "MicForBassist=1",
        "MicForGuitarist=1",
        f"DrumKit={drum_kit}",
        "Low8Bars=1",
        "High8Bars=180",
        "Low16Bars=1",
        "High16Bars=120",
        "Cents=0",
        "WhammyCutoff=0",
        "VocalsScrollSpeed=1",
        "ModernStrobes=1",
        "",
    ]
    return "\r\n".join(lines)


def build_honeycomb_input_ini(
    blueprint: SongBlueprint,
    checksum: str,
    preview_start_ms: int,
    sanitize_fonts: bool = True,
    accent_mode: str = "creative",
) -> str:
    """Build the Clone Hero-style `[song]` INI consumed by `Honeycomb.exe makesong` (pure ASCII)."""
    clean_artist = strip_download_junk(blueprint.meta.artist or "Unknown Artist")
    clean_title = strip_download_junk(blueprint.meta.title or blueprint.meta.slug)
    in_game_artist = format_ghwt_ascii(clean_artist, mode=accent_mode) or "Unknown Artist"
    in_game_title = format_ghwt_ascii(clean_title, mode=accent_mode) or checksum
    year_val = int(blueprint.meta.year or 2026)
    genre_val = format_ghwt_ascii(blueprint.meta.genre or "Alternative Rock", mode=accent_mode) or "Alternative Rock"

    lines = [
        "[song]",
        f"name = {in_game_title}",
        f"artist = {in_game_artist}",
        f"year = {year_val}",
        f"genre = {genre_val}",
        "charter = GHWT_Factory",
        f"checksum = {checksum}",
        f"preview_start_time = {max(0, int(preview_start_ms))}",
        "",
    ]
    return "\n".join(lines)


def find_or_install_honeycomb_cli(cache_dir: Path, allow_download: bool = True) -> Path:
    """Locate `Honeycomb.exe` under `<cache_dir>/tools/honeycomb-cli/`, downloading once if needed."""
    tools_dir = cache_dir / "tools" / "honeycomb-cli"
    for cand in (
        tools_dir / "Honeycomb-CLI" / "Honeycomb.exe",
        tools_dir / "Honeycomb.exe",
    ):
        if cand.is_file():
            return cand

    if not allow_download:
        raise FileNotFoundError(
            f"Honeycomb-CLI not found under {tools_dir}. Re-run with allow_download=True or extract Honeycomb-CLI there."
        )

    seven_z = shutil.which("7z") or shutil.which("7za")
    if not seven_z:
        raise RuntimeError(
            "7z is required to extract Honeycomb-CLI automatically. Install 7-Zip or extract "
            f"Honeycomb-CLI-Windows into {tools_dir}."
        )

    tools_dir.mkdir(parents=True, exist_ok=True)
    archive_path = tools_dir / "Honeycomb-CLI.7z"
    req = urllib.request.Request(HONEYCOMB_CLI_URL, headers={"User-Agent": "GHWT-Factory"})
    with urllib.request.urlopen(req, timeout=60) as resp, archive_path.open("wb") as out_f:
        shutil.copyfileobj(resp, out_f)

    try:
        proc = subprocess.run(
            [seven_z, "x", str(archive_path), f"-o{tools_dir}", "-y"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"7z extraction failed: {proc.stderr or proc.stdout}")
    finally:
        archive_path.unlink(missing_ok=True)

    for cand in (
        tools_dir / "Honeycomb-CLI" / "Honeycomb.exe",
        tools_dir / "Honeycomb.exe",
    ):
        if cand.is_file():
            return cand

    raise FileNotFoundError(f"Honeycomb.exe was not found after extracting into {tools_dir}")


def validate_ghwt_mod_dir(mod_dir: Path, expected_checksum: Optional[str] = None) -> Dict[str, object]:
    """Verify a compiled GHWT:DE mod directory has pure-ASCII `song.ini`, `a*_song.pak.xen`, and `FSB4` audio."""
    ini_path = mod_dir / "song.ini"
    if not ini_path.is_file():
        raise ValueError(f"Missing song.ini in {mod_dir}")
    ini_text = ini_path.read_text(encoding="utf-8-sig")
    if "[ModInfo]" not in ini_text or "[SongInfo]" not in ini_text:
        raise ValueError("song.ini must contain both [ModInfo] and [SongInfo] sections for GHWT:DE")
    if any(ord(ch) > 127 for ch in ini_text):
        raise ValueError("song.ini contains non-ASCII characters that can truncate text in GHWT:DE")

    m_chk = re.search(r"(?m)^Checksum=(.+)$", ini_text)
    if not m_chk:
        raise ValueError("song.ini missing Checksum= under [SongInfo]")
    checksum = m_chk.group(1).strip()
    if expected_checksum and checksum != expected_checksum:
        raise ValueError(f"Checksum mismatch: expected {expected_checksum}, got {checksum}")

    pak_path = mod_dir / "Content" / f"a{checksum}_song.pak.xen"
    if not pak_path.is_file() or pak_path.stat().st_size < 1024:
        raise ValueError(f"Missing or empty compiled song PAK: {pak_path}")

    music_dir = mod_dir / "Content" / "Music"
    fsb_files: List[str] = []
    for suffix in ("_1.fsb.xen", "_2.fsb.xen", "_3.fsb.xen", "_preview.fsb.xen"):
        fp = music_dir / f"{checksum}{suffix}"
        if not fp.is_file() or fp.stat().st_size < 128:
            raise ValueError(f"Missing or empty FSB audio bank: {fp}")
        hdr = fp.read_bytes()[:4]
        if hdr != b"FSB4":
            raise ValueError(f"Invalid FSB4 header in {fp.name}: {hdr!r}")
        fsb_files.append(str(fp))

    return {
        "valid": True,
        "checksum": checksum,
        "mod_dir": str(mod_dir.resolve()),
        "song_ini": str(ini_path.resolve()),
        "pak_file": str(pak_path.resolve()),
        "fsb_files": fsb_files,
    }


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def compile_ghwt_mod(
    slug: str,
    config_path: Optional[Path] = None,
    out_root: Optional[Path] = None,
    allow_download: bool = True,
    min_lead_in_sec: Optional[float] = None,
) -> Dict[str, object]:
    """Compile `ready_to_edit/<slug>/` into a playable GHWT:DE `DATA\\MODS\\<checksum>\\` folder."""
    bootstrap_env()
    cfg = load_config(config_path)
    cfg_root = config_path.resolve().parent if config_path is not None else PROJECT_ROOT
    paths = resolve_paths(cfg, root=cfg_root)
    work_dir = paths["work"] / slug
    ready_dir = paths["ready_to_edit"] / slug
    stems_dir = ready_dir / "stems"
    notes_mid = ready_dir / "notes.mid"
    bp_path = work_dir / "blueprint.json"

    if not notes_mid.is_file():
        raise FileNotFoundError(f"Missing notes.mid for '{slug}': {notes_mid}")
    if not bp_path.is_file():
        raise FileNotFoundError(f"Missing blueprint.json for '{slug}': {bp_path}")
    if not shutil.which("ffmpeg"):
        raise RuntimeError("FFmpeg is required in PATH to compile GHWT:DE FSB4 audio banks.")

    blueprint = SongBlueprint.model_validate_json(bp_path.read_text(encoding="utf-8"))
    vocals_cfg = cfg.get("vocals", {}) or {}
    sanitize_fonts = bool(vocals_cfg.get("sanitize_hungarian_fonts", True))
    accent_mode = str(vocals_cfg.get("ghwt_accent_mode", "creative") or "creative")
    checksum = make_ghwt_checksum(blueprint.meta.artist, blueprint.meta.title, fallback=slug)

    song_wav = stems_dir / "song.wav"
    duration_sec = 0.0
    if song_wav.is_file():
        info = sf.info(str(song_wav))
        duration_sec = float(info.frames) / float(info.samplerate) if info.samplerate else 0.0

    # Compute unified start/end timing plan (respects per-song Note Editor bounds + >= 2.5s default lead-in rule)
    timing = compute_song_timing_plan(
        notes_mid,
        blueprint=blueprint,
        audio_duration_sec=duration_sec if duration_sec > 0.0 else None,
        song_work=work_dir,
        default_min_lead_in_sec=MIN_LEAD_IN_SECONDS,
        lead_in_override_sec=min_lead_in_sec,
    )
    pad_ticks = int(timing["pad_ticks"])
    pad_sec = float(timing["pad_sec"])
    trim_start_tick = int(timing["start_trim_tick"])
    trim_start_sec = float(timing["start_trim_sec"])
    target_audio_end_sec = timing["target_audio_end_sec"]
    midi_cut_end_tick = int(timing["effective_end_tick"]) if timing["end_mode"] != "auto" else None
    exported_dur_sec = float(timing["exported_duration_sec"])

    raw_preview_ms = detect_preview_start_ms(notes_mid, float(timing["effective_end_sec"]))
    preview_start_ms = max(0, int(round(raw_preview_ms - trim_start_sec * 1000.0 + pad_sec * 1000.0)))
    max_prev_ms = max(0, int(round((exported_dur_sec - 30.0) * 1000.0)))
    preview_start_ms = min(preview_start_ms, max_prev_ms)

    cache_root = paths.get("cache_dir") or (Path(__file__).resolve().parent.parent / ".cache")
    honeycomb_exe = find_or_install_honeycomb_cli(cache_root, allow_download=allow_download)

    stage_dir = work_dir / "ghwt_stage"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Prepare pure-ASCII, timing-shaped MIDI for Honeycomb-CLI
        prepare_ghwt_midi(
            notes_mid,
            stage_dir / "notes.mid",
            pad_ticks=pad_ticks,
            strip_accents=True,
            accent_mode=accent_mode,
            trim_start_ticks=trim_start_tick,
            end_tick=midi_cut_end_tick,
        )

        # Stage separated stems into Honeycomb-CLI's exact slot names (with matching start/end timing).
        # Respect resolved `guitar_source` (`guitar` | `synth_keys` | `mix`) so when PART GUITAR is
        # charted to synth/piano (`other.wav`) or a guitar+synth mix, GHWT:DE's playable Guitar bus
        # actually carries that instrument (muting/unmuting authentically on misses, like Bohemian Rhapsody!)
        # without ever doubling audio in `song.wav`!
        inst_mod = importlib.import_module("scripts.02_chart_instruments")
        resolved_gtr_src, _, _ = inst_mod.resolve_guitar_source(
            blueprint, stems_dir, cfg.get("instruments", {})
        )

        gtr_p = stems_dir / "guitar.wav"
        oth_p = stems_dir / "other.wav"
        stage_jobs: List[Callable[[], None]] = []

        def _stage_stem(src_p: Path, dst_p: Path) -> None:
            shape_wav_for_export(
                src_p,
                dst_p,
                pad_sec=pad_sec,
                trim_start_sec=trim_start_sec,
                target_end_sec=target_audio_end_sec,
            )

        # Always stage Bass, Vocals, and Drums cleanly
        for src_name, dst_name in (
            ("bass.wav", "bass.wav"),
            ("vocals.wav", "vocals.wav"),
            ("drums.wav", "drums_4.wav"),
        ):
            sp = stems_dir / src_name
            if sp.is_file():
                stage_jobs.append(lambda s=sp, d=stage_dir / dst_name: _stage_stem(s, d))

        if resolved_gtr_src == "synth_keys" and oth_p.is_file():
            # Playable Guitar bus = synth/piano (`other.wav`), Backing bus = `guitar.wav` (or silence)
            stage_jobs.append(lambda s=oth_p, d=stage_dir / "guitar.wav": _stage_stem(s, d))
            if gtr_p.is_file():
                stage_jobs.append(lambda s=gtr_p, d=stage_dir / "song.wav": _stage_stem(s, d))
            else:
                stage_jobs.append(
                    lambda d=stage_dir / "song.wav": write_silent_wav(d, exported_dur_sec)
                )
        elif resolved_gtr_src == "mix" and gtr_p.is_file() and oth_p.is_file():
            # Playable Guitar bus = balanced guitar + synth/piano sum; Backing = silence (zero audio doubling!)
            stage_jobs.append(
                lambda d=stage_dir / "guitar.wav": write_mixed_wav_with_lead_in(
                    [(gtr_p, 1.0), (oth_p, 1.0)],
                    d,
                    pad_sec=pad_sec,
                    trim_start_sec=trim_start_sec,
                    target_end_sec=target_audio_end_sec,
                )
            )
            stage_jobs.append(
                lambda d=stage_dir / "song.wav": write_silent_wav(d, exported_dur_sec)
            )
        else:
            # Classic guitar-led routing: Guitar = `guitar.wav`, Backing = `other.wav`
            if gtr_p.is_file():
                stage_jobs.append(lambda s=gtr_p, d=stage_dir / "guitar.wav": _stage_stem(s, d))
            if oth_p.is_file():
                stage_jobs.append(lambda s=oth_p, d=stage_dir / "song.wav": _stage_stem(s, d))

        if not stage_jobs and song_wav.is_file():
            stage_jobs.append(lambda s=song_wav, d=stage_dir / "song.wav": _stage_stem(s, d))

        if stage_jobs:
            with ThreadPoolExecutor(max_workers=5) as pool:
                for fut in [pool.submit(job) for job in stage_jobs]:
                    fut.result()

        (stage_dir / "song.ini").write_text(
            build_honeycomb_input_ini(
                blueprint=blueprint,
                checksum=checksum,
                preview_start_ms=preview_start_ms,
                sanitize_fonts=sanitize_fonts,
                accent_mode=accent_mode,
            ),
            encoding="ascii",
        )

        proc = subprocess.run(
            [str(honeycomb_exe), "makesong", str(stage_dir), "-g", "GHWT", "-c", "PC"],
            cwd=str(honeycomb_exe.parent),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Honeycomb-CLI compilation failed (exit {proc.returncode}):\n"
                f"{proc.stdout}\n{proc.stderr}"
            )

        compiled_pak = stage_dir / f"{checksum}_song.pak.xen"
        if not compiled_pak.is_file():
            raise RuntimeError(
                f"Honeycomb-CLI did not produce expected {compiled_pak.name}.\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )

        mod_base = out_root if out_root is not None else (paths["exports"] / "GHWT_DE")
        mod_dir = mod_base / checksum
        content_dir = mod_dir / "Content"
        music_dir = content_dir / "Music"
        if mod_dir.exists():
            shutil.rmtree(mod_dir)
        music_dir.mkdir(parents=True, exist_ok=True)

        # Assemble exact GHWT:DE DATA\MODS\<checksum>\ layout:
        #   Content\a<checksum>_song.pak.xen
        #   Content\Music\<checksum>_{1,2,3,preview}.fsb.xen
        shutil.move(str(compiled_pak), str(content_dir / f"a{checksum}_song.pak.xen"))
        for suffix in ("_1.fsb", "_2.fsb", "_3.fsb", "_preview.fsb"):
            src_fsb = stage_dir / f"{checksum}{suffix}"
            if not src_fsb.is_file():
                raise RuntimeError(f"Honeycomb-CLI did not produce expected {src_fsb.name}")
            shutil.move(str(src_fsb), str(music_dir / f"{checksum}{suffix}.xen"))

        # Write pure-ASCII GHWT:DE song.ini (no non-ASCII bytes that truncate strings in GHWT:DE!)
        (mod_dir / "song.ini").write_bytes(
            build_wtde_mod_song_ini(
                blueprint=blueprint,
                checksum=checksum,
                sanitize_fonts=sanitize_fonts,
                accent_mode=accent_mode,
            ).encode("ascii")
        )

        validation = validate_ghwt_mod_dir(mod_dir, expected_checksum=checksum)
        validation["guitar_source"] = resolved_gtr_src
        validation["accent_mode"] = accent_mode
        validation["preview_start_ms"] = preview_start_ms
        validation["lead_in_added_sec"] = round(pad_sec, 3)
        validation["first_note_sec"] = float(timing["exported_first_note_sec"])
        validation["exported_duration_sec"] = round(exported_dur_sec, 3)
        validation["timing"] = timing
        validation["honeycomb_log"] = (proc.stdout or "").strip()
        return validation
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 06: Compile GHWT:DE playable mod folder")
    parser.add_argument("--song", default=None, help="Song slug to compile (from ready_to_edit/<slug>/)")
    parser.add_argument("--all", action="store_true", help="Compile all ready songs in ready_to_edit/")
    parser.add_argument("--config", type=Path, default=None, help="Optional config.yaml path")
    parser.add_argument("--out-dir", type=Path, default=None, help="Optional custom parent output folder (e.g. GHWT DATA\\MODS)")
    args = parser.parse_args()

    if not args.song and not args.all:
        parser.error("Provide --song <slug> or --all")

    bootstrap_env()
    cfg = load_config(args.config)
    paths = resolve_paths(cfg)

    slugs: List[str] = []
    if args.all:
        if paths["ready_to_edit"].exists():
            for d in sorted(paths["ready_to_edit"].iterdir()):
                if d.is_dir() and (d / "notes.mid").is_file():
                    slugs.append(d.name)
    else:
        slugs = [args.song]

    for sl in slugs:
        res = compile_ghwt_mod(sl, config_path=args.config, out_root=args.out_dir)
        print(
            f"[06_compile_ghwt] PASS | checksum={res['checksum']} | lead_in=+{res['lead_in_added_sec']:.2f}s "
            f"(first_note={res['first_note_sec']:.2f}s) | mod={res['mod_dir']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
