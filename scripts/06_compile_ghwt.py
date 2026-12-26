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


def prepare_ghwt_midi(
    src_mid_path: Path,
    dst_mid_path: Path,
    pad_ticks: int = 0,
    strip_accents: bool = True,
    accent_mode: str = "creative",
) -> None:
    """Copy `notes.mid` to `dst_mid_path`, converting accents to pure ASCII (`accent_mode`) and shifting by `pad_ticks`."""
    try:
        src = mido.MidiFile(str(src_mid_path), charset="utf-8")
    except UnicodeDecodeError:
        src = mido.MidiFile(str(src_mid_path), charset="latin-1")

    out = mido.MidiFile(type=src.type, ticks_per_beat=src.ticks_per_beat, charset="utf-8")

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

            new_msg = msg.copy(time=0)
            if strip_accents and new_msg.is_meta:
                if new_msg.type in ("lyrics", "text"):
                    cleaned = format_ghwt_ascii(new_msg.text, mode=accent_mode)
                    new_msg = new_msg.copy(text=cleaned)
                elif new_msg.type == "track_name":
                    new_msg = new_msg.copy(name=format_ghwt_ascii(new_msg.name, mode="plain"))

            # Shift all playable/musical events forward by `pad_ticks`, while keeping Track 0's
            # initial tick-0 tempo/time-signature, track_name headers, and `[music_start]` anchored at 0.
            shifted_t = abs_t
            if pad_ticks > 0:
                keep_at_zero = (
                    (new_msg.is_meta and new_msg.type == "track_name")
                    or (tr_idx == 0 and abs_t == 0 and new_msg.is_meta and new_msg.type in ("set_tempo", "time_signature"))
                    or (tname == "EVENTS" and abs_t == 0 and new_msg.is_meta and new_msg.type == "text" and new_msg.text.strip().lower() == "[music_start]")
                )
                if not keep_at_zero:
                    shifted_t = abs_t + pad_ticks

            abs_events.append((shifted_t, order_i, new_msg))

        abs_events.sort(key=lambda x: (x[0], x[1]))
        new_tr = mido.MidiTrack()
        last_t = 0
        for ev_t, _, ev_msg in abs_events:
            new_tr.append(ev_msg.copy(time=max(0, ev_t - last_t)))
            last_t = ev_t
        new_tr.append(mido.MetaMessage("end_of_track", time=0))
        out.tracks.append(new_tr)

    out.save(str(dst_mid_path))


def prepend_silence_to_wav(src_wav: Path, dst_wav: Path, pad_sec: float) -> None:
    """Write `dst_wav` with `pad_sec` seconds of digital silence prepended to `src_wav`."""
    if pad_sec <= 1e-4:
        _link_or_copy(src_wav, dst_wav)
        return
    data, sr = sf.read(str(src_wav), dtype="float32", always_2d=True)
    pad_frames = max(0, int(round(pad_sec * float(sr))))
    if pad_frames <= 0:
        _link_or_copy(src_wav, dst_wav)
        return
    silence = np.zeros((pad_frames, data.shape[1]), dtype=np.float32)
    padded = np.vstack([silence, data])
    sf.write(str(dst_wav), padded, sr, subtype="PCM_16")


def write_mixed_wav_with_lead_in(
    src_wavs: List[Tuple[Path, float]],
    dst_wav: Path,
    pad_sec: float,
    target_sr: int = 44100,
) -> bool:
    """Mix weighted stereo WAV stems cleanly with `pad_sec` lead-in silence (zero clipping)."""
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
    pad_frames = max(0, int(round(max(0.0, pad_sec) * float(sr))))
    if pad_frames > 0:
        silence = np.zeros((pad_frames, 2), dtype=np.float32)
        mixed = np.vstack([silence, mixed])
    sf.write(str(dst_wav), mixed, sr, subtype="PCM_16")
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
    min_lead_in_sec: float = MIN_LEAD_IN_SECONDS,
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

    # Guarantee >= 2.5s bar-aligned lead-in runway before the first playable note!
    pad_ticks, pad_sec, orig_first_sec = compute_lead_in_padding(notes_mid, min_lead_in_sec=min_lead_in_sec)
    preview_start_ms = detect_preview_start_ms(notes_mid, duration_sec) + int(round(pad_sec * 1000.0))

    cache_root = paths.get("cache_dir") or (Path(__file__).resolve().parent.parent / ".cache")
    honeycomb_exe = find_or_install_honeycomb_cli(cache_root, allow_download=allow_download)

    stage_dir = work_dir / "ghwt_stage"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Prepare pure-ASCII, lead-in-shifted MIDI for Honeycomb-CLI
        prepare_ghwt_midi(
            notes_mid,
            stage_dir / "notes.mid",
            pad_ticks=pad_ticks,
            strip_accents=True,
            accent_mode=accent_mode,
        )

        # Stage separated stems into Honeycomb-CLI's exact slot names (with matching lead-in silence).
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

        # Always stage Bass, Vocals, and Drums cleanly
        for src_name, dst_name in (
            ("bass.wav", "bass.wav"),
            ("vocals.wav", "vocals.wav"),
            ("drums.wav", "drums_4.wav"),
        ):
            sp = stems_dir / src_name
            if sp.is_file():
                stage_jobs.append(
                    lambda s=sp, d=stage_dir / dst_name: prepend_silence_to_wav(s, d, pad_sec=pad_sec)
                )

        if resolved_gtr_src == "synth_keys" and oth_p.is_file():
            # Playable Guitar bus = synth/piano (`other.wav`), Backing bus = `guitar.wav` (or silence)
            stage_jobs.append(
                lambda s=oth_p, d=stage_dir / "guitar.wav": prepend_silence_to_wav(s, d, pad_sec=pad_sec)
            )
            if gtr_p.is_file():
                stage_jobs.append(
                    lambda s=gtr_p, d=stage_dir / "song.wav": prepend_silence_to_wav(s, d, pad_sec=pad_sec)
                )
            else:
                stage_jobs.append(
                    lambda d=stage_dir / "song.wav": write_silent_wav(d, duration_sec + pad_sec)
                )
        elif resolved_gtr_src == "mix" and gtr_p.is_file() and oth_p.is_file():
            # Playable Guitar bus = balanced guitar + synth/piano sum; Backing = silence (zero audio doubling!)
            stage_jobs.append(
                lambda d=stage_dir / "guitar.wav": write_mixed_wav_with_lead_in(
                    [(gtr_p, 1.0), (oth_p, 1.0)],
                    d,
                    pad_sec=pad_sec,
                )
            )
            stage_jobs.append(
                lambda d=stage_dir / "song.wav": write_silent_wav(d, duration_sec + pad_sec)
            )
        else:
            # Classic guitar-led routing: Guitar = `guitar.wav`, Backing = `other.wav`
            if gtr_p.is_file():
                stage_jobs.append(
                    lambda s=gtr_p, d=stage_dir / "guitar.wav": prepend_silence_to_wav(s, d, pad_sec=pad_sec)
                )
            if oth_p.is_file():
                stage_jobs.append(
                    lambda s=oth_p, d=stage_dir / "song.wav": prepend_silence_to_wav(s, d, pad_sec=pad_sec)
                )

        if not stage_jobs and song_wav.is_file():
            stage_jobs.append(
                lambda s=song_wav, d=stage_dir / "song.wav": prepend_silence_to_wav(s, d, pad_sec=pad_sec)
            )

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
        validation["first_note_sec"] = round(orig_first_sec + pad_sec, 3)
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
