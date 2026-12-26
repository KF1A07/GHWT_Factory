"""Stage 07: Export a drop-in playable Clone Hero / YARG song folder.

Converts a finished `ready_to_edit/<slug>/` project (`notes.mid` + `stems/*.wav`)
into a ready-to-play Clone Hero song folder (copy straight into Clone Hero's `Songs/` folder):

    exports/Clone_Hero/<Artist - Title>/
      song.ini        (Standard Clone Hero `[song]` metadata + difficulty tiers + preview_start_time)
      notes.mid       (480 TPB MIDI with >= 2.5s bar-aligned lead-in & full UTF-8 lyrics)
      guitar.ogg      (Playable Guitar audio — respects `guitar_source`: guitar | synth_keys | mix!)
      bass.ogg        (Playable Bass stem)
      drums.ogg       (Playable Drums stem)
      vocals.ogg      (Vocals stem)
      song.ogg        (Backing audio — never doubles Guitar/Synth/Mix!)

Audio encoding uses FFmpeg OGG Vorbis (`libvorbis -q:a 6`, compact & native in Clone Hero/YARG),
automatically falling back to 16-bit WAV if FFmpeg/libvorbis is unavailable.

Usage:
    python scripts/07_export_clone_hero.py --song <slug>
    python scripts/07_export_clone_hero.py --all
    python scripts/07_export_clone_hero.py --song <slug> --out-dir "D:\\Clone Hero\\Songs"
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import mido
import numpy as np
import soundfile as sf

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.chord_analyzer import strip_download_junk
from scripts.common import PROJECT_ROOT, SongBlueprint, bootstrap_env, load_config, resolve_paths
from scripts.midi_editor import compute_song_timing_plan

_ghwt_mod = importlib.import_module("scripts.06_compile_ghwt")
_inst_mod = importlib.import_module("scripts.02_chart_instruments")

MIN_LEAD_IN_SECONDS = 2.5


def make_clone_hero_folder_name(artist: str, title: str, fallback: str = "GHWT_Song") -> str:
    """Create a clean Windows-safe Clone Hero folder name: `Artist - Title`."""
    clean_artist = strip_download_junk(artist or "").strip()
    clean_title = strip_download_junk(title or "").strip()
    raw = f"{clean_artist} - {clean_title}" if (clean_artist and clean_artist.lower() != "unknown artist") else (clean_title or fallback)
    # Strip Windows-forbidden filename characters
    safe = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "", raw).strip(" .")
    return safe[:96] or fallback


def estimate_track_difficulties(notes_mid_path: Path, duration_sec: float) -> Dict[str, int]:
    """Estimate 0..6 Clone Hero difficulty tiers from Expert notes-per-second per instrument."""
    tiers = {"diff_guitar": -1, "diff_bass": -1, "diff_drums": -1, "diff_vocals": -1}
    dur = max(10.0, float(duration_sec))
    try:
        try:
            mid = mido.MidiFile(str(notes_mid_path), charset="utf-8")
        except UnicodeDecodeError:
            mid = mido.MidiFile(str(notes_mid_path), charset="latin-1")
    except Exception:
        return {"diff_guitar": 3, "diff_bass": 2, "diff_drums": 3, "diff_vocals": 2}

    track_map = {
        "PART GUITAR": ("diff_guitar", 96, 100),
        "PART BASS": ("diff_bass", 96, 100),
        "PART DRUMS": ("diff_drums", 96, 100),
        "PART VOCALS": ("diff_vocals", 36, 84),
    }

    for tr in mid.tracks:
        tname = ""
        for msg in tr:
            if msg.type == "track_name":
                tname = msg.name.strip().upper()
                break
        if tname not in track_map:
            continue
        key, lo, hi = track_map[tname]
        # Count distinct hit ticks on Expert (or melody notes on vocals)
        abs_t = 0
        hit_ticks = set()
        for msg in tr:
            abs_t += msg.time
            if msg.type == "note_on" and msg.velocity > 0 and lo <= msg.note <= hi:
                hit_ticks.add(abs_t)
        if not hit_ticks:
            tiers[key] = -1
            continue
        nps = len(hit_ticks) / dur
        if key == "diff_vocals":
            tier = min(6, max(1, int(round(nps * 1.4))))
        elif key == "diff_drums":
            tier = min(6, max(1, int(round(nps * 0.65))))
        else:
            tier = min(6, max(0, int(round((nps - 0.6) * 1.1))))
        tiers[key] = tier
    return tiers


def build_clone_hero_song_ini(
    blueprint: SongBlueprint,
    *,
    song_length_ms: int,
    preview_start_ms: int,
    difficulties: Dict[str, int],
    guitar_source: str = "guitar",
) -> str:
    """Build standard Clone Hero / YARG `[song]` `song.ini` with full UTF-8 support."""
    artist = strip_download_junk(blueprint.meta.artist or "Unknown Artist") or "Unknown Artist"
    title = strip_download_junk(blueprint.meta.title or blueprint.meta.slug) or blueprint.meta.slug
    year = int(blueprint.meta.year or 2026)
    genre = (blueprint.meta.genre or "Alternative Rock").strip()
    source_note = {
        "synth_keys": "Lead Synth / Piano charted on Guitar (GHWT_Factory)",
        "mix": "Guitar + Synth/Keys hybrid charted on Guitar (GHWT_Factory)",
    }.get(guitar_source, "Charted locally with GHWT_Factory")

    lines = [
        "[song]",
        f"name = {title}",
        f"artist = {artist}",
        "album = Single",
        f"genre = {genre}",
        f"year = {year}",
        "charter = GHWT_Factory",
        f"song_length = {max(1000, int(song_length_ms))}",
        f"preview_start_time = {max(0, int(preview_start_ms))}",
        f"diff_guitar = {difficulties.get('diff_guitar', 3)}",
        f"diff_bass = {difficulties.get('diff_bass', 2)}",
        f"diff_drums = {difficulties.get('diff_drums', 3)}",
        f"diff_vocals = {difficulties.get('diff_vocals', 2)}",
        "diff_keys = -1",
        "diff_guitarghl = -1",
        "diff_bassghl = -1",
        "pro_drums = False",
        "five_lane_drums = True",
        "modchart = False",
        f"loading_phrase = {source_note}",
        "",
    ]
    return "\n".join(lines)


def _encode_wav_to_ogg_or_copy(src_wav: Path, dst_stem_no_ext: Path, audio_format: str = "ogg") -> Path:
    """Encode a staged WAV to OGG Vorbis via FFmpeg (falls back to WAV if requested or FFmpeg unavailable)."""
    ffmpeg = shutil.which("ffmpeg")
    if audio_format == "ogg" and ffmpeg:
        dst_ogg = dst_stem_no_ext.with_suffix(".ogg")
        proc = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(src_wav),
                "-c:a",
                "libvorbis",
                "-q:a",
                "6",
                str(dst_ogg),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and dst_ogg.is_file() and dst_ogg.stat().st_size > 128:
            return dst_ogg

    dst_wav = dst_stem_no_ext.with_suffix(".wav")
    shutil.copy2(src_wav, dst_wav)
    return dst_wav


def validate_clone_hero_dir(export_dir: Path) -> Dict[str, object]:
    """Verify a Clone Hero song folder has `[song]` `song.ini`, valid `notes.mid`, and audio stems."""
    ini_path = export_dir / "song.ini"
    mid_path = export_dir / "notes.mid"
    if not ini_path.is_file():
        raise ValueError(f"Missing song.ini in {export_dir}")
    ini_txt = ini_path.read_text(encoding="utf-8")
    if "[song]" not in ini_txt or "name =" not in ini_txt or "artist =" not in ini_txt:
        raise ValueError("Clone Hero song.ini missing [song], name, or artist fields.")
    if not mid_path.is_file():
        raise ValueError(f"Missing notes.mid in {export_dir}")
    try:
        mid = mido.MidiFile(str(mid_path), charset="utf-8")
    except UnicodeDecodeError:
        mid = mido.MidiFile(str(mid_path), charset="latin-1")
    if mid.ticks_per_beat != 480:
        raise ValueError(f"Clone Hero notes.mid expected 480 TPB, got {mid.ticks_per_beat}")
    if not any(m.type == "note_on" and m.velocity > 0 for tr in mid.tracks for m in tr):
        raise ValueError(f"notes.mid contains no notes in {export_dir}")

    audio_files = sorted(
        str(p) for p in export_dir.iterdir()
        if p.is_file() and p.suffix.lower() in (".ogg", ".opus", ".wav", ".mp3")
    )
    if not audio_files:
        raise ValueError(f"No audio stems found in {export_dir}")

    return {
        "valid": True,
        "export_dir": str(export_dir.resolve()),
        "folder_name": export_dir.name,
        "song_ini": str(ini_path.resolve()),
        "notes_mid": str(mid_path.resolve()),
        "audio_files": audio_files,
    }


def export_clone_hero_song(
    slug: str,
    config_path: Optional[Path] = None,
    out_root: Optional[Path] = None,
    audio_format: str = "ogg",
    min_lead_in_sec: Optional[float] = None,
) -> Dict[str, object]:
    """Export `ready_to_edit/<slug>/` into a drop-in Clone Hero / YARG song folder."""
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

    blueprint = SongBlueprint.model_validate_json(bp_path.read_text(encoding="utf-8"))
    resolved_gtr_src, _, _ = _inst_mod.resolve_guitar_source(
        blueprint, stems_dir, cfg.get("instruments", {})
    )

    song_wav = stems_dir / "song.wav"
    duration_sec = 0.0
    if song_wav.is_file():
        info = sf.info(str(song_wav))
        duration_sec = float(info.frames) / float(info.samplerate) if info.samplerate else 0.0

    # Unified start/end timing plan (respects per-song Note Editor bounds + >= 2.5s default lead-in rule)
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
    total_dur_sec = float(timing["exported_duration_sec"])

    raw_preview_ms = _ghwt_mod.detect_preview_start_ms(notes_mid, float(timing["effective_end_sec"]))
    preview_start_ms = max(0, int(round(raw_preview_ms - trim_start_sec * 1000.0 + pad_sec * 1000.0)))
    max_prev_ms = max(0, int(round((total_dur_sec - 30.0) * 1000.0)))
    preview_start_ms = min(preview_start_ms, max_prev_ms)
    difficulties = estimate_track_difficulties(notes_mid, max(1.0, float(timing["effective_end_sec"]) - trim_start_sec))

    folder_name = make_clone_hero_folder_name(blueprint.meta.artist, blueprint.meta.title, fallback=slug)
    export_base = out_root if out_root is not None else (paths["exports"] / "Clone_Hero")
    export_dir = export_base / folder_name
    if export_dir.exists():
        shutil.rmtree(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)

    # Write timing-shaped MIDI (keeping full UTF-8 accents since Clone Hero renders Unicode cleanly!)
    _ghwt_mod.prepare_ghwt_midi(
        notes_mid,
        export_dir / "notes.mid",
        pad_ticks=pad_ticks,
        strip_accents=False,
        trim_start_ticks=trim_start_tick,
        end_tick=midi_cut_end_tick,
    )

    # Write Clone Hero song.ini
    (export_dir / "song.ini").write_text(
        build_clone_hero_song_ini(
            blueprint,
            song_length_ms=int(round(total_dur_sec * 1000.0)),
            preview_start_ms=preview_start_ms,
            difficulties=difficulties,
            guitar_source=resolved_gtr_src,
        ),
        encoding="utf-8",
    )

    # Stage shaped stems + encode OGG Vorbis in parallel across stems (respecting resolved `guitar_source`)
    with tempfile.TemporaryDirectory(prefix="ghwt_ch_") as tmp_s:
        tmp_dir = Path(tmp_s)
        gtr_p = stems_dir / "guitar.wav"
        oth_p = stems_dir / "other.wav"

        def _stage_single_and_encode(src_wav: Path, ch_name: str) -> Path:
            dst_w = tmp_dir / f"{ch_name}.wav"
            _ghwt_mod.shape_wav_for_export(
                src_wav,
                dst_w,
                pad_sec=pad_sec,
                trim_start_sec=trim_start_sec,
                target_end_sec=target_audio_end_sec,
            )
            return _encode_wav_to_ogg_or_copy(dst_w, export_dir / ch_name, audio_format=audio_format)

        def _stage_mix_and_encode(sources: List[Tuple[Path, float]], ch_name: str) -> Path:
            dst_w = tmp_dir / f"{ch_name}.wav"
            _ghwt_mod.write_mixed_wav_with_lead_in(
                sources,
                dst_w,
                pad_sec=pad_sec,
                trim_start_sec=trim_start_sec,
                target_end_sec=target_audio_end_sec,
            )
            return _encode_wav_to_ogg_or_copy(dst_w, export_dir / ch_name, audio_format=audio_format)

        stem_jobs: List[Callable[[], Path]] = []

        for src_name, ch_name in (("bass.wav", "bass"), ("vocals.wav", "vocals"), ("drums.wav", "drums")):
            sp = stems_dir / src_name
            if sp.is_file():
                stem_jobs.append(lambda s=sp, n=ch_name: _stage_single_and_encode(s, n))

        if resolved_gtr_src == "synth_keys" and oth_p.is_file():
            stem_jobs.append(lambda s=oth_p: _stage_single_and_encode(s, "guitar"))
            if gtr_p.is_file():
                stem_jobs.append(lambda s=gtr_p: _stage_single_and_encode(s, "song"))
        elif resolved_gtr_src == "mix" and gtr_p.is_file() and oth_p.is_file():
            stem_jobs.append(lambda: _stage_mix_and_encode([(gtr_p, 1.0), (oth_p, 1.0)], "guitar"))
        else:
            if gtr_p.is_file():
                stem_jobs.append(lambda s=gtr_p: _stage_single_and_encode(s, "guitar"))
            if oth_p.is_file():
                stem_jobs.append(lambda s=oth_p: _stage_single_and_encode(s, "song"))

        if not stem_jobs and song_wav.is_file():
            stem_jobs.append(lambda s=song_wav: _stage_single_and_encode(s, "song"))

        if stem_jobs:
            with ThreadPoolExecutor(max_workers=5) as pool:
                for fut in [pool.submit(job) for job in stem_jobs]:
                    fut.result()

    validation = validate_clone_hero_dir(export_dir)
    validation["guitar_source"] = resolved_gtr_src
    validation["preview_start_ms"] = preview_start_ms
    validation["lead_in_added_sec"] = round(pad_sec, 3)
    validation["first_note_sec"] = float(timing["exported_first_note_sec"])
    validation["exported_duration_sec"] = round(total_dur_sec, 3)
    validation["timing"] = timing
    validation["difficulties"] = difficulties
    return validation


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 07: Export playable Clone Hero / YARG song folder")
    parser.add_argument("--song", default=None, help="Song slug to export (from ready_to_edit/<slug>/)")
    parser.add_argument("--all", action="store_true", help="Export all ready songs in ready_to_edit/")
    parser.add_argument("--config", type=Path, default=None, help="Optional config.yaml path")
    parser.add_argument("--out-dir", type=Path, default=None, help="Optional custom output folder (e.g. Clone Hero Songs/)")
    parser.add_argument("--format", choices=("ogg", "wav"), default="ogg", help="Audio stem format (default: ogg)")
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
        res = export_clone_hero_song(
            sl,
            config_path=args.config,
            out_root=args.out_dir,
            audio_format=args.format,
        )
        print(
            f"[07_export_clone_hero] PASS | folder='{res['folder_name']}' | gtr_src={res['guitar_source']} | "
            f"stems={len(res['audio_files'])} | lead_in=+{res['lead_in_added_sec']:.2f}s | dir={res['export_dir']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
