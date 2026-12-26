"""Stage 05: Generate a valid plain-text REAPER (.rpp) project for GHWT:DE editing.

Creates `ready_to_edit/<slug>/<slug>.rpp` containing:
- Valid `<REAPER_PROJECT>` structure with 44.1 kHz project settings
- `<TEMPOENVEX>` tempo map extracted from `notes.mid`
- Project `MARKER` entries for every `[section ...]` in `EVENTS`
- Separate audio tracks referencing relative `stems/*.wav` files (`song.wav` muted as reference)
- Separate MIDI tracks (`EVENTS`, `PART GUITAR`, `PART BASS`, `PART DRUMS`, `PART VOCALS`)
  populated from `notes.mid`, plus a muted linked `notes.mid` reference track
- Self-validation via a strict recursive RPP syntax & asset-path verifier.
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mido
import soundfile as sf

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.chord_analyzer import make_clean_slug, strip_download_junk
from scripts.common import (
    SongBlueprint,
    bootstrap_env,
    load_config,
    load_manifest,
    mark_stage_done,
    mark_stage_failed,
    mark_stage_running,
    resolve_paths,
)
from scripts.hu_syllabify import format_ghwt_ascii, sanitize_ghwt_text
from scripts.validate_midi import _build_tick_to_sec_converter

# Track color palette (REAPER native 0x01BBGGRR format)
_TRACK_COLORS: Dict[str, int] = {
    "song": 0x01606060,
    "vocals": 0x01D09030,
    "guitar": 0x0130B050,
    "bass": 0x01C05030,
    "drums": 0x014060D0,
    "other": 0x01808080,
    "EVENTS": 0x01A0A0A0,
    "PART GUITAR": 0x0120C840,
    "PART BASS": 0x01D86020,
    "PART DRUMS": 0x013050E0,
    "PART VOCALS": 0x01E0A020,
    "NOTES_MID_REF": 0x01707070,
}


def _reaper_guid() -> str:
    return "{" + str(uuid.uuid4()).upper() + "}"


def _rpp_quote(text: str) -> str:
    """Safely quote a string for REAPER .rpp syntax."""
    clean = text.replace('"', "'").replace("\n", " ").replace("\r", "")
    return f'"{clean}"'


def _wav_duration(wav_path: Path) -> float:
    info = sf.info(str(wav_path))
    return float(info.frames) / float(info.samplerate) if info.samplerate else 0.0


def _encode_midi_track_for_rpp(track: mido.MidiTrack, tpb: int = 480) -> List[str]:
    """Convert a mido.MidiTrack into REAPER `<SOURCE MIDI>` inline event lines."""
    lines = [f"        HASDATA 1 {tpb} QN"]
    pending_delta = 0
    for msg in track:
        pending_delta += int(msg.time)
        if msg.is_meta:
            if msg.type in ("lyrics", "text"):
                meta_code = 0x05 if msg.type == "lyrics" else 0x01
                payload = bytes([0xFF, meta_code]) + msg.text.encode("utf-8", errors="replace")
                b64 = base64.b64encode(payload).decode("ascii")
                lines.append(f"        <X {pending_delta} 0")
                lines.append(f"          {b64}")
                lines.append("        >")
                pending_delta = 0
            elif msg.type == "end_of_track":
                lines.append(f"        E {pending_delta} b0 7b 00")
                pending_delta = 0
        else:
            raw = msg.bytes()
            if len(raw) == 3:
                lines.append(f"        E {pending_delta} {raw[0]:02x} {raw[1]:02x} {raw[2]:02x}")
                pending_delta = 0
            elif len(raw) == 2:
                lines.append(f"        E {pending_delta} {raw[0]:02x} {raw[1]:02x} 00")
                pending_delta = 0
    return lines


def _build_audio_track_block(
    track_name: str,
    rel_wav_path: str,
    length_sec: float,
    muted: bool = False,
    color: int = 0,
) -> List[str]:
    mute_flag = 1 if muted else 0
    lines = [
        "  <TRACK " + _reaper_guid(),
        f"    NAME {_rpp_quote(track_name)}",
        f"    PEAKCOL {color}",
        f"    MUTESOLO {mute_flag} 0 0",
        "    VOLPAN 1 0 -1 -1 1",
        "    NCHAN 2",
        "    <ITEM",
        "      POSITION 0",
        f"      LENGTH {length_sec:.6f}",
        "      LOOP 0",
        "      MUTE 0 0",
        f"      NAME {_rpp_quote(Path(rel_wav_path).name)}",
        f"      IGUID {_reaper_guid()}",
        f"      GUID {_reaper_guid()}",
        "      <SOURCE WAVE",
        f"        FILE {_rpp_quote(rel_wav_path)}",
        "      >",
        "    >",
        "  >",
    ]
    return lines


def _build_midi_inline_track_block(
    track_name: str,
    midi_track: mido.MidiTrack,
    length_sec: float,
    tpb: int = 480,
    color: int = 0,
) -> List[str]:
    lines = [
        "  <TRACK " + _reaper_guid(),
        f"    NAME {_rpp_quote(track_name)}",
        f"    PEAKCOL {color}",
        "    MUTESOLO 0 0 0",
        "    VOLPAN 1 0 -1 -1 1",
        "    NCHAN 2",
        "    <ITEM",
        "      POSITION 0",
        f"      LENGTH {length_sec:.6f}",
        "      LOOP 0",
        "      MUTE 0 0",
        f"      NAME {_rpp_quote(track_name)}",
        f"      IGUID {_reaper_guid()}",
        f"      GUID {_reaper_guid()}",
        "      <SOURCE MIDI",
    ]
    lines.extend(_encode_midi_track_for_rpp(midi_track, tpb=tpb))
    lines.extend(
        [
            "      >",
            "    >",
            "  >",
        ]
    )
    return lines


def _build_midi_file_ref_track_block(
    track_name: str,
    rel_midi_path: str,
    length_sec: float,
    muted: bool = True,
    color: int = 0,
) -> List[str]:
    mute_flag = 1 if muted else 0
    return [
        "  <TRACK " + _reaper_guid(),
        f"    NAME {_rpp_quote(track_name)}",
        f"    PEAKCOL {color}",
        f"    MUTESOLO {mute_flag} 0 0",
        "    VOLPAN 1 0 -1 -1 1",
        "    NCHAN 2",
        "    <ITEM",
        "      POSITION 0",
        f"      LENGTH {length_sec:.6f}",
        "      LOOP 0",
        "      MUTE 0 0",
        f"      NAME {_rpp_quote(rel_midi_path)}",
        f"      IGUID {_reaper_guid()}",
        f"      GUID {_reaper_guid()}",
        "      <SOURCE MIDI",
        f"        FILE {_rpp_quote(rel_midi_path)}",
        "      >",
        "    >",
        "  >",
    ]


def generate_reaper_rpp(
    slug: str,
    notes_mid_path: Path,
    stems_dir: Path,
    tempo_meta: Dict[str, object],
    blueprint: SongBlueprint,
) -> str:
    """Build complete plain-text REAPER `.rpp` content."""
    try:
        mid = mido.MidiFile(str(notes_mid_path), charset="utf-8")
    except UnicodeDecodeError:
        mid = mido.MidiFile(str(notes_mid_path), charset="latin-1")
    tpb = mid.ticks_per_beat or 480
    tick_to_sec = _build_tick_to_sec_converter(mid)

    global_bpm = float(tempo_meta.get("global_bpm", 120.0))
    song_wav = stems_dir / "song.wav"
    duration_sec = _wav_duration(song_wav) if song_wav.exists() else float(tempo_meta.get("duration_sec", 12.0))
    duration_sec = max(1.0, duration_sec)

    # Extract tempo points from Track 0
    tempo_points: List[Tuple[float, float]] = []
    if mid.tracks:
        abs_t = 0
        for msg in mid.tracks[0]:
            abs_t += msg.time
            if msg.type == "set_tempo":
                tempo_points.append((tick_to_sec(abs_t), float(mido.tempo2bpm(msg.tempo))))
    if not tempo_points:
        tempo_points.append((0.0, global_bpm))

    # Extract named MIDI tracks and section markers
    tracks_by_name: Dict[str, mido.MidiTrack] = {}
    markers: List[Tuple[int, float, str]] = []
    for tr in mid.tracks:
        tname = None
        for msg in tr:
            if msg.type == "track_name":
                tname = msg.name.strip()
                break
        if tname:
            tracks_by_name[tname] = tr
            if tname == "EVENTS":
                abs_t = 0
                mid_idx = 1
                for msg in tr:
                    abs_t += msg.time
                    if msg.type == "text" and msg.text.startswith("[section ") and msg.text.endswith("]"):
                        label = msg.text[len("[section ") : -1].strip()
                        markers.append((mid_idx, tick_to_sec(abs_t), label))
                        mid_idx += 1

    now_ts = int(time.time())
    lines: List[str] = [
        f'<REAPER_PROJECT 0.1 "7.0/win64" {now_ts}',
        "  RIPPLE 0",
        "  GROUPOVERRIDE 0 0 0",
        "  AUTOXFADE 129",
        "  SAMPLERATE 44100 0 0",
        f"  TEMPO {global_bpm:.4f} 4 4",
        "  PLAYRATE 1 0 0.25 4",
        "  ZOOM 25 0 0",
        f"  NOTES 0 2",
        "  <NOTES",
        f"    |GHWT_Factory Project: {blueprint.meta.artist} - {blueprint.meta.title}",
        f"    |Slug: {slug} | Key: {blueprint.key or 'Unknown'} | BPM: {global_bpm:.2f}",
        "  >",
    ]

    for m_id, m_sec, m_label in markers:
        lines.append(f"  MARKER {m_id} {m_sec:.6f} {_rpp_quote(m_label)} 0 0 1 R {_reaper_guid()} 0")

    # Tempo envelope (<TEMPOENVEX>)
    # In REAPER: PT <time_sec> <bpm> <shape:1=square> <ts_packed: (den<<16)|num = 262148 for 4/4>
    lines.append("  <TEMPOENVEX")
    lines.append("    EGUID " + _reaper_guid())
    lines.append("    ACT 1 -1")
    lines.append("    VIS 1 0 1")
    lines.append("    LANEHEIGHT 0 0")
    lines.append("    ARM 0")
    lines.append("    DEFSHAPE 1 -1 -1")
    for idx, (t_sec, bpm) in enumerate(tempo_points):
        if idx == 0:
            lines.append(f"    PT {t_sec:.6f} {bpm:.4f} 1 262148 0 1")
        else:
            lines.append(f"    PT {t_sec:.6f} {bpm:.4f} 1")
    lines.append("  >")

    # Audio Stem Tracks (relative `stems/*.wav`)
    stem_specs = [
        ("AUDIO - Full Mix (Reference)", "song", True),
        ("AUDIO - Vocals", "vocals", False),
        ("AUDIO - Guitar", "guitar", False),
        ("AUDIO - Bass", "bass", False),
        ("AUDIO - Drums", "drums", False),
        ("AUDIO - Other", "other", False),
    ]
    for label, stem_key, is_muted in stem_specs:
        wav_file = stems_dir / f"{stem_key}.wav"
        if not wav_file.exists():
            continue
        dur = _wav_duration(wav_file) or duration_sec
        lines.extend(
            _build_audio_track_block(
                track_name=label,
                rel_wav_path=f"stems/{stem_key}.wav",
                length_sec=dur,
                muted=is_muted,
                color=_TRACK_COLORS.get(stem_key, 0),
            )
        )

    # Chart MIDI Tracks (per-part tracks extracted from notes.mid)
    for midi_name in ("EVENTS", "PART GUITAR", "PART BASS", "PART DRUMS", "PART VOCALS"):
        if midi_name in tracks_by_name:
            lines.extend(
                _build_midi_inline_track_block(
                    track_name=midi_name,
                    midi_track=tracks_by_name[midi_name],
                    length_sec=duration_sec,
                    tpb=tpb,
                    color=_TRACK_COLORS.get(midi_name, 0),
                )
            )

    # Linked notes.mid reference track (muted) for direct file linkage
    lines.extend(
        _build_midi_file_ref_track_block(
            track_name="MIDI Source (notes.mid)",
            rel_midi_path="notes.mid",
            length_sec=duration_sec,
            muted=True,
            color=_TRACK_COLORS["NOTES_MID_REF"],
        )
    )

    lines.append(">")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Strict RPP Syntax Parser & Validator (used by Stage 05 and pytest)
# ---------------------------------------------------------------------------


@dataclass
class RPPNode:
    tag: str
    header: str
    props: List[str] = field(default_factory=list)
    children: List["RPPNode"] = field(default_factory=list)


def parse_rpp_text(rpp_text: str) -> RPPNode:
    """Strictly parse a REAPER `.rpp` file into a tree, raising ValueError on any syntax/balance error."""
    stack: List[RPPNode] = []
    root: Optional[RPPNode] = None

    for lineno, raw_line in enumerate(rpp_text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("<"):
            parts = line[1:].split(None, 1)
            if not parts:
                raise ValueError(f"Line {lineno}: Empty block header '<'")
            node = RPPNode(tag=parts[0], header=parts[1] if len(parts) > 1 else "")
            if stack:
                stack[-1].children.append(node)
            else:
                if root is not None:
                    raise ValueError(f"Line {lineno}: Multiple root blocks in .rpp")
                root = node
            stack.append(node)
        elif line == ">":
            if not stack:
                raise ValueError(f"Line {lineno}: Unmatched closing '>'")
            stack.pop()
        else:
            if not stack:
                raise ValueError(f"Line {lineno}: Property outside any block: {line}")
            stack[-1].props.append(line)

    if stack:
        raise ValueError(f"Unclosed RPP block(s): {[n.tag for n in stack]}")
    if root is None or root.tag != "REAPER_PROJECT":
        raise ValueError("RPP root block must be <REAPER_PROJECT>")
    return root


def validate_rpp_project(rpp_path: Path) -> Dict[str, object]:
    """Validate syntax, tempo envelope, track count, and relative file references of an .rpp file."""
    text = rpp_path.read_text(encoding="utf-8")
    root = parse_rpp_text(text)

    base_dir = rpp_path.parent
    has_tempo_env = any(c.tag == "TEMPOENVEX" for c in root.children)
    tracks = [c for c in root.children if c.tag == "TRACK"]
    track_names: List[str] = []
    referenced_files: List[str] = []
    missing_files: List[str] = []

    def _walk(node: RPPNode) -> None:
        for prop in node.props:
            m = re.match(r'^FILE\s+"([^"]+)"$', prop)
            if m:
                rel = m.group(1)
                referenced_files.append(rel)
                if not (base_dir / rel).exists():
                    missing_files.append(rel)
        for ch in node.children:
            _walk(ch)

    for tr in tracks:
        for prop in tr.props:
            m = re.match(r'^NAME\s+"([^"]+)"$', prop)
            if m:
                track_names.append(m.group(1))
                break
        _walk(tr)

    if not has_tempo_env:
        raise ValueError("RPP missing <TEMPOENVEX> tempo map.")
    if missing_files:
        raise ValueError(f"RPP references missing relative files: {missing_files}")
    if "notes.mid" not in referenced_files:
        raise ValueError("RPP does not reference relative 'notes.mid'.")

    return {
        "valid": True,
        "track_count": len(tracks),
        "track_names": track_names,
        "referenced_files": referenced_files,
        "has_tempo_env": has_tempo_env,
    }


def build_ghwt_song_ini(
    blueprint: SongBlueprint,
    sanitize_fonts: bool = True,
    accent_mode: Optional[str] = None,
) -> str:
    """Generate GHWT:DE / AddyMills GH Toolkit `song.ini` with font-safe in-game Title, Artist & Checksum.

    Ensures:
    - Clean ASCII `Checksum` (no spaces, accents, or YouTube IDs, max 32 chars)
    - Clean `Title` & `Artist` with yt-dlp IDs / video tags removed
    - When `accent_mode` is provided (e.g. ``"creative"``, ``"digraph"``, ``"plain"``),
      formats Title/Artist/Genre via `format_ghwt_ascii` into 100% pure ASCII.
    - When `accent_mode` is None, preserves legacy GHWT font sanitization (`ő -> ö`, `ű -> ü`).
    """
    clean_artist = strip_download_junk(blueprint.meta.artist or "Unknown Artist")
    clean_title = strip_download_junk(blueprint.meta.title or blueprint.meta.slug)
    raw_genre = blueprint.meta.genre or "Alternative Rock"
    if accent_mode:
        in_game_artist = format_ghwt_ascii(clean_artist, mode=accent_mode) or "Unknown Artist"
        in_game_title = format_ghwt_ascii(clean_title, mode=accent_mode) or blueprint.meta.slug
        genre_val = format_ghwt_ascii(raw_genre, mode=accent_mode) or "Alternative Rock"
    else:
        in_game_artist = sanitize_ghwt_text(clean_artist, enabled=sanitize_fonts)
        in_game_title = sanitize_ghwt_text(clean_title, enabled=sanitize_fonts)
        genre_val = sanitize_ghwt_text(raw_genre, enabled=sanitize_fonts)

    checksum = make_clean_slug(clean_artist, clean_title, fallback=blueprint.meta.slug)[:32].strip("_") or "ghwt_song"
    year_val = blueprint.meta.year or 2026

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
        "Singer=Male",
        f"Genre={genre_val}",
        "Countoff=HiHat01",
        "Volume=0",
        "UseNewClips=1",
        "MicForBassist=1",
        "MicForGuitarist=1",
        "DrumKit=classicrock",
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
    return "\n".join(lines)


def run_build_reaper(
    slug: str,
    config_path: Optional[Path] = None,
) -> Path:
    """Execute Stage 05 REAPER project + GHWT:DE `song.ini` build for `slug`."""
    bootstrap_env()
    cfg = load_config(config_path)
    paths = resolve_paths(cfg)
    work_dir = paths["work"]
    song_work = work_dir / slug
    ready_dir = paths["ready_to_edit"] / slug
    stems_dir = ready_dir / "stems"
    notes_mid_path = ready_dir / "notes.mid"

    bp_path = song_work / "blueprint.json"
    tmeta_path = song_work / "tempo_meta.json"
    for req in (bp_path, tmeta_path, notes_mid_path):
        if not req.exists():
            raise FileNotFoundError(f"Missing prerequisite artifact: {req}")

    blueprint = SongBlueprint.model_validate_json(bp_path.read_text(encoding="utf-8"))
    tempo_meta = json.loads(tmeta_path.read_text(encoding="utf-8"))

    manifest = load_manifest(work_dir, slug)
    mark_stage_running(work_dir, manifest, "05_build_reaper")

    try:
        rpp_text = generate_reaper_rpp(
            slug=slug,
            notes_mid_path=notes_mid_path,
            stems_dir=stems_dir,
            tempo_meta=tempo_meta,
            blueprint=blueprint,
        )
        rpp_path = ready_dir / f"{slug}.rpp"
        rpp_path.write_text(rpp_text, encoding="utf-8")

        sanitize_fonts = bool(cfg.get("vocals", {}).get("sanitize_hungarian_fonts", True))
        accent_mode = cfg.get("vocals", {}).get("ghwt_accent_mode")
        song_ini_path = ready_dir / "song.ini"
        song_ini_path.write_text(
            build_ghwt_song_ini(blueprint, sanitize_fonts=sanitize_fonts, accent_mode=accent_mode),
            encoding="utf-8",
        )

        summary = validate_rpp_project(rpp_path)
        mark_stage_done(
            work_dir,
            manifest,
            "05_build_reaper",
            artifacts={
                "reaper_rpp": str(rpp_path.resolve()),
                "song_ini": str(song_ini_path.resolve()),
            },
            notes=[
                f"Generated valid REAPER project ({summary['track_count']} tracks, {len(summary['referenced_files'])} linked assets) + GHWT:DE song.ini."
            ],
        )
        return rpp_path
    except Exception as exc:
        mark_stage_failed(work_dir, manifest, "05_build_reaper", str(exc))
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 05: Build REAPER (.rpp) project")
    parser.add_argument("--song", required=True, help="Song slug")
    parser.add_argument("--config", type=Path, default=None, help="Optional config.yaml path")
    args = parser.parse_args()

    rpp = run_build_reaper(args.song, config_path=args.config)
    print(f"[05_build_reaper] Wrote REAPER project: {rpp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
