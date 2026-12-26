"""Shared configuration, environment bootstrapping, schemas, and utilities for GHWT_Factory."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
import soundfile as sf
import yaml
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AUDIO_EXTENSIONS = (".flac", ".wav", ".mp3", ".ogg", ".m4a")
STAGE_ORDER = [
    "00_intake",
    "01_stems_and_tempo",
    "02_chart_instruments",
    "03_chart_vocals",
    "04_merge_and_validate",
    "05_build_reaper",
]
# Raise this whenever stages 01-03 chart noticeably better, so older songs are offered a refresh
CHART_VERSION = 4
QUALITY_FILE = "quality.json"


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def format_mmss(seconds: float) -> str:
    """Format seconds as MM:SS (clamped at 00:00)."""
    sec = max(0.0, float(seconds))
    mins = int(sec // 60)
    rem = int(round(sec % 60))
    if rem == 60:
        mins += 1
        rem = 0
    return f"{mins:02d}:{rem:02d}"


def bootstrap_env(root: Path = PROJECT_ROOT) -> Dict[str, str]:
    """Load .env and force ML cache environment variables into workspace ./.cache/."""
    env_file = root / ".env"
    loaded: Dict[str, str] = {}
    if env_file.exists():
        for raw_line in env_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if val.startswith("./") or val.startswith(".\\"):
                val = str((root / val[2:]).resolve())
            loaded[key] = val

    defaults = {
        "HF_HOME": str((root / ".cache" / "huggingface").resolve()),
        "TORCH_HOME": str((root / ".cache" / "torch").resolve()),
        "XDG_CACHE_HOME": str((root / ".cache" / "xdg").resolve()),
        "TIMM_CACHE_DIR": str((root / ".cache" / "timm").resolve()),
        "PYANNOTE_CACHE": str((root / ".cache" / "pyannote").resolve()),
    }
    defaults.update(loaded)

    for key, val in defaults.items():
        os.environ[key] = val
        Path(val).mkdir(parents=True, exist_ok=True)

    # On Windows, expose PyTorch's bundled CUDA 12 / cuDNN 9 DLLs (torch/lib)
    # so ctranslate2 / faster-whisper / whisperx find cudnn_ops64_9.dll & cublas64_12.dll.
    if os.name == "nt":
        import sys as _sys

        site_pkgs = Path(_sys.prefix) / "Lib" / "site-packages"
        dll_dirs = [
            site_pkgs / "torch" / "lib",
            site_pkgs / "nvidia" / "cudnn" / "bin",
            site_pkgs / "nvidia" / "cublas" / "bin",
        ]
        cur_path = os.environ.get("PATH", "")
        for d in dll_dirs:
            if d.is_dir():
                d_str = str(d.resolve())
                if d_str not in cur_path:
                    cur_path = d_str + os.pathsep + cur_path
                try:
                    os.add_dll_directory(d_str)
                except Exception:
                    pass
        os.environ["PATH"] = cur_path

    return defaults


def load_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load config.yaml with safe defaults."""
    path = config_path or (PROJECT_ROOT / "config.yaml")
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


def resolve_paths(cfg: Dict[str, Any], root: Path = PROJECT_ROOT) -> Dict[str, Path]:
    """Resolve core workspace directories from config."""
    p = cfg.get("paths", {})
    return {
        "inbox": (root / p.get("inbox", "inbox")).resolve(),
        "work": (root / p.get("work", "work")).resolve(),
        "ready_to_edit": (root / p.get("ready_to_edit", "ready_to_edit")).resolve(),
        "exports": (root / p.get("exports", "exports")).resolve(),
        "cache_dir": (root / p.get("cache_dir", ".cache")).resolve(),
    }


def find_song_exports(
    paths: Dict[str, Path],
    slug: str,
    artist: str = "",
    title: str = "",
) -> Dict[str, Dict[str, Any]]:
    """Locate GHWT:DE and Clone Hero exports for `slug` across unified `exports/` and legacy `ready_to_edit/` paths.

    Checks both:
      - Unified: `exports/GHWT_DE/<checksum>/` and `exports/Clone_Hero/<Artist - Title>/`
      - Legacy:  `ready_to_edit/<slug>/GHWT_MOD/*/` and `ready_to_edit/<slug>/CLONE_HERO/*/`

    When both unified and legacy builds exist, picks the directory with the newest `song.ini`
    (preferring unified on ties).
    """
    from scripts.chord_analyzer import make_clean_slug, strip_download_junk

    eff_artist = (artist or "").strip()
    eff_title = (title or "").strip()

    if not eff_artist or not eff_title:
        work_dir = paths.get("work")
        inbox_dir = paths.get("inbox")
        if work_dir is not None:
            bp_path = work_dir / slug / "blueprint.json"
            if bp_path.is_file():
                try:
                    bp_data = json.loads(bp_path.read_text(encoding="utf-8"))
                    meta = bp_data.get("meta") or {}
                    eff_artist = eff_artist or str(meta.get("artist") or "").strip()
                    eff_title = eff_title or str(meta.get("title") or "").strip()
                except (OSError, ValueError):
                    pass
        if (not eff_artist or not eff_title) and inbox_dir is not None:
            meta_path = inbox_dir / slug / "meta.yaml"
            if meta_path.is_file():
                try:
                    m_obj = yaml.safe_load(meta_path.read_text(encoding="utf-8")) or {}
                    if isinstance(m_obj, dict):
                        eff_artist = eff_artist or str(m_obj.get("artist") or "").strip()
                        eff_title = eff_title or str(m_obj.get("title") or "").strip()
                except Exception:
                    pass

    clean_artist = strip_download_junk(eff_artist)
    clean_title = strip_download_junk(eff_title)

    # Deterministic GHWT:DE checksum matching scripts.06_compile_ghwt.make_ghwt_checksum
    raw_slug = make_clean_slug(clean_artist, clean_title, fallback=slug or "ghwtsong")
    checksum = re.sub(r"[^a-z0-9]+", "", raw_slug.lower())
    if not checksum:
        checksum = re.sub(r"[^a-z0-9]+", "", (slug or "ghwtsong").lower()) or "ghwtsong"
    if checksum[0].isdigit():
        checksum = f"s{checksum}"
    checksum = checksum[:24]

    # Deterministic Clone Hero folder name matching scripts.07_export_clone_hero.make_clone_hero_folder_name
    raw_ch = (
        f"{clean_artist} - {clean_title}"
        if (clean_artist and clean_artist.lower() != "unknown artist" and clean_title)
        else (clean_title or slug)
    )
    ch_folder_name = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "", raw_ch).strip(" .")[:96] or slug

    ready_dir = paths["ready_to_edit"] / slug
    exports_root = paths.get("exports") or (paths["ready_to_edit"].parent / "exports")

    def _pick_newest(legacy_parent: Path, unified_candidates: List[Path]) -> Dict[str, Any]:
        best_dir: Optional[Path] = None
        best_mtime: Optional[float] = None

        # Check legacy candidates first so unified wins on equal mtime
        if legacy_parent.is_dir():
            for ini_p in sorted(legacy_parent.glob("*/song.ini")):
                if not ini_p.is_file():
                    continue
                try:
                    mt = ini_p.stat().st_mtime
                except OSError:
                    continue
                if best_mtime is None or mt > best_mtime:
                    best_mtime = mt
                    best_dir = ini_p.parent

        seen_unified = set()
        for cand in unified_candidates:
            try:
                key = str(cand.resolve()).lower()
            except OSError:
                key = str(cand).lower()
            if key in seen_unified:
                continue
            seen_unified.add(key)
            ini_p = cand / "song.ini"
            if not ini_p.is_file():
                continue
            try:
                mt = ini_p.stat().st_mtime
            except OSError:
                continue
            if best_mtime is None or mt >= best_mtime:
                best_mtime = mt
                best_dir = cand

        return {
            "dir": str(best_dir.resolve()) if best_dir is not None else "",
            "name": best_dir.name if best_dir is not None else "",
            "updated": best_mtime,
        }

    ghwt_unified: List[Path] = [exports_root / "GHWT_DE" / checksum]
    slug_alnum = re.sub(r"[^a-z0-9]+", "", (slug or "").lower())
    if slug_alnum:
        if slug_alnum[0].isdigit():
            slug_alnum = f"s{slug_alnum}"
        slug_alnum = slug_alnum[:24]
        if slug_alnum != checksum:
            ghwt_unified.append(exports_root / "GHWT_DE" / slug_alnum)

    ch_unified: List[Path] = [exports_root / "Clone_Hero" / ch_folder_name]
    if slug and slug != ch_folder_name:
        ch_unified.append(exports_root / "Clone_Hero" / slug)

    return {
        "ghwt": _pick_newest(ready_dir / "GHWT_MOD", ghwt_unified),
        "clone_hero": _pick_newest(ready_dir / "CLONE_HERO", ch_unified),
    }


def cleanup_gpu() -> None:
    """Release Python and CUDA VRAM buffers between sequential GPU stages."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        pass


def get_cuda_info() -> Dict[str, Any]:
    """Return safe CUDA capability info without crashing if torch is absent."""
    info: Dict[str, Any] = {
        "torch_installed": False,
        "cuda_available": False,
        "device_name": None,
        "compute_capability": None,
        "is_pascal_or_older": False,
    }
    try:
        import torch

        info["torch_installed"] = True
        info["torch_version"] = torch.__version__
        if torch.cuda.is_available():
            info["cuda_available"] = True
            info["device_name"] = torch.cuda.get_device_name(0)
            cap = torch.cuda.get_device_capability(0)
            info["compute_capability"] = list(cap)
            info["is_pascal_or_older"] = cap[0] < 7
    except Exception as exc:
        info["error"] = str(exc)
    return info


def select_whisper_compute_type(
    preferred: str = "int8",
    fallback: str = "float32",
    device: str = "cuda",
) -> str:
    """Select WhisperX/faster-whisper compute_type safely for Pascal (sm_61) GPUs.

    GTX 1070 (sm_61) lacks Tensor Cores and must NEVER run float16.
    """
    if device != "cuda":
        return "int8" if preferred == "int8" else "float32"

    cuda_info = get_cuda_info()
    if cuda_info.get("is_pascal_or_older", True):
        if preferred.lower() in ("float16", "fp16", "bfloat16"):
            return "int8"
    return preferred or fallback


def decode_audio_to_wav(
    src_path: Path,
    dst_wav: Path,
    sample_rate: int = 44100,
    channels: int = 2,
) -> Path:
    """Decode any audio file (flac/wav/mp3/ogg/m4a) into 44.1kHz 16-bit PCM WAV."""
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src_path),
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        "-c:a",
        "pcm_s16le",
        str(dst_wav),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0 and dst_wav.exists() and dst_wav.stat().st_size > 44:
            return dst_wav
    except FileNotFoundError:
        pass

    # Pure-Python fallback via librosa + soundfile
    import librosa

    y, _ = librosa.load(str(src_path), sr=sample_rate, mono=(channels == 1))
    if channels == 2 and y.ndim == 1:
        y = np.stack([y, y], axis=0)
    data = y.T if y.ndim == 2 else y
    sf.write(str(dst_wav), data, sample_rate, subtype="PCM_16")
    return dst_wav


def save_normalized_wav(
    audio: np.ndarray,
    sample_rate: int,
    out_path: Path,
    gain_scale: float = 1.0,
    target_sr: int = 44100,
) -> Tuple[Path, float]:
    """Save stereo 44.1 kHz / 16-bit PCM WAV with safe anti-clipping gain scaling.

    Accepts audio shaped (samples,), (channels, samples), or (samples, channels).
    Returns (out_path, duration_seconds).
    """
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=1)
    elif arr.ndim == 2:
        # Convert (channels, samples) -> (samples, channels)
        if arr.shape[0] <= 2 and arr.shape[1] > arr.shape[0]:
            arr = arr.T
        if arr.shape[1] == 1:
            arr = np.repeat(arr, 2, axis=1)
        elif arr.shape[1] > 2:
            arr = arr[:, :2]

    if sample_rate != target_sr:
        import librosa

        left = librosa.resample(arr[:, 0], orig_sr=sample_rate, target_sr=target_sr)
        right = librosa.resample(arr[:, 1], orig_sr=sample_rate, target_sr=target_sr)
        arr = np.stack([left, right], axis=1)
        sample_rate = target_sr

    arr = arr * float(gain_scale)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak > 0.98:
        arr = arr * (0.98 / peak)
    arr = np.clip(arr, -1.0, 1.0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), arr, sample_rate, subtype="PCM_16")
    duration = float(arr.shape[0]) / float(sample_rate)
    return out_path, duration


class TempoGrid:
    """Converts seconds <-> MIDI ticks using tempo_meta.json (supports exact tick-locked anchors)."""

    def __init__(self, tempo_meta: Dict[str, Any], tpb: int = 480) -> None:
        self.tpb = tpb
        self.duration_sec = float(tempo_meta.get("duration_sec", 0.0))
        raw_changes = tempo_meta.get("tempo_changes") or [
            {"time_sec": 0.0, "bpm": float(tempo_meta.get("global_bpm", 120.0))}
        ]
        if all("tick" in c for c in raw_changes):
            changes = sorted(raw_changes, key=lambda c: int(c["tick"]))
        else:
            changes = sorted(raw_changes, key=lambda c: float(c["time_sec"]))
        self.anchors: List[Tuple[float, float, float]] = []
        cur_t = 0.0
        cur_tick = 0.0
        cur_bpm = float(changes[0]["bpm"])
        self.anchors.append((0.0, 0.0, cur_bpm))
        for ch in changes[1:]:
            bpm = float(ch["bpm"])
            if "tick" in ch:
                next_tick = float(ch["tick"])
                if next_tick <= cur_tick:
                    continue
                # Match mido's exact integer microsecond tempo math so TempoGrid == tempo.mid to <0.1ms!
                us_per_beat = int(round(60_000_000.0 / cur_bpm))
                cur_t += ((next_tick - cur_tick) / float(tpb)) * (us_per_beat / 1_000_000.0)
                cur_tick = next_tick
                cur_bpm = bpm
                self.anchors.append((cur_t, cur_tick, cur_bpm))
            else:
                t = float(ch["time_sec"])
                if t <= cur_t:
                    continue
                cur_tick += (t - cur_t) * (cur_bpm / 60.0) * tpb
                cur_t = t
                cur_bpm = bpm
                self.anchors.append((cur_t, cur_tick, cur_bpm))

    def sec_to_tick(self, sec: float) -> int:
        sec = max(0.0, float(sec))
        t0, tick0, bpm = self.anchors[0]
        for a_t, a_tick, a_bpm in self.anchors:
            if sec >= a_t:
                t0, tick0, bpm = a_t, a_tick, a_bpm
            else:
                break
        return int(round(tick0 + (sec - t0) * (bpm / 60.0) * self.tpb))

    def tick_to_sec(self, tick: float) -> float:
        t0, tick0, bpm = self.anchors[0]
        for anchor in self.anchors:
            if tick < anchor[1]:
                break
            t0, tick0, bpm = anchor
        return t0 + (max(0.0, tick) - tick0) * 60.0 / (bpm * self.tpb)

    def quantize_tick(self, tick: int, subdivision: int = 16) -> int:
        step = max(1, int(round((4.0 * self.tpb) / subdivision)))
        return max(0, int(round(tick / step)) * step)


# ---------------------------------------------------------------------------
# Pydantic Data Models
# ---------------------------------------------------------------------------


class SongMeta(BaseModel):
    slug: str
    artist: str = "Unknown Artist"
    title: str = "Untitled"
    year: Optional[int] = None
    genre: str = "Alternative Rock"
    language: str = "auto"
    # "user" (song editor, meta.yaml or config) or "text" (read from the lyrics); older files do not say
    language_source: Optional[str] = None
    guitar_source: str = "auto"  # "auto" | "guitar" | "synth_keys" | "mix"
    checked_guitar_source: Optional[str] = None  # what the self-check found best while guitar_source is "auto"
    source_audio: str
    has_lyrics: bool = False
    has_chords: bool = False
    has_instruments_midi: bool = False
    instruments_midi_path: Optional[str] = None
    # Per-song start/end timing bounds (None = automatic defaults: >= 2.5s bar-aligned lead-in, full audio end)
    lead_in_sec: Optional[float] = None
    start_trim_sec: float = 0.0
    outro_sec: Optional[float] = None
    song_end_sec: Optional[float] = None


class ChordItem(BaseModel):
    symbol: str
    normalized_symbol: str
    root_midi: int  # 0..11 pitch class (C=0 .. B=11)
    quality: str  # "maj", "min", "5", "7", "dim", "aug", "sus"
    section: str = "verse_1"


class LyricLineSpec(BaseModel):
    index: int
    raw_text: str
    section: str = "verse_1"
    is_talkie: bool = False
    words: List[str] = Field(default_factory=list)
    syllables: List[str] = Field(default_factory=list)


class SectionSpec(BaseModel):
    name: str  # Human display name, e.g. "Verse 1"
    midi_name: str  # GHWT/RB normalized section name, e.g. "verse_1"
    chords: List[ChordItem] = Field(default_factory=list)
    lyric_line_indices: List[int] = Field(default_factory=list)


class SongBlueprint(BaseModel):
    schema_version: str = "1.0"
    meta: SongMeta
    key: Optional[str] = None
    sanitize_hungarian_fonts: bool = True
    sections: List[SectionSpec] = Field(default_factory=list)
    lyric_lines: List[LyricLineSpec] = Field(default_factory=list)
    chords_flat: List[ChordItem] = Field(default_factory=list)


class StageRecord(BaseModel):
    status: Literal["pending", "running", "done", "failed"] = "pending"
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    artifacts: Dict[str, str] = Field(default_factory=dict)
    notes: List[str] = Field(default_factory=list)
    error: Optional[str] = None


class SongManifest(BaseModel):
    slug: str
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    stages: Dict[str, StageRecord] = Field(
        default_factory=lambda: {name: StageRecord() for name in STAGE_ORDER}
    )


class QAFinding(BaseModel):
    severity: Literal["error", "warning", "info"]
    code: str
    timestamp_sec: float = 0.0
    timestamp_mmss: str = "00:00"
    track: str = "GLOBAL"
    message: str


class QAReport(BaseModel):
    slug: str
    midi_path: str
    valid: bool
    error_count: int = 0
    warning_count: int = 0
    info_count: int = 0
    summary: Dict[str, Any] = Field(default_factory=dict)
    findings: List[QAFinding] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Manifest Crash-Safety Helpers
# ---------------------------------------------------------------------------


def manifest_path_for(work_dir: Path, slug: str) -> Path:
    return work_dir / slug / "manifest.json"


def load_manifest(work_dir: Path, slug: str) -> SongManifest:
    """Load existing work/<slug>/manifest.json or initialize a new one."""
    mpath = manifest_path_for(work_dir, slug)
    if mpath.exists():
        data = json.loads(mpath.read_text(encoding="utf-8"))
        manifest = SongManifest.model_validate(data)
        for st in STAGE_ORDER:
            if st not in manifest.stages:
                manifest.stages[st] = StageRecord()
        return manifest
    manifest = SongManifest(slug=slug)
    save_manifest(work_dir, manifest)
    return manifest


def save_manifest(work_dir: Path, manifest: SongManifest) -> Path:
    """Atomically write manifest.json to work/<slug>/manifest.json."""
    mpath = manifest_path_for(work_dir, manifest.slug)
    mpath.parent.mkdir(parents=True, exist_ok=True)
    manifest.updated_at = utc_now_iso()
    tmp = mpath.with_suffix(".json.tmp")
    tmp.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    tmp.replace(mpath)
    return mpath


def is_stage_done(manifest: SongManifest, stage_name: str, verify_artifacts: bool = True) -> bool:
    """Check if a stage is marked done and all its recorded artifacts still exist."""
    rec = manifest.stages.get(stage_name)
    if not rec or rec.status != "done":
        return False
    if verify_artifacts:
        for path_str in rec.artifacts.values():
            if path_str and not Path(path_str).exists():
                return False
    return True


def mark_stage_running(work_dir: Path, manifest: SongManifest, stage_name: str) -> None:
    rec = manifest.stages.setdefault(stage_name, StageRecord())
    rec.status = "running"
    rec.started_at = utc_now_iso()
    rec.error = None
    save_manifest(work_dir, manifest)


def mark_stage_done(
    work_dir: Path,
    manifest: SongManifest,
    stage_name: str,
    artifacts: Dict[str, str],
    notes: Optional[List[str]] = None,
) -> None:
    rec = manifest.stages.setdefault(stage_name, StageRecord())
    rec.status = "done"
    rec.completed_at = utc_now_iso()
    rec.artifacts = artifacts
    rec.notes = notes or []
    rec.error = None
    save_manifest(work_dir, manifest)


def mark_stage_failed(
    work_dir: Path,
    manifest: SongManifest,
    stage_name: str,
    error_message: str,
) -> None:
    rec = manifest.stages.setdefault(stage_name, StageRecord())
    rec.status = "failed"
    rec.completed_at = utc_now_iso()
    rec.error = error_message
    save_manifest(work_dir, manifest)


# ---------------------------------------------------------------------------
# Self-check state
# ---------------------------------------------------------------------------


def file_fingerprint(path: Path) -> Optional[str]:
    return hashlib.sha1(path.read_bytes()).hexdigest() if path.is_file() else None


def load_quality(work_dir: Path, slug: str) -> Dict[str, Any]:
    try:
        data = json.loads((work_dir / slug / QUALITY_FILE).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def quality_state(paths: Dict[str, Path], slug: str) -> str:
    """`none` (no chart) | `unchecked` | `old_version` | `changed` (chart edited since) | `current`."""
    fingerprint = file_fingerprint(paths["ready_to_edit"] / slug / "notes.mid")
    if fingerprint is None:
        return "none"
    report = load_quality(paths["work"], slug)
    if not report:
        return "unchecked"
    if int(report.get("version", 0)) < CHART_VERSION:
        return "old_version"
    return "current" if report.get("fingerprint") == fingerprint else "changed"
