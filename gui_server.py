"""Local-first HTTP backend server for the GHWT_Factory Skeuomorphic Hardware Deck GUI.

Uses Python standard library (`ThreadingHTTPServer`) with zero extra dependencies:
- Serves `gui/` static assets (`index.html`, `styles.css`, `app.js`)
- Full REST API for inbox uploads, Hungarian syllabifier preview, config editing,
  pipeline execution (strict single-job GTX 1070 VRAM guard), MIDI validation, and REAPER launch
- Server-Sent Events (`/api/logs/stream`) for real-time VFD console streaming
- Byte-range WAV streaming (`/api/stems/<slug>/<name>.wav`) for Web Audio multi-stem mixing
"""

from __future__ import annotations

import argparse
import importlib
import json
import mimetypes
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
import webbrowser
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Set, Tuple
from urllib.parse import parse_qs, unquote, urlparse

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.chord_analyzer import (
    analyze_chords_from_stems,
    compare_lyrics_overlap,
    identify_song_from_audio,
    identify_song_from_filename,
    make_clean_slug,
    search_lrclib_lyrics,
)
from scripts.common import (
    AUDIO_EXTENSIONS,
    STAGE_ORDER,
    StageRecord,
    bootstrap_env,
    find_song_exports,
    get_cuda_info,
    is_stage_done,
    load_config,
    load_manifest,
    load_quality,
    quality_state,
    resolve_paths,
    save_manifest,
    utc_now_iso,
)
from scripts.export_bundle import (
    build_shareable_zip_bytes,
    compute_bundle_signature,
)
from scripts.hu_syllabify import (
    GHWT_ACCENT_MODES,
    format_ghwt_ascii,
    parse_lyric_line,
    resolve_lyrics_language,
)
from scripts.import_clone_hero import import_clone_hero_zip
from scripts.ideas_sync import (
    add_idea,
    add_idea_comment,
    configure_sync,
    connect_with_pair_code,
    delete_local_idea,
    disconnect_sync,
    generate_friend_pair_code,
    get_public_sync_status,
    load_ideas,
    push_local_only_ideas,
    set_idea_status,
    sync_ideas,
)
from scripts.update_app import (
    DEFAULT_GITHUB_BRANCH,
    DEFAULT_GITHUB_REPO,
    check_github_update,
    get_local_lan_ips,
    update_from_github,
)
from scripts.languages import UNKNOWN, normalize_language
from scripts.midi_editor import (
    apply_track_note_edits,
    get_song_timing,
    list_midi_backups,
    rechart_song_region,
    undo_last_midi_edit,
    update_song_timing,
)
from scripts.online_lookup import (
    diagnose_song_issues,
    download_youtube_audio,
    find_and_verify_chords,
    is_youtube_url,
    lookup_song_metadata,
    search_youtube,
)
from scripts.validate_midi import (
    extract_chart_for_preview,
    render_review_notes_md,
    validate_midi_file,
)

GUI_DIR = PROJECT_ROOT / "gui"
_SAFE_SLUG_RE = re.compile(r"^[A-Za-z0-9_\-]+$")
_ALLOWED_UPLOAD_EXTS = set(AUDIO_EXTENSIONS) | {".txt", ".yaml", ".yml", ".mid", ".midi"}
_VALID_WAVEFORM_STEMS = frozenset({"guitar", "bass", "drums", "vocals", "other", "song"})
_WAVEFORM_CACHE_LOCK = threading.Lock()
_WAVEFORM_CACHE: Dict[Tuple[str, str, int, int, int], Dict[str, Any]] = {}
_WAVEFORM_CACHE_MAX = 24


def compute_waveform_envelope(wav_path: Path, hz: int = 50) -> Dict[str, Any]:
    """Compute a compact peak + RMS amplitude envelope (0..1000 ints) at `hz` bins/sec for the Note Editor."""
    import numpy as np
    import soundfile as sf

    hz_i = max(10, min(100, int(hz)))
    st = wav_path.stat()
    cache_key = (str(wav_path.resolve()), wav_path.name, hz_i, int(st.st_mtime_ns), int(st.st_size))
    with _WAVEFORM_CACHE_LOCK:
        cached = _WAVEFORM_CACHE.get(cache_key)
        if cached is not None:
            return cached

    y, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    mono = np.mean(y, axis=1, dtype=np.float32) if y.shape[1] > 1 else y[:, 0]
    n_samples = int(mono.shape[0])
    dur = float(n_samples) / float(max(1, sr))
    step = max(1, int(round(sr / float(hz_i))))
    n_bins = max(1, int(np.ceil(n_samples / float(step))))
    pad = n_bins * step - n_samples
    if pad > 0:
        mono = np.pad(mono, (0, pad), mode="constant")
    blocks = mono.reshape(n_bins, step)
    peaks = np.max(np.abs(blocks), axis=1)
    rms = np.sqrt(np.mean(blocks * blocks, axis=1))

    # Normalize gently so quiet stems remain clearly legible while preserving dynamics
    ref = float(np.percentile(peaks, 99.5)) if peaks.size else 1.0
    scale = 1.0 / max(ref, 0.08)
    peaks_i = np.clip(np.round(peaks * scale * 1000.0), 0, 1000).astype(np.int32).tolist()
    rms_i = np.clip(np.round(rms * scale * 1000.0), 0, 1000).astype(np.int32).tolist()

    result: Dict[str, Any] = {
        "hz": float(sr) / float(step),
        "duration_sec": round(dur, 4),
        "bins": n_bins,
        "peaks": peaks_i,
        "rms": rms_i,
    }
    with _WAVEFORM_CACHE_LOCK:
        if len(_WAVEFORM_CACHE) >= _WAVEFORM_CACHE_MAX:
            _WAVEFORM_CACHE.pop(next(iter(_WAVEFORM_CACHE)))
        _WAVEFORM_CACHE[cache_key] = result
    return result


def _find_firefox_exe() -> Optional[str]:
    """Locate Mozilla Firefox executable so external popups/tabs open in Firefox instead of Edge."""
    candidates = [
        shutil.which("firefox"),
        r"C:\Program Files\Mozilla Firefox\firefox.exe",
        r"C:\Program Files (x86)\Mozilla Firefox\firefox.exe",
        str(Path.home() / "AppData" / "Local" / "Mozilla Firefox" / "firefox.exe"),
    ]
    for exe in candidates:
        if exe and Path(exe).exists():
            return str(Path(exe))
    return None


def open_url_in_firefox(url: str) -> str:
    """Open an http(s) URL in Mozilla Firefox (falling back to default browser if unavailable)."""
    ff = _find_firefox_exe()
    if ff:
        subprocess.Popen(
            [ff, url],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
        )
        return "firefox"
    webbrowser.open(url)
    return "default"


def sanitize_slug(raw: str) -> str:
    """Convert arbitrary user text into a filesystem-safe ASCII song slug."""
    trans = str.maketrans(
        "áéíóöőúüűÁÉÍÓÖŐÚÜŰ",
        "aeiooouuuAEIOOOUUU",
    )
    folded = unicodedata.normalize("NFKD", raw.strip().translate(trans))
    ascii_s = "".join(ch for ch in folded if not unicodedata.combining(ch)).lower()
    cleaned = re.sub(r"[^a-z0-9_\-]+", "_", ascii_s).strip("_")
    return cleaned or f"song_{int(time.time())}"


_VALID_QUEUE_JOB_TYPES = frozenset(
    {
        "convert",
        "rechart",
        "repair",
        "export_ghwt",
        "export_clone_hero",
        "export_both",
        "youtube_import",
    }
)
_SLUG_REQUIRED_JOB_TYPES = frozenset(
    {"rechart", "export_ghwt", "export_clone_hero", "export_both"}
)


class PipelineJobManager:
    """Thread-safe single-job runner + sequential queue enforcing GTX 1070 VRAM safety."""

    def __init__(self, root: Path = PROJECT_ROOT) -> None:
        self.root = root
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._proc: Optional[subprocess.Popen[str]] = None
        self._state: Dict[str, Any] = {
            "running": False,
            "song": None,
            "command": None,
            "started_at": None,
            "finished_at": None,
            "exit_code": None,
        }
        self._logs: Deque[Dict[str, str]] = deque(maxlen=400)
        self._subscribers: List[queue.Queue[Dict[str, str]]] = []
        self._queue: List[Dict[str, Any]] = []
        self._current_job: Optional[Dict[str, Any]] = None
        self._history: Deque[Dict[str, Any]] = deque(maxlen=40)
        self._next_id: int = 1
        self._worker_thread: Optional[threading.Thread] = None

    @staticmethod
    def _public_job(job: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if job is None:
            return None
        return {k: v for k, v in job.items() if not k.startswith("_")}

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def get_queue_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "running": bool(self._state["running"] or self._current_job is not None),
                "current": self._public_job(self._current_job),
                "pending": [self._public_job(j) for j in self._queue],
                "history": [self._public_job(j) for j in self._history],
            }

    def get_logs(self) -> List[Dict[str, str]]:
        with self._lock:
            return list(self._logs)

    def subscribe(self) -> queue.Queue[Dict[str, str]]:
        q: queue.Queue[Dict[str, str]] = queue.Queue(maxsize=200)
        with self._lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue[Dict[str, str]]) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def emit_log(self, line: str, level: str = "info") -> None:
        entry = {"ts": utc_now_iso(), "level": level, "text": line}
        with self._lock:
            self._logs.append(entry)
            dead = []
            for q in self._subscribers:
                try:
                    q.put_nowait(entry)
                except queue.Full:
                    dead.append(q)
            for q in dead:
                self._subscribers.remove(q)

    def _ensure_worker_locked(self) -> None:
        if self._worker_thread is None or not self._worker_thread.is_alive():
            self._worker_thread = threading.Thread(
                target=self._queue_worker_loop,
                name="ghwt-job-queue",
                daemon=True,
            )
            self._worker_thread.start()

    def enqueue(self, items: List[Dict[str, Any]], app: "GHWTAppState") -> List[Dict[str, Any]]:
        if not isinstance(items, list) or not items:
            raise ValueError("Queue items must be a non-empty list.")

        prepared: List[Dict[str, Any]] = []
        for raw in items:
            if not isinstance(raw, dict):
                raise ValueError("Each queue item must be an object.")
            jtype = str(raw.get("type") or "").strip().lower()
            if jtype not in _VALID_QUEUE_JOB_TYPES:
                raise ValueError(
                    f"Unsupported job type {jtype!r}; expected one of {sorted(_VALID_QUEUE_JOB_TYPES)}."
                )
            slug_val = raw.get("slug")
            if slug_val is None and "song" in raw:
                slug_val = raw.get("song")
            slug = str(slug_val).strip() if slug_val is not None and str(slug_val).strip() else None
            if slug and not _SAFE_SLUG_RE.match(slug):
                raise ValueError(f"Invalid song slug: {slug!r}")
            if jtype in _SLUG_REQUIRED_JOB_TYPES and not slug:
                raise ValueError(f"Job type '{jtype}' requires a valid 'slug'.")

            opts = dict(raw.get("options") or {}) if isinstance(raw.get("options"), dict) else {}
            # Allow top-level convenience keys on queue items as well
            for k in (
                "force",
                "skip_gpu_models",
                "max_retries",
                "audio_format",
                "url",
                "artist",
                "title",
                "year",
                "genre",
                "language",
                "auto_lyrics",
                "auto_chords",
                "auto_convert",
            ):
                if k in raw and k not in opts:
                    opts[k] = raw[k]

            if jtype == "youtube_import" and not str(opts.get("url") or "").strip():
                raise ValueError("Job type 'youtube_import' requires a 'url' option.")

            default_label = f"{jtype}: {slug or opts.get('title') or opts.get('url') or 'all'}"
            label = str(raw.get("label") or default_label).strip()
            prepared.append(
                {
                    "type": jtype,
                    "slug": slug,
                    "label": label,
                    "options": opts,
                    "status": "pending",
                    "queued_at": utc_now_iso(),
                    "started_at": None,
                    "finished_at": None,
                    "error": None,
                    "result": None,
                    "_app": app,
                }
            )

        added_public: List[Dict[str, Any]] = []
        with self._cond:
            for item in prepared:
                item["id"] = f"job_{self._next_id}"
                self._next_id += 1
                self._queue.append(item)
                added_public.append(self._public_job(item) or {})
            self._ensure_worker_locked()
            self._cond.notify_all()

        for pub in added_public:
            self.emit_log(f"QUEUED [{pub['id']}]: {pub['label']}", level="sys")
        return added_public

    def remove_pending(self, job_id: str) -> bool:
        target = str(job_id or "").strip()
        if not target:
            return False
        with self._cond:
            for idx, item in enumerate(self._queue):
                if item.get("id") == target:
                    self._queue.pop(idx)
                    self._cond.notify_all()
                    return True
        return False

    def reorder_pending(self, job_id: str, direction: str) -> bool:
        target = str(job_id or "").strip()
        dir_norm = str(direction or "").strip().lower()
        if not target or dir_norm not in ("up", "down"):
            return False
        with self._cond:
            idx = next((i for i, item in enumerate(self._queue) if item.get("id") == target), None)
            if idx is None:
                return False
            new_idx = idx - 1 if dir_norm == "up" else idx + 1
            if new_idx < 0 or new_idx >= len(self._queue):
                return False
            self._queue[idx], self._queue[new_idx] = self._queue[new_idx], self._queue[idx]
            return True

    def clear_pending(self) -> int:
        with self._cond:
            count = len(self._queue)
            self._queue.clear()
            return count

    def _run_pipeline_subprocess_sync(
        self,
        cmd: List[str],
        song: Optional[str],
    ) -> int:
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"

        proc = subprocess.Popen(
            cmd,
            cwd=str(self.root),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )
        with self._lock:
            self._proc = proc
            self._state["command"] = " ".join(cmd)
            self._state["song"] = song or "__all__"

        self.emit_log(f"LAUNCH: {' '.join(cmd)}", level="sys")
        rc = -1
        try:
            if proc.stdout is not None:
                for raw_line in proc.stdout:
                    line = raw_line.rstrip("\r\n")
                    if line:
                        lvl = "err" if ("[FAIL]" in line or "Error" in line or "Traceback" in line) else "info"
                        self.emit_log(line, level=lvl)
            rc = proc.wait()
        except Exception as exc:
            self.emit_log(f"Runner error: {exc}", level="err")
            rc = -1
        finally:
            with self._lock:
                self._proc = None
        return rc

    def _build_pipeline_cmd(
        self,
        song: Optional[str] = None,
        force: bool = False,
        skip_gpu_models: bool = False,
        max_retries: int = 2,
        repair: bool = False,
        config_path: Optional[Path] = None,
    ) -> List[str]:
        cmd = [sys.executable, "-u", str(self.root / "run_pipeline.py")]
        if song:
            cmd.extend(["--song", song])
        if force:
            cmd.append("--force")
        if repair:
            cmd.append("--repair")
        if config_path is not None and config_path.resolve() != (self.root / "config.yaml").resolve():
            cmd.extend(["--config", str(config_path.resolve())])
        if skip_gpu_models:
            cmd.append("--skip-gpu-models")
        cmd.extend(["--max-retries", str(max(0, min(5, int(max_retries))))])
        return cmd

    def _execute_queued_job(self, job: Dict[str, Any]) -> Tuple[bool, Any, Optional[str], int]:
        jtype = job["type"]
        slug = job.get("slug")
        opts = job.get("options") or {}
        app: "GHWTAppState" = job["_app"]
        config_path = app.config_path

        try:
            if jtype == "convert":
                cmd = self._build_pipeline_cmd(
                    song=slug,
                    force=bool(opts.get("force", False)),
                    skip_gpu_models=bool(opts.get("skip_gpu_models", False)),
                    max_retries=int(opts.get("max_retries", 2)),
                    config_path=config_path,
                )
                rc = self._run_pipeline_subprocess_sync(cmd, slug)
                if rc != 0:
                    return False, None, f"Pipeline exited with code {rc}", rc
                return True, {"exit_code": 0}, None, 0

            if jtype == "rechart":
                paths = app.paths()
                if not (paths["work"] / str(slug) / "manifest.json").exists():
                    raise FileNotFoundError(f"Convert '{slug}' first so stems exist.")
                mf = load_manifest(paths["work"], str(slug))
                for st_name in ("02_chart_instruments", "04_merge_and_validate", "05_build_reaper"):
                    mf.stages[st_name] = StageRecord()
                save_manifest(paths["work"], mf)
                self.emit_log(f"FAST RE-CHART INSTRUMENTS [{slug}]: keeping stems & vocals intact!", level="ok")
                cmd = self._build_pipeline_cmd(
                    song=slug,
                    max_retries=int(opts.get("max_retries", 1)),
                    config_path=config_path,
                )
                rc = self._run_pipeline_subprocess_sync(cmd, slug)
                if rc != 0:
                    return False, None, f"Rechart exited with code {rc}", rc
                return True, {"exit_code": 0}, None, 0

            if jtype == "repair":
                cmd = self._build_pipeline_cmd(
                    song=slug,
                    repair=True,
                    max_retries=int(opts.get("max_retries", 2)),
                    config_path=config_path,
                )
                rc = self._run_pipeline_subprocess_sync(cmd, slug)
                if rc != 0:
                    return False, None, f"Repair exited with code {rc}", rc
                return True, {"exit_code": 0}, None, 0

            if jtype == "export_ghwt":
                compile_mod = importlib.import_module("scripts.06_compile_ghwt")
                self.emit_log(f"GHWT:DE MOD COMPILER [{slug}]: Building .pak.xen & FSB4 audio banks...", level="info")
                res = compile_mod.compile_ghwt_mod(str(slug), config_path=config_path)
                self.emit_log(f"GHWT:DE MOD READY [{slug}]: {res.get('mod_dir', '')}", level="ok")
                return True, res, None, 0

            if jtype == "export_clone_hero":
                ch_mod = importlib.import_module("scripts.07_export_clone_hero")
                self.emit_log(f"CLONE HERO EXPORTER [{slug}]: Exporting song.ini + notes.mid + stems...", level="info")
                kwargs: Dict[str, Any] = {"config_path": config_path}
                if opts.get("audio_format"):
                    kwargs["audio_format"] = str(opts["audio_format"])
                res = ch_mod.export_clone_hero_song(str(slug), **kwargs)
                self.emit_log(f"CLONE HERO READY [{slug}]: {res.get('folder_name', '')}", level="ok")
                return True, res, None, 0

            if jtype == "export_both":
                compile_mod = importlib.import_module("scripts.06_compile_ghwt")
                ch_mod = importlib.import_module("scripts.07_export_clone_hero")
                self.emit_log(f"EXPORT BOTH [{slug}]: Compiling GHWT:DE mod...", level="info")
                res_ghwt = compile_mod.compile_ghwt_mod(str(slug), config_path=config_path)
                self.emit_log(f"EXPORT BOTH [{slug}]: Exporting Clone Hero folder...", level="info")
                kwargs = {"config_path": config_path}
                if opts.get("audio_format"):
                    kwargs["audio_format"] = str(opts["audio_format"])
                res_ch = ch_mod.export_clone_hero_song(str(slug), **kwargs)
                self.emit_log(f"EXPORT BOTH COMPLETE [{slug}]", level="ok")
                return True, {"ghwt": res_ghwt, "clone_hero": res_ch}, None, 0

            if jtype == "youtube_import":
                res = app.import_youtube_song(opts)
                if opts.get("auto_convert") and res.get("slug"):
                    self.enqueue(
                        [{"type": "convert", "slug": res["slug"], "label": f"Convert: {res['slug']}"}],
                        app,
                    )
                return True, res, None, 0

            return False, None, f"Unknown job type: {jtype}", 1
        except Exception as exc:
            self.emit_log(f"QUEUE JOB ERROR [{job['id']} {jtype}]: {exc}", level="err")
            return False, None, str(exc), 1

    def _queue_worker_loop(self) -> None:
        while True:
            with self._cond:
                while not self._queue or self._state["running"] or self._current_job is not None:
                    self._cond.wait()
                job = self._queue.pop(0)
                started = utc_now_iso()
                job["status"] = "running"
                job["started_at"] = started
                self._current_job = job
                self._state = {
                    "running": True,
                    "song": job.get("slug") or "__all__",
                    "command": f"queue:{job['type']}",
                    "started_at": started,
                    "finished_at": None,
                    "exit_code": None,
                }

            self.emit_log(f"QUEUE START [{job['id']}]: {job['label']}", level="sys")
            ok, result, err, rc = self._execute_queued_job(job)

            finished = utc_now_iso()
            with self._cond:
                job["status"] = "done" if ok else "failed"
                job["finished_at"] = finished
                job["error"] = err
                job["result"] = result
                self._history.append(self._public_job(job) or {})
                self._current_job = None
                self._proc = None
                self._state["running"] = False
                self._state["finished_at"] = finished
                self._state["exit_code"] = 0 if ok else (rc if rc != 0 else 1)
                self._cond.notify_all()

            self.emit_log(
                f"QUEUE FINISHED [{job['id']}]: {'OK' if ok else f'FAILED ({err})'}",
                level="ok" if ok else "err",
            )

    def start_pipeline(
        self,
        song: Optional[str] = None,
        force: bool = False,
        skip_gpu_models: bool = False,
        max_retries: int = 2,
        repair: bool = False,
        config_path: Optional[Path] = None,
    ) -> Tuple[bool, str]:
        with self._cond:
            if self._state["running"] or self._current_job is not None:
                return False, "A pipeline job is already running (GTX 1070 sequential VRAM lock active)."

            cmd = self._build_pipeline_cmd(
                song=song,
                force=force,
                skip_gpu_models=skip_gpu_models,
                max_retries=max_retries,
                repair=repair,
                config_path=config_path,
            )

            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"

            self._proc = subprocess.Popen(
                cmd,
                cwd=str(self.root),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
            )
            self._state = {
                "running": True,
                "song": song or "__all__",
                "command": " ".join(cmd),
                "started_at": utc_now_iso(),
                "finished_at": None,
                "exit_code": None,
            }

        self.emit_log(f"LAUNCH: {' '.join(cmd)}", level="sys")
        t = threading.Thread(target=self._reader_loop, daemon=True)
        t.start()
        return True, "Pipeline started."

    def _reader_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            for raw_line in proc.stdout:
                line = raw_line.rstrip("\r\n")
                if line:
                    lvl = "err" if ("[FAIL]" in line or "Error" in line or "Traceback" in line) else "info"
                    self.emit_log(line, level=lvl)
            rc = proc.wait()
        except Exception as exc:
            self.emit_log(f"Runner error: {exc}", level="err")
            rc = -1

        with self._cond:
            self._state["running"] = False
            self._state["finished_at"] = utc_now_iso()
            self._state["exit_code"] = rc
            self._proc = None
            self._cond.notify_all()

        self.emit_log(
            f"JOB FINISHED (exit={rc})",
            level="ok" if rc == 0 else "err",
        )

    def stop_pipeline(self) -> Tuple[bool, str]:
        with self._lock:
            proc = self._proc
            if not proc or not self._state["running"]:
                return False, "No active pipeline job."
            try:
                proc.terminate()
            except Exception as exc:
                return False, f"Failed to stop process: {exc}"
        self.emit_log("USER ABORT: Terminating active pipeline process...", level="warn")
        return True, "Termination signal sent."


def compute_backend_code_mtime(root: Path = PROJECT_ROOT) -> float:
    """Return latest mtime across gui_server.py and scripts/*.py so Launch_GHWT_Factory.bat upgrades on any backend change."""
    mtimes: List[float] = []
    srv = Path(__file__).resolve()
    if srv.is_file():
        mtimes.append(srv.stat().st_mtime)
    scripts_dir = srv.parent / "scripts"
    if scripts_dir.is_dir():
        for py in scripts_dir.glob("*.py"):
            try:
                mtimes.append(py.stat().st_mtime)
            except OSError:
                pass
    return max(mtimes) if mtimes else 0.0


class GHWTAppState:
    """Holds workspace root, cached CUDA info, library state, and pipeline job manager."""

    def __init__(self, root: Path = PROJECT_ROOT, config_path: Optional[Path] = None) -> None:
        self.root = root
        self.config_path = config_path or (root / "config.yaml")
        self.env_vars = bootstrap_env(root)
        self.cuda_info = get_cuda_info()
        self.ffmpeg_path = shutil.which("ffmpeg")
        self.jobs = PipelineJobManager(root)
        self.server_code_mtime = compute_backend_code_mtime(root)
        self.bind_host: str = "127.0.0.1"
        self.bind_port: int = 7860
        self.ideas_http_fn: Any = None
        self.httpd: Optional[ThreadingHTTPServer] = None
        self._state_lock = threading.Lock()
        self._lan_cache_lock = threading.Lock()
        self._lan_bundle_sig: Optional[Tuple[Tuple[str, int, int], ...]] = None
        self._lan_bundle_bytes: bytes = b""
        self._lan_bundle_manifest: Dict[str, Any] = {}

    def get_lan_network_info(self) -> Dict[str, Any]:
        lan_enabled = self.bind_host in ("0.0.0.0", "::", "")
        lan_ips = get_local_lan_ips()
        port = int(self.bind_port or 7860)
        lan_urls = [f"http://{ip}:{port}" for ip in lan_ips]
        return {
            "bind_host": self.bind_host,
            "bind_port": port,
            "lan_enabled": lan_enabled,
            "lan_ips": lan_ips,
            "lan_urls": lan_urls,
        }

    def get_lan_update_bundle(self) -> Tuple[bytes, Dict[str, Any]]:
        """Build/cache a clean, read-only code-only update ZIP (excludes songs, .venv, .cache)."""
        sig = compute_bundle_signature(root=self.root, include_models=False)
        with self._lan_cache_lock:
            if self._lan_bundle_sig != sig or not self._lan_bundle_bytes:
                zip_bytes, manifest = build_shareable_zip_bytes(root=self.root, include_models=False)
                self._lan_bundle_sig = sig
                self._lan_bundle_bytes = zip_bytes
                self._lan_bundle_manifest = manifest
            return self._lan_bundle_bytes, dict(self._lan_bundle_manifest)

    def get_lan_update_info(self) -> Dict[str, Any]:
        zip_bytes, manifest = self.get_lan_update_bundle()
        net = self.get_lan_network_info()
        return {
            "ok": True,
            "app": "GHWT_Factory",
            "version_hash": manifest.get("version_hash", ""),
            "full_hash": manifest.get("full_hash", ""),
            "requirements_hash": manifest.get("requirements_hash", ""),
            "constraints_hash": manifest.get("constraints_hash", ""),
            "file_count": manifest.get("file_count", 0),
            "total_bytes": manifest.get("total_bytes", 0),
            "zip_bytes": len(zip_bytes),
            "latest_mtime": manifest.get("latest_mtime", 0.0),
            "generated_at": manifest.get("generated_at", ""),
            "bind_host": net["bind_host"],
            "port": net["bind_port"],
            "lan_enabled": net["lan_enabled"],
            "lan_ips": net["lan_ips"],
            "lan_urls": net["lan_urls"],
            "bundle_url": "/api/lan_update/bundle.zip",
            "safety_note": (
                "Read-only code-only update bundle. Strictly excludes inbox/, work/, "
                "ready_to_edit/, exports/, .venv/, and .cache/ AI models."
            ),
        }

    def load_cfg(self) -> Dict[str, Any]:
        return load_config(self.config_path)

    def paths(self) -> Dict[str, Path]:
        return resolve_paths(self.load_cfg(), self.root)

    def _library_state_path(self) -> Path:
        return self.paths()["work"] / "library_state.json"

    def _load_library_state(self) -> Dict[str, Dict[str, Any]]:
        path = self._library_state_path()
        with self._state_lock:
            if not path.is_file():
                return {}
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                return raw if isinstance(raw, dict) else {}
            except (OSError, ValueError):
                return {}

    def _save_library_state(self, data: Dict[str, Dict[str, Any]]) -> None:
        path = self._library_state_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    def update_song_state(
        self,
        slug: str,
        ticked: Optional[bool] = None,
        pinned: Optional[bool] = None,
        notes: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._state_lock:
            path = self._library_state_path()
            state: Dict[str, Dict[str, Any]] = {}
            if path.is_file():
                try:
                    raw = json.loads(path.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        state = raw
                except (OSError, ValueError):
                    state = {}

            entry = dict(state.get(slug) or {})
            entry.setdefault("ticked", False)
            entry.setdefault("ticked_at", None)
            entry.setdefault("pinned", False)
            entry.setdefault("notes", "")

            if ticked is not None:
                entry["ticked"] = bool(ticked)
                entry["ticked_at"] = utc_now_iso() if bool(ticked) else None
            if pinned is not None:
                entry["pinned"] = bool(pinned)
            if notes is not None:
                entry["notes"] = str(notes)

            state[slug] = entry
            self._save_library_state(state)
            return dict(entry)

    def remove_song_state(self, slug: str) -> None:
        with self._state_lock:
            path = self._library_state_path()
            if not path.is_file():
                return
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return
            if isinstance(raw, dict) and slug in raw:
                raw.pop(slug, None)
                self._save_library_state(raw)

    def resolve_song_audio_context(self, slug: str) -> Dict[str, Any]:
        """Resolve audio_path, stems_dir, bpm, duration_sec for an existing song slug."""
        paths = self.paths()
        in_dir = paths["inbox"] / slug
        wk_dir = paths["work"] / slug
        rd_dir = paths["ready_to_edit"] / slug

        audio_path: Optional[Path] = None
        if in_dir.is_dir():
            for ext in AUDIO_EXTENSIONS:
                cand = in_dir / f"audio{ext}"
                if cand.is_file():
                    audio_path = cand
                    break
            if audio_path is None:
                for ch in sorted(in_dir.iterdir()):
                    if ch.is_file() and ch.suffix.lower() in AUDIO_EXTENSIONS:
                        audio_path = ch
                        break

        stems_cand = rd_dir / "stems"
        stems_dir: Optional[Path] = stems_cand if stems_cand.is_dir() else None

        bpm = 120.0
        duration_sec: Optional[float] = None
        tmeta_path = wk_dir / "tempo_meta.json"
        if tmeta_path.is_file():
            try:
                tm = json.loads(tmeta_path.read_text(encoding="utf-8"))
                if tm.get("global_bpm"):
                    bpm = float(tm["global_bpm"])
                if tm.get("duration_sec"):
                    duration_sec = float(tm["duration_sec"])
            except Exception:
                pass

        return {
            "audio_path": audio_path,
            "stems_dir": stems_dir,
            "bpm": bpm,
            "duration_sec": duration_sec,
        }

    def import_youtube_song(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Download YouTube audio, auto-fill metadata/year/lyrics/chords, and save to inbox/<slug>/."""
        url = str(payload.get("url") or "").strip()
        if not url:
            raise ValueError("Missing YouTube URL or query.")

        paths = self.paths()
        paths["inbox"].mkdir(parents=True, exist_ok=True)
        paths["work"].mkdir(parents=True, exist_ok=True)

        req_artist = str(payload.get("artist") or "").strip()
        req_title = str(payload.get("title") or "").strip()
        req_genre = str(payload.get("genre") or "").strip()
        req_lang = normalize_language(payload.get("language") or "auto")
        auto_lyrics = bool(payload.get("auto_lyrics", True))
        auto_chords = bool(payload.get("auto_chords", True))

        req_year: Optional[int] = None
        if payload.get("year") not in (None, ""):
            try:
                req_year = int(payload["year"])
            except (TypeError, ValueError):
                req_year = None

        warnings: List[str] = []
        tmp_dir = Path(tempfile.mkdtemp(prefix="ghwt_yt_", dir=str(paths["work"])))
        try:
            self.jobs.emit_log(f"YOUTUBE IMPORT: Downloading audio from {url}...", level="info")
            dl = download_youtube_audio(url, tmp_dir)
            warnings.extend(dl.get("warnings") or [])

            cand_artist = req_artist or str(dl.get("artist") or "").strip()
            cand_title = req_title or str(dl.get("title") or "").strip()
            duration_sec = dl.get("duration_sec")

            meta: Dict[str, Any] = {}
            try:
                meta = lookup_song_metadata(
                    artist=cand_artist,
                    title=cand_title,
                    duration_sec=duration_sec,
                )
                warnings.extend(meta.get("warnings") or [])
            except Exception as exc:
                warnings.append(f"Online metadata lookup failed: {exc}")

            final_artist = req_artist or str(meta.get("artist") or "").strip() or str(dl.get("artist") or "").strip() or "Unknown Artist"
            final_title = req_title or str(meta.get("title") or "").strip() or str(dl.get("title") or "").strip() or "Untitled"
            final_year = req_year or meta.get("year") or dl.get("year")
            if final_year is not None:
                try:
                    final_year = int(final_year)
                except (TypeError, ValueError):
                    final_year = None
            final_genre = req_genre or str(meta.get("genre") or "").strip() or "Alternative Rock"

            base_slug = sanitize_slug(make_clean_slug(final_artist, final_title))
            slug = base_slug
            suffix = 2
            while (paths["inbox"] / slug).exists():
                slug = f"{base_slug}_{suffix}"
                suffix += 1

            in_dir = paths["inbox"] / slug
            in_dir.mkdir(parents=True, exist_ok=True)

            src_audio = Path(str(dl["audio_path"]))
            audio_ext = src_audio.suffix.lower() or ".m4a"
            audio_dest = in_dir / f"audio{audio_ext}"
            shutil.move(str(src_audio), str(audio_dest))

            meta_yaml: Dict[str, Any] = {
                "artist": final_artist,
                "title": final_title,
                "genre": final_genre,
                "language": req_lang,
            }
            if final_year is not None:
                meta_yaml["year"] = final_year
            (in_dir / "meta.yaml").write_text(
                yaml.safe_dump(meta_yaml, allow_unicode=True, sort_keys=False),
                encoding="utf-8",
            )

            plain_lyrics = str(meta.get("plain_lyrics") or "").strip()
            if auto_lyrics and plain_lyrics:
                (in_dir / "lyrics.txt").write_text(plain_lyrics, encoding="utf-8")

            chords_res: Optional[Dict[str, Any]] = None
            if auto_chords:
                try:
                    chords_res = find_and_verify_chords(
                        final_artist,
                        final_title,
                        audio_path=audio_dest,
                    )
                    if chords_res and str(chords_res.get("chords_text") or "").strip():
                        (in_dir / "chords.txt").write_text(
                            str(chords_res["chords_text"]),
                            encoding="utf-8",
                        )
                    if chords_res:
                        warnings.extend(chords_res.get("warnings") or [])
                except Exception as exc:
                    warnings.append(f"Auto-chord lookup failed: {exc}")

            self.jobs.emit_log(
                f"YOUTUBE IMPORTED [{slug}]: {final_artist} - {final_title}"
                + (f" ({final_year})" if final_year else ""),
                level="ok",
            )
            return {
                "ok": True,
                "slug": slug,
                "song": self.get_song_summary(slug),
                "metadata": meta,
                "chords_result": chords_res,
                "warnings": warnings,
            }
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def list_songs(self) -> List[Dict[str, Any]]:
        paths = self.paths()
        slugs = set()
        for key in ("inbox", "work", "ready_to_edit"):
            d = paths[key]
            if d.exists():
                for child in d.iterdir():
                    if child.is_dir() and not child.name.startswith("."):
                        slugs.add(child.name)

        songs: List[Dict[str, Any]] = []
        for slug in sorted(slugs):
            songs.append(self.get_song_summary(slug))
        return songs

    def duplicate_song(
        self,
        source_slug: str,
        *,
        new_title: Optional[str] = None,
        new_slug: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Create an independent copy of `source_slug` across inbox/, work/, and ready_to_edit/."""
        paths = self.paths()
        src_dirs = {k: paths[k] / source_slug for k in ("inbox", "work", "ready_to_edit")}
        if not any(d.exists() for d in src_dirs.values()):
            raise FileNotFoundError(f"Song not found: {source_slug}")

        src_summary = self.get_song_summary(source_slug)
        orig_title = str(src_summary.get("title") or source_slug).strip()
        final_title = str(new_title or "").strip() or f"{orig_title} (Copy)"

        if new_slug and str(new_slug).strip():
            target_slug = sanitize_slug(str(new_slug).strip())
            if any((paths[k] / target_slug).exists() for k in ("inbox", "work", "ready_to_edit")):
                raise FileExistsError(f"Target song slug already exists: {target_slug}")
        else:
            base_slug = sanitize_slug(f"{source_slug}_copy")
            target_slug = base_slug
            idx = 2
            while any((paths[k] / target_slug).exists() for k in ("inbox", "work", "ready_to_edit")):
                target_slug = f"{base_slug}{idx}"
                idx += 1

        def _ignore_ephemeral(_dir: str, names: List[str]) -> Set[str]:
            ignored: Set[str] = set()
            for name in names:
                if name in ("notes_mid_backups", "ghwt_stage", "GHWT_MOD", "CLONE_HERO", ".repair") or name.startswith("backup_before_"):
                    ignored.add(name)
            return ignored

        copied_dirs: List[str] = []
        for key in ("inbox", "work", "ready_to_edit"):
            s_dir = src_dirs[key]
            if not s_dir.is_dir():
                continue
            d_dir = paths[key] / target_slug
            shutil.copytree(s_dir, d_dir, ignore=_ignore_ephemeral, copy_function=shutil.copy2)
            copied_dirs.append(f"{key}/{target_slug}")

        def _rewrite_path_str(val: Any) -> Any:
            if not isinstance(val, str) or not val:
                return val
            out = val
            for key in ("inbox", "work", "ready_to_edit"):
                s_res = str((paths[key] / source_slug).resolve())
                d_res = str((paths[key] / target_slug).resolve())
                out = out.replace(s_res, d_res)
                out = out.replace(s_res.replace("\\", "/"), d_res.replace("\\", "/"))
            out = out.replace(f"/{source_slug}.rpp", f"/{target_slug}.rpp")
            out = out.replace(f"\\{source_slug}.rpp", f"\\{target_slug}.rpp")
            return out

        # 1. Update inbox/<target_slug>/meta.yaml with new title
        in_dir = paths["inbox"] / target_slug
        if in_dir.is_dir():
            meta_p = in_dir / "meta.yaml"
            meta_data: Dict[str, Any] = {}
            if meta_p.is_file():
                try:
                    loaded = yaml.safe_load(meta_p.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        meta_data = loaded
                except Exception:
                    pass
            meta_data["title"] = final_title
            if "artist" not in meta_data and src_summary.get("artist"):
                meta_data["artist"] = src_summary["artist"]
            meta_p.write_text(yaml.safe_dump(meta_data, allow_unicode=True, sort_keys=False), encoding="utf-8")

        # 2. Update work/<target_slug>/blueprint.json
        wk_dir = paths["work"] / target_slug
        bp_p = wk_dir / "blueprint.json"
        if bp_p.is_file():
            try:
                bp_data = json.loads(bp_p.read_text(encoding="utf-8"))
                if isinstance(bp_data, dict) and isinstance(bp_data.get("meta"), dict):
                    bp_data["meta"]["slug"] = target_slug
                    bp_data["meta"]["title"] = final_title
                    for pk in ("source_audio", "instruments_midi_path"):
                        if bp_data["meta"].get(pk):
                            bp_data["meta"][pk] = _rewrite_path_str(bp_data["meta"][pk])
                    bp_p.write_text(json.dumps(bp_data, indent=2, ensure_ascii=False), encoding="utf-8")
            except Exception:
                pass

        # 3. Update work/<target_slug>/manifest.json (slug + artifact paths)
        mf_p = wk_dir / "manifest.json"
        if mf_p.is_file():
            try:
                mf_data = json.loads(mf_p.read_text(encoding="utf-8"))
                if isinstance(mf_data, dict):
                    mf_data["slug"] = target_slug
                    stages = mf_data.get("stages")
                    if isinstance(stages, dict):
                        for rec in stages.values():
                            if isinstance(rec, dict) and isinstance(rec.get("artifacts"), dict):
                                rec["artifacts"] = {ak: _rewrite_path_str(av) for ak, av in rec["artifacts"].items()}
                    mf_p.write_text(json.dumps(mf_data, indent=2, ensure_ascii=False), encoding="utf-8")
            except Exception:
                pass

        # 4. Refresh ready_to_edit/<target_slug>/<target_slug>.rpp & song.ini
        rd_dir = paths["ready_to_edit"] / target_slug
        if rd_dir.is_dir():
            old_rpp = rd_dir / f"{source_slug}.rpp"
            new_rpp = rd_dir / f"{target_slug}.rpp"
            if old_rpp.is_file():
                if new_rpp.exists():
                    old_rpp.unlink()
                else:
                    old_rpp.rename(new_rpp)
            if bp_p.is_file() and (wk_dir / "tempo_meta.json").is_file() and (rd_dir / "notes.mid").is_file():
                try:
                    reaper_mod = importlib.import_module("scripts.05_build_reaper")
                    reaper_mod.run_build_reaper(target_slug, config_path=self.config_path)
                except Exception:
                    pass

        return {
            "ok": True,
            "source_slug": source_slug,
            "slug": target_slug,
            "title": final_title,
            "copied": copied_dirs,
            "song": self.get_song_summary(target_slug),
        }

    def get_song_summary(self, slug: str) -> Dict[str, Any]:
        paths = self.paths()
        in_dir = paths["inbox"] / slug
        wk_dir = paths["work"] / slug
        rd_dir = paths["ready_to_edit"] / slug

        audio_name = None
        if in_dir.exists():
            for ext in AUDIO_EXTENSIONS:
                if (in_dir / f"audio{ext}").exists():
                    audio_name = f"audio{ext}"
                    break
            if audio_name is None:
                for ch in sorted(in_dir.iterdir()):
                    if ch.is_file() and ch.suffix.lower() in AUDIO_EXTENSIONS:
                        audio_name = ch.name
                        break

        stages: Dict[str, str] = {s: "pending" for s in STAGE_ORDER}
        done_count = 0
        if (wk_dir / "manifest.json").exists():
            try:
                mf = load_manifest(paths["work"], slug)
                for s in STAGE_ORDER:
                    rec = mf.stages.get(s)
                    if rec:
                        stages[s] = rec.status
                        if is_stage_done(mf, s, verify_artifacts=True):
                            done_count += 1
            except Exception:
                pass

        artist = "Unknown Artist"
        title = slug.replace("_", " ").title()
        year: Optional[int] = None
        genre = ""
        key_sig = None
        language = "auto"
        guitar_source = "auto"
        if (wk_dir / "blueprint.json").exists():
            try:
                bp = json.loads((wk_dir / "blueprint.json").read_text(encoding="utf-8"))
                bp_meta = bp.get("meta", {}) or {}
                artist = bp_meta.get("artist", artist)
                title = bp_meta.get("title", title)
                year = bp_meta.get("year", year)
                genre = bp_meta.get("genre", genre) or genre
                key_sig = bp.get("key")
                language = bp_meta.get("language", language)
                guitar_source = bp_meta.get("guitar_source", guitar_source)
            except Exception:
                pass
        if (in_dir / "meta.yaml").exists():
            try:
                m_obj = yaml.safe_load((in_dir / "meta.yaml").read_text(encoding="utf-8")) or {}
                if isinstance(m_obj, dict):
                    if not (wk_dir / "blueprint.json").exists():
                        artist = m_obj.get("artist") or artist
                        title = m_obj.get("title") or title
                        language = m_obj.get("language") or language
                        guitar_source = m_obj.get("guitar_source") or guitar_source
                    if year is None and m_obj.get("year") is not None:
                        year = m_obj.get("year")
                    if not genre and m_obj.get("genre"):
                        genre = str(m_obj.get("genre"))
            except Exception:
                pass
        if (wk_dir / "vocals_qa.json").exists():
            try:
                vqa = json.loads((wk_dir / "vocals_qa.json").read_text(encoding="utf-8"))
                if vqa.get("language"):
                    language = vqa["language"]
            except Exception:
                pass

        bpm = None
        duration_sec = None
        if (wk_dir / "tempo_meta.json").exists():
            try:
                tm = json.loads((wk_dir / "tempo_meta.json").read_text(encoding="utf-8"))
                bpm = tm.get("global_bpm")
                duration_sec = tm.get("duration_sec")
            except Exception:
                pass

        qa_valid = None
        qa_errors = 0
        qa_warnings = 0
        if (wk_dir / "qa_report.json").exists():
            try:
                qa = json.loads((wk_dir / "qa_report.json").read_text(encoding="utf-8"))
                qa_valid = qa.get("valid")
                qa_errors = qa.get("error_count", 0)
                qa_warnings = qa.get("warning_count", 0)
            except Exception:
                pass

        # When the chart last changed, and whether each playable build was made from that chart
        def _mtime(p: Path) -> Optional[float]:
            return p.stat().st_mtime if p.is_file() else None

        chart_time = _mtime(rd_dir / "notes.mid")
        exports_found = find_song_exports(paths, slug, artist=artist, title=title)
        builds: Dict[str, Any] = {}
        for build_name in ("ghwt", "clone_hero"):
            exp = exports_found.get(build_name) or {}
            made = exp.get("updated")
            builds[build_name] = {
                "updated": made,
                "outdated": bool(made and chart_time and chart_time > made + 2.0),
                "dir": exp.get("dir", ""),
                "name": exp.get("name", ""),
            }

        source_info: Dict[str, Any] = {}
        try:
            source_info = json.loads((wk_dir / "guitar_source.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        wanted = guitar_source
        if wanted == "auto":
            wanted = (load_config(self.config_path).get("instruments") or {}).get("guitar_source", "auto")
        used_source = source_info.get("used")
        source_info["setting_changed"] = bool(
            used_source and used_source != "external_midi" and source_info.get("requested") != wanted
        )

        report = load_quality(paths["work"], slug)
        quality = {
            "state": quality_state(paths, slug),
            "checked_at": report.get("checked_at"),
            "note": report.get("note", ""),
            "scores": {k: v.get("score") for k, v in (report.get("parts") or {}).items()},
            **(report.get("summary") or {}),
        }

        stems_dir = rd_dir / "stems"
        stems = (
            [p.name for p in sorted(stems_dir.glob("*.wav"))]
            if stems_dir.exists()
            else []
        )

        lib_entry = self._load_library_state().get(slug) or {}
        ticked = bool(lib_entry.get("ticked", False))
        ticked_at = lib_entry.get("ticked_at") if ticked else None
        pinned = bool(lib_entry.get("pinned", False))
        user_notes = str(lib_entry.get("notes") or "")

        has_notes_mid = (rd_dir / "notes.mid").exists()
        summary: Dict[str, Any] = {
            "slug": slug,
            "artist": artist,
            "title": title,
            "year": year,
            "genre": genre,
            "language": language,
            "guitar_source": guitar_source,
            "guitar_source_info": source_info,
            "chart_updated": chart_time,
            "builds": builds,
            "quality": quality,
            "key": key_sig,
            "bpm": bpm,
            "duration_sec": duration_sec,
            "in_inbox": in_dir.exists(),
            "audio_file": audio_name,
            "has_lyrics": (in_dir / "lyrics.txt").exists(),
            "has_chords": (in_dir / "chords.txt").exists(),
            "has_instruments_mid": (in_dir / "instruments.mid").exists(),
            "has_rpp": (rd_dir / f"{slug}.rpp").exists(),
            "has_notes_mid": has_notes_mid,
            "stems": stems,
            "stages": stages,
            "done_count": done_count,
            "total_stages": len(STAGE_ORDER),
            "qa_valid": qa_valid,
            "qa_errors": qa_errors,
            "qa_warnings": qa_warnings,
            "ticked": ticked,
            "ticked_at": ticked_at,
            "pinned": pinned,
            "user_notes": user_notes,
        }

        diagnostics = diagnose_song_issues(slug, paths, summary)
        diagnostic_count = sum(1 for d in diagnostics if d.get("severity") in ("error", "warning"))
        summary["diagnostics"] = diagnostics
        summary["diagnostic_count"] = diagnostic_count

        existing_builds = [b for b in builds.values() if b.get("updated") is not None]
        if ticked:
            category = "ticked"
        elif qa_valid is False or diagnostic_count > 0:
            category = "needs_attention"
        elif has_notes_mid and existing_builds and not any(b.get("outdated") for b in existing_builds):
            category = "exported"
        elif has_notes_mid:
            category = "ready_to_export"
        else:
            category = "active"
        summary["category"] = category

        return summary

    def get_song_detail(self, slug: str) -> Dict[str, Any]:
        paths = self.paths()
        wk_dir = paths["work"] / slug
        rd_dir = paths["ready_to_edit"] / slug
        summary = self.get_song_summary(slug)

        def _read_json(p: Path) -> Optional[Any]:
            if p.exists():
                try:
                    return json.loads(p.read_text(encoding="utf-8"))
                except Exception:
                    return None
            return None

        review_md = (
            (rd_dir / "review_notes.md").read_text(encoding="utf-8")
            if (rd_dir / "review_notes.md").exists()
            else ""
        )

        return {
            **summary,
            "manifest": _read_json(wk_dir / "manifest.json"),
            "blueprint": _read_json(wk_dir / "blueprint.json"),
            "tempo_meta": _read_json(wk_dir / "tempo_meta.json"),
            "vocals_qa": _read_json(wk_dir / "vocals_qa.json"),
            "qa_report": _read_json(wk_dir / "qa_report.json"),
            "review_notes_md": review_md,
            "ready_dir": str(rd_dir.resolve()),
        }


def make_handler(app: GHWTAppState):
    class GHWTHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            # Suppress noisy per-request stderr spam
            pass

        def _send_cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, HEAD, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def _is_ideas_request_authorized(self) -> Tuple[bool, str]:
            """Restrict /api/ideas/* strictly to loopback clients and same-machine browser origins."""
            client_ip = str(self.client_address[0] if self.client_address else "")
            if client_ip not in ("127.0.0.1", "::1", "::ffff:127.0.0.1"):
                return False, "Ideas sync API is restricted to localhost (127.0.0.1) for security."
            origin = (self.headers.get("Origin") or "").strip()
            if origin:
                try:
                    parsed_orig = urlparse(origin)
                    if parsed_orig.scheme not in ("http", "https") or (parsed_orig.hostname or "").lower() not in (
                        "127.0.0.1",
                        "localhost",
                        "::1",
                    ):
                        return False, "Cross-origin access to /api/ideas/* is blocked."
                except Exception:
                    return False, "Invalid Origin header."
            return True, ""

        def _send_json(self, data: Any, status: int = 200, *, private_local_only: bool = False) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.close_connection = True
            self.send_response(status)
            if not private_local_only:
                self._send_cors_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> Dict[str, Any]:
            te = (self.headers.get("Transfer-Encoding") or "").lower()
            if "chunked" in te:
                chunks = bytearray()
                while True:
                    line = self.rfile.readline(65536).strip()
                    if not line:
                        break
                    chunk_size = int(line.split(b";", 1)[0], 16)
                    if chunk_size == 0:
                        self.rfile.readline(65536)
                        break
                    chunks.extend(self.rfile.read(chunk_size))
                    self.rfile.readline(65536)
                return json.loads(chunks.decode("utf-8")) if chunks else {}

            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            body = self.rfile.read(length)
            return json.loads(body.decode("utf-8")) if body else {}

        def do_OPTIONS(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            self.close_connection = True
            if path.startswith("/api/ideas"):
                self.send_response(HTTPStatus.FORBIDDEN)
                self.send_header("Content-Length", "0")
                self.send_header("Connection", "close")
                self.end_headers()
                return
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors_headers()
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()

        def do_HEAD(self) -> None:
            self.close_connection = True
            self.send_response(HTTPStatus.OK)
            self._send_cors_headers()
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()

        def _serve_file(self, file_path: Path, support_range: bool = False) -> None:
            if not file_path.exists() or not file_path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "File not found")
                return

            ctype, _ = mimetypes.guess_type(str(file_path))
            if not ctype:
                ctype = "application/octet-stream"
            size = file_path.stat().st_size

            range_hdr = self.headers.get("Range") if support_range else None
            if range_hdr and range_hdr.startswith("bytes="):
                m = re.match(r"bytes=(\d*)-(\d*)", range_hdr)
                if m:
                    start = int(m.group(1)) if m.group(1) else 0
                    end = int(m.group(2)) if m.group(2) else size - 1
                    end = min(end, size - 1)
                    if start > end or start >= size:
                        self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                        self.send_header("Content-Range", f"bytes */{size}")
                        self.end_headers()
                        return
                    chunk_len = end - start + 1
                    self.send_response(HTTPStatus.PARTIAL_CONTENT)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                    self.send_header("Content-Length", str(chunk_len))
                    self.end_headers()
                    with file_path.open("rb") as f:
                        f.seek(start)
                        remaining = chunk_len
                        while remaining > 0:
                            buf = f.read(min(65536, remaining))
                            if not buf:
                                break
                            self.wfile.write(buf)
                            remaining -= len(buf)
                    return

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(size))
            if support_range:
                self.send_header("Accept-Ranges", "bytes")
            else:
                self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            with file_path.open("rb") as f:
                shutil.copyfileobj(f, self.wfile)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)

            if path == "/api/status":
                cfg = app.load_cfg()
                net = app.get_lan_network_info()
                self._send_json(
                    {
                        "python": sys.version.split()[0],
                        "ffmpeg": bool(app.ffmpeg_path),
                        "cuda": app.cuda_info,
                        "cache_dir": app.env_vars.get("HF_HOME"),
                        "job": app.jobs.get_state(),
                        "queue": app.jobs.get_queue_snapshot(),
                        "config": cfg,
                        "server_code_mtime": app.server_code_mtime,
                        "bind_host": net["bind_host"],
                        "bind_port": net["bind_port"],
                        "lan_enabled": net["lan_enabled"],
                        "lan_ips": net["lan_ips"],
                        "lan_urls": net["lan_urls"],
                    }
                )
                return

            if path == "/api/lan_update/info":
                self._send_json(app.get_lan_update_info())
                return

            if path == "/api/github_update/check":
                query = parse_qs(parsed.query)
                repo = (query.get("repo") or [DEFAULT_GITHUB_REPO])[0].strip() or DEFAULT_GITHUB_REPO
                branch = (query.get("branch") or [DEFAULT_GITHUB_BRANCH])[0].strip() or DEFAULT_GITHUB_BRANCH
                try:
                    info = check_github_update(app_root=app.root, repo=repo, branch=branch)
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc), "repo": repo, "branch": branch}, status=502)
                    return
                self._send_json(info)
                return

            if path == "/api/lan_update/bundle.zip":
                zip_bytes, manifest = app.get_lan_update_bundle()
                ver = str(manifest.get("version_hash") or "latest")
                self.close_connection = True
                self.send_response(HTTPStatus.OK)
                self._send_cors_headers()
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Disposition", f'attachment; filename="GHWT_Factory_Update_{ver}.zip"')
                self.send_header("X-GHWT-Version-Hash", ver)
                self.send_header("Content-Length", str(len(zip_bytes)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(zip_bytes)
                return

            if path == "/api/ideas" or path == "/api/ideas/config":
                ok_auth, auth_err = self._is_ideas_request_authorized()
                if not ok_auth:
                    self._send_json({"ok": False, "error": auth_err}, status=403, private_local_only=True)
                    return
                sync_info = get_public_sync_status(app.root)
                if path == "/api/ideas/config":
                    self._send_json({"ok": True, "sync": sync_info}, private_local_only=True)
                    return
                items = load_ideas(app.root)
                self._send_json({"ok": True, "items": items, "sync": sync_info}, private_local_only=True)
                return

            if path == "/api/queue":
                self._send_json(app.jobs.get_queue_snapshot())
                return

            if path == "/api/songs":
                self._send_json({"songs": app.list_songs()})
                return

            if path.startswith("/api/songs/"):
                slug = path[len("/api/songs/") :].strip("/")
                if not _SAFE_SLUG_RE.match(slug):
                    self._send_json({"error": "Invalid song slug"}, status=400)
                    return
                self._send_json(app.get_song_detail(slug))
                return

            if path == "/api/config":
                self._send_json(app.load_cfg())
                return

            if path == "/api/logs":
                self._send_json({"logs": app.jobs.get_logs(), "job": app.jobs.get_state()})
                return

            if path == "/api/logs/stream":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                q = app.jobs.subscribe()
                try:
                    # Send recent backlog first
                    for item in app.jobs.get_logs()[-60:]:
                        msg = f"data: {json.dumps(item, ensure_ascii=False)}\n\n".encode("utf-8")
                        self.wfile.write(msg)
                    self.wfile.flush()
                    while True:
                        try:
                            item = q.get(timeout=12.0)
                            msg = f"data: {json.dumps(item, ensure_ascii=False)}\n\n".encode("utf-8")
                            self.wfile.write(msg)
                            self.wfile.flush()
                        except queue.Empty:
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    app.jobs.unsubscribe(q)
                return

            if path.startswith("/api/inbox/") and path.endswith("/texts"):
                slug = path[len("/api/inbox/") : -len("/texts")].strip("/")
                if not _SAFE_SLUG_RE.match(slug):
                    self._send_json({"error": "Invalid slug"}, status=400)
                    return
                in_dir = app.paths()["inbox"] / slug
                meta_obj: Dict[str, Any] = {}
                if (in_dir / "meta.yaml").exists():
                    try:
                        meta_obj = yaml.safe_load((in_dir / "meta.yaml").read_text(encoding="utf-8")) or {}
                    except Exception:
                        meta_obj = {}
                lyrics_txt = (in_dir / "lyrics.txt").read_text(encoding="utf-8") if (in_dir / "lyrics.txt").exists() else ""
                lyrics_source = "user" if lyrics_txt.strip() else "none"
                if not lyrics_txt.strip():
                    auto_lyr = app.paths()["work"] / slug / "transcribed_lyrics.txt"
                    if auto_lyr.exists():
                        lyrics_txt = auto_lyr.read_text(encoding="utf-8")
                        if lyrics_txt.strip():
                            lyrics_source = "auto_transcribed"
                chords_txt = (in_dir / "chords.txt").read_text(encoding="utf-8") if (in_dir / "chords.txt").exists() else ""
                self._send_json(
                    {
                        "slug": slug,
                        "artist": meta_obj.get("artist", ""),
                        "title": meta_obj.get("title", ""),
                        "year": meta_obj.get("year", ""),
                        "genre": meta_obj.get("genre", "Alternative Rock"),
                        "language": normalize_language(meta_obj.get("language")),
                        "guitar_source": meta_obj.get("guitar_source", "auto"),
                        "lyrics": lyrics_txt,
                        "lyrics_source": lyrics_source,
                        "chords": chords_txt,
                    }
                )
                return

            if path.startswith("/api/chart/"):
                slug = path[len("/api/chart/") :].strip("/")
                if not _SAFE_SLUG_RE.match(slug):
                    self._send_json({"error": "Invalid slug"}, status=400)
                    return
                paths = app.paths()
                midi_path = paths["ready_to_edit"] / slug / "notes.mid"
                if not midi_path.exists():
                    self._send_json({"error": f"notes.mid not found for '{slug}'. Convert the song first."}, status=404)
                    return
                try:
                    chart_data = extract_chart_for_preview(midi_path)
                    backup_count = len(list_midi_backups(slug, paths))
                    try:
                        timing_info = get_song_timing(slug, config_path=app.config_path)
                    except Exception:
                        timing_info = None
                    self._send_json(
                        {
                            "ok": True,
                            "slug": slug,
                            "backup_count": backup_count,
                            "chart_updated": midi_path.stat().st_mtime,
                            "timing": timing_info,
                            **chart_data,
                        }
                    )
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=500)
                return

            if path.startswith("/api/waveform/"):
                slug = path[len("/api/waveform/") :].strip("/")
                if not _SAFE_SLUG_RE.match(slug):
                    self._send_json({"error": "Invalid slug"}, status=400)
                    return
                query = parse_qs(parsed.query)
                stem = str((query.get("stem") or ["guitar"])[0]).strip().lower()
                if stem not in _VALID_WAVEFORM_STEMS:
                    self._send_json({"error": f"Unsupported stem '{stem}'"}, status=400)
                    return
                try:
                    hz = int((query.get("hz") or ["50"])[0])
                except (TypeError, ValueError):
                    hz = 50
                stems_dir = app.paths()["ready_to_edit"] / slug / "stems"
                wav_path = stems_dir / f"{stem}.wav"
                if not wav_path.is_file():
                    # Fall back to full song mix if requested stem doesn't exist
                    fallback = stems_dir / "song.wav"
                    if fallback.is_file():
                        wav_path = fallback
                        stem = "song"
                    else:
                        self._send_json({"ok": False, "error": f"Stem '{stem}.wav' not found for '{slug}'."}, status=404)
                        return
                try:
                    env = compute_waveform_envelope(wav_path, hz=hz)
                    self._send_json({"ok": True, "slug": slug, "stem": stem, **env})
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=500)
                return

            if path.startswith("/api/files/"):
                slug = path[len("/api/files/") :].strip("/")
                if not _SAFE_SLUG_RE.match(slug):
                    self._send_json({"error": "Invalid slug"}, status=400)
                    return
                paths = app.paths()
                rd_dir = paths["ready_to_edit"] / slug
                files_out: List[Dict[str, Any]] = []
                exports_found = find_song_exports(paths, slug)
                ghwt_mod_dir = str((exports_found.get("ghwt") or {}).get("dir") or "")
                ghwt_checksum = str((exports_found.get("ghwt") or {}).get("name") or "")
                ghwt_updated = (exports_found.get("ghwt") or {}).get("updated")
                clone_hero_dir = str((exports_found.get("clone_hero") or {}).get("dir") or "")
                clone_hero_folder = str((exports_found.get("clone_hero") or {}).get("name") or "")
                clone_hero_updated = (exports_found.get("clone_hero") or {}).get("updated")
                if rd_dir.exists():
                    for f in sorted(rd_dir.rglob("*")):
                        if f.is_file():
                            rel_p = f.relative_to(rd_dir).as_posix()
                            files_out.append(
                                {
                                    "name": rel_p,
                                    "size_bytes": f.stat().st_size,
                                    "download_url": f"/api/download/{slug}/{rel_p}",
                                }
                            )
                self._send_json(
                    {
                        "slug": slug,
                        "folder": str(rd_dir.resolve()),
                        "exports_dir": str(paths["exports"].resolve()),
                        "ghwt_mod_dir": ghwt_mod_dir,
                        "ghwt_checksum": ghwt_checksum,
                        "ghwt_updated": ghwt_updated,
                        "clone_hero_dir": clone_hero_dir,
                        "clone_hero_folder": clone_hero_folder,
                        "clone_hero_updated": clone_hero_updated,
                        "files": files_out,
                    }
                )
                return

            if path.startswith("/api/download/"):
                rest = path[len("/api/download/") :].strip("/")
                if "/" not in rest or ".." in rest:
                    self._send_json({"error": "Invalid download path"}, status=400)
                    return
                slug, rel_p = rest.split("/", 1)
                if not _SAFE_SLUG_RE.match(slug):
                    self._send_json({"error": "Invalid slug"}, status=400)
                    return
                rd_dir = (app.paths()["ready_to_edit"] / slug).resolve()
                target_file = (rd_dir / rel_p).resolve()
                if not str(target_file).startswith(str(rd_dir)) or not target_file.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND, "File not found")
                    return
                ctype, _ = mimetypes.guess_type(str(target_file))
                size = target_file.stat().st_size
                self.close_connection = True
                self.send_response(HTTPStatus.OK)
                self._send_cors_headers()
                self.send_header("Content-Type", ctype or "application/octet-stream")
                self.send_header("Content-Disposition", f'attachment; filename="{target_file.name}"')
                self.send_header("Content-Length", str(size))
                self.send_header("Connection", "close")
                self.end_headers()
                with target_file.open("rb") as f:
                    shutil.copyfileobj(f, self.wfile)
                return

            if path.startswith("/api/stems/"):
                parts = path[len("/api/stems/") :].strip("/").split("/")
                if len(parts) != 2:
                    self._send_json({"error": "Invalid stem path"}, status=400)
                    return
                slug, fname = parts
                if not _SAFE_SLUG_RE.match(slug) or not re.match(r"^[a-z0-9_]+\.wav$", fname):
                    self._send_json({"error": "Invalid stem request"}, status=400)
                    return
                wav_path = app.paths()["ready_to_edit"] / slug / "stems" / fname
                self._serve_file(wav_path, support_range=True)
                return

            # Static GUI files
            rel = "index.html" if path in ("/", "") else path.lstrip("/")
            if ".." in rel:
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            static_file = (GUI_DIR / rel).resolve()
            if not str(static_file).startswith(str(GUI_DIR.resolve())):
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            self._serve_file(static_file, support_range=False)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            query = parse_qs(parsed.query)

            if path == "/api/queue/add":
                payload = self._read_json_body()
                if "items" in payload and isinstance(payload["items"], list):
                    raw_items = payload["items"]
                elif isinstance(payload, dict) and payload.get("type"):
                    raw_items = [payload]
                else:
                    self._send_json(
                        {"ok": False, "error": "Expected 'items' list or a job dict with 'type'."},
                        status=400,
                    )
                    return
                try:
                    added = app.jobs.enqueue(raw_items, app)
                except ValueError as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=400)
                    return
                self._send_json({"ok": True, "added": added, "queue": app.jobs.get_queue_snapshot()})
                return

            if path == "/api/queue/remove":
                payload = self._read_json_body()
                job_id = str(payload.get("id") or "").strip()
                if not job_id:
                    self._send_json({"ok": False, "error": "Missing job 'id'."}, status=400)
                    return
                removed = app.jobs.remove_pending(job_id)
                self._send_json({"ok": removed, "removed": removed, "queue": app.jobs.get_queue_snapshot()})
                return

            if path == "/api/queue/reorder":
                payload = self._read_json_body()
                job_id = str(payload.get("id") or "").strip()
                direction = str(payload.get("direction") or "").strip().lower()
                if not job_id or direction not in ("up", "down"):
                    self._send_json(
                        {"ok": False, "error": "Expected 'id' and direction ('up' or 'down')."},
                        status=400,
                    )
                    return
                moved = app.jobs.reorder_pending(job_id, direction)
                self._send_json({"ok": moved, "moved": moved, "queue": app.jobs.get_queue_snapshot()})
                return

            if path == "/api/queue/clear":
                cleared = app.jobs.clear_pending()
                self._send_json({"ok": True, "cleared": cleared, "queue": app.jobs.get_queue_snapshot()})
                return

            if path == "/api/songs/bulk_state":
                payload = self._read_json_body()
                slugs = payload.get("slugs")
                if not isinstance(slugs, list):
                    self._send_json({"ok": False, "error": "Expected 'slugs' list."}, status=400)
                    return
                ticked = payload.get("ticked") if "ticked" in payload else None
                pinned = payload.get("pinned") if "pinned" in payload else None
                updated = 0
                for raw_slug in slugs:
                    s = str(raw_slug or "").strip()
                    if s and _SAFE_SLUG_RE.match(s):
                        app.update_song_state(s, ticked=ticked, pinned=pinned)
                        updated += 1
                self._send_json({"ok": True, "updated": updated})
                return

            if path.startswith("/api/songs/") and path.endswith("/state"):
                slug = path[len("/api/songs/") : -len("/state")].strip("/")
                if not _SAFE_SLUG_RE.match(slug):
                    self._send_json({"error": "Invalid slug"}, status=400)
                    return
                payload = self._read_json_body()
                ticked = payload.get("ticked") if "ticked" in payload else None
                pinned = payload.get("pinned") if "pinned" in payload else None
                notes = payload.get("notes") if "notes" in payload else None
                app.update_song_state(slug, ticked=ticked, pinned=pinned, notes=notes)
                self._send_json({"ok": True, "slug": slug, "song": app.get_song_summary(slug)})
                return

            if path == "/api/input/search":
                payload = self._read_json_body()
                q = str(payload.get("query") or "").strip()
                if not q:
                    self._send_json({"ok": False, "error": "Missing search query."}, status=400)
                    return
                try:
                    limit = max(1, min(15, int(payload.get("limit") or 5)))
                except (TypeError, ValueError):
                    limit = 5

                yt_res: List[Dict[str, Any]] = []
                meta_res: Dict[str, Any] = {}
                combined_warnings: List[str] = []

                with ThreadPoolExecutor(max_workers=2) as pool:
                    fut_yt = pool.submit(search_youtube, q, limit)
                    fut_meta = pool.submit(lookup_song_metadata, query=q)
                    try:
                        yt_res = fut_yt.result() or []
                    except Exception as exc:
                        combined_warnings.append(f"YouTube search failed: {exc}")
                    try:
                        meta_res = fut_meta.result() or {}
                    except Exception as exc:
                        combined_warnings.append(f"Metadata lookup failed: {exc}")

                if isinstance(meta_res, dict):
                    combined_warnings.extend(meta_res.get("warnings") or [])

                self._send_json(
                    {
                        "ok": True,
                        "is_url": is_youtube_url(q),
                        "youtube_results": yt_res,
                        "metadata": meta_res,
                        "warnings": combined_warnings,
                    }
                )
                return

            if path == "/api/github_update/apply":
                job = app.jobs.get_state()
                if job.get("running"):
                    self._send_json(
                        {"ok": False, "error": "Cannot apply an app update while a pipeline job is currently running."},
                        status=409,
                    )
                    return
                payload = self._read_json_body()
                repo = str(payload.get("repo") or DEFAULT_GITHUB_REPO).strip() or DEFAULT_GITHUB_REPO
                branch = str(payload.get("branch") or DEFAULT_GITHUB_BRANCH).strip() or DEFAULT_GITHUB_BRANCH
                force = bool(payload.get("force", False))
                skip_pip = bool(payload.get("skip_pip", False))
                try:
                    res = update_from_github(
                        app_root=app.root,
                        repo=repo,
                        branch=branch,
                        force=force,
                        skip_pip=skip_pip,
                    )
                except Exception as exc:
                    app.jobs.emit_log(f"GITHUB UPDATE ERROR [{repo}@{branch}]: {exc}", level="err")
                    self._send_json({"ok": False, "error": str(exc)}, status=502)
                    return

                if res.get("already_up_to_date"):
                    app.jobs.emit_log(
                        f"GITHUB UPDATE: Already up to date ({res.get('repo')}@{res.get('branch')} #{res.get('remote_short_sha')}).",
                        level="ok",
                    )
                else:
                    app.jobs.emit_log(
                        f"GITHUB UPDATE APPLIED ({res.get('repo')}#{res.get('remote_short_sha')}): "
                        f"{len(res.get('updated_files', []))} updated, {len(res.get('added_files', []))} added. Restart app to reload!",
                        level="ok",
                    )
                res["restart_required"] = not bool(res.get("already_up_to_date"))
                self._send_json(res)
                return

            if path.startswith("/api/ideas"):
                ok_auth, auth_err = self._is_ideas_request_authorized()
                if not ok_auth:
                    self._send_json({"ok": False, "error": auth_err}, status=403, private_local_only=True)
                    return
                payload = self._read_json_body()

                if path == "/api/ideas":
                    try:
                        res = add_idea(
                            title=str(payload.get("title") or ""),
                            body=str(payload.get("body") or ""),
                            category=str(payload.get("category") or "feature"),
                            priority=str(payload.get("priority") or "normal"),
                            author=str(payload.get("author") or ""),
                            song_slug=str(payload.get("song_slug") or ""),
                            active_tab=str(payload.get("active_tab") or ""),
                            time_sec=payload.get("time_sec"),
                            auto_sync=bool(payload.get("auto_sync", True)),
                            app_root=app.root,
                            http_fn=app.ideas_http_fn,
                        )
                        res["items"] = load_ideas(app.root)
                        self._send_json(res, private_local_only=True)
                    except ValueError as exc:
                        self._send_json({"ok": False, "error": str(exc)}, status=400, private_local_only=True)
                    except Exception as exc:
                        self._send_json({"ok": False, "error": str(exc)}, status=500, private_local_only=True)
                    return

                if path == "/api/ideas/sync":
                    try:
                        if bool(payload.get("push_local_only", False)):
                            res = push_local_only_ideas(app_root=app.root, http_fn=app.ideas_http_fn)
                        else:
                            res = sync_ideas(app_root=app.root, http_fn=app.ideas_http_fn)
                        status_code = 200 if res.get("ok") else 400
                        self._send_json(res, status=status_code, private_local_only=True)
                    except ValueError as exc:
                        self._send_json({"ok": False, "error": str(exc)}, status=400, private_local_only=True)
                    except Exception as exc:
                        self._send_json({"ok": False, "error": str(exc)}, status=502, private_local_only=True)
                    return

                if path == "/api/ideas/config":
                    try:
                        sync_info = configure_sync(
                            repo=str(payload.get("repo") or ""),
                            token=str(payload.get("token") or ""),
                            author_name=str(payload.get("author_name") or "Owner"),
                            role=str(payload.get("role") or "owner"),
                            verify=bool(payload.get("verify", True)),
                            allow_public=bool(payload.get("allow_public", False)),
                            app_root=app.root,
                            http_fn=app.ideas_http_fn,
                        )
                        pull_res = (
                            sync_ideas(app_root=app.root, http_fn=app.ideas_http_fn)
                            if bool(payload.get("sync_now", True))
                            else {"items": load_ideas(app.root)}
                        )
                        self._send_json(
                            {
                                "ok": True,
                                "sync": get_public_sync_status(app.root),
                                "items": pull_res.get("items", load_ideas(app.root)),
                            },
                            private_local_only=True,
                        )
                    except (ValueError, PermissionError, FileNotFoundError) as exc:
                        self._send_json({"ok": False, "error": str(exc)}, status=400, private_local_only=True)
                    except Exception as exc:
                        self._send_json({"ok": False, "error": str(exc)}, status=502, private_local_only=True)
                    return

                if path == "/api/ideas/connect":
                    try:
                        connect_with_pair_code(
                            str(payload.get("pair_code") or ""),
                            author_name_override=str(payload.get("author_name") or ""),
                            verify=bool(payload.get("verify", True)),
                            app_root=app.root,
                            http_fn=app.ideas_http_fn,
                        )
                        pull_res = sync_ideas(app_root=app.root, http_fn=app.ideas_http_fn)
                        self._send_json(
                            {
                                "ok": True,
                                "sync": get_public_sync_status(app.root),
                                "items": pull_res.get("items", load_ideas(app.root)),
                                "pushed": pull_res.get("pushed", 0),
                                "pulled": pull_res.get("pulled", 0),
                            },
                            private_local_only=True,
                        )
                    except (ValueError, PermissionError, FileNotFoundError) as exc:
                        self._send_json({"ok": False, "error": str(exc)}, status=400, private_local_only=True)
                    except Exception as exc:
                        self._send_json({"ok": False, "error": str(exc)}, status=502, private_local_only=True)
                    return

                if path == "/api/ideas/pair_code":
                    try:
                        code = generate_friend_pair_code(
                            friend_name=str(payload.get("friend_name") or "Friend"),
                            friend_token=str(payload.get("friend_token") or ""),
                            app_root=app.root,
                        )
                        self._send_json({"ok": True, "pair_code": code}, private_local_only=True)
                    except ValueError as exc:
                        self._send_json({"ok": False, "error": str(exc)}, status=400, private_local_only=True)
                    return

                if path == "/api/ideas/disconnect":
                    sync_info = disconnect_sync(app.root)
                    self._send_json(
                        {"ok": True, "sync": sync_info, "items": load_ideas(app.root)},
                        private_local_only=True,
                    )
                    return

                parts = [p for p in path[len("/api/ideas/") :].split("/") if p]
                if len(parts) == 2:
                    idea_id, action = parts
                    try:
                        if action == "comment":
                            res = add_idea_comment(
                                idea_id,
                                str(payload.get("body") or ""),
                                author=str(payload.get("author") or ""),
                                app_root=app.root,
                                http_fn=app.ideas_http_fn,
                            )
                            res["items"] = load_ideas(app.root)
                            self._send_json(res, private_local_only=True)
                            return
                        if action == "status":
                            res = set_idea_status(
                                idea_id,
                                closed=bool(payload.get("closed", True)),
                                app_root=app.root,
                                http_fn=app.ideas_http_fn,
                            )
                            res["items"] = load_ideas(app.root)
                            self._send_json(res, private_local_only=True)
                            return
                        if action == "delete":
                            res = delete_local_idea(idea_id, app_root=app.root)
                            res["items"] = load_ideas(app.root)
                            self._send_json(res, private_local_only=True)
                            return
                    except FileNotFoundError as exc:
                        self._send_json({"ok": False, "error": str(exc)}, status=404, private_local_only=True)
                        return
                    except (ValueError, PermissionError) as exc:
                        self._send_json({"ok": False, "error": str(exc)}, status=400, private_local_only=True)
                        return
                    except Exception as exc:
                        self._send_json({"ok": False, "error": str(exc)}, status=502, private_local_only=True)
                        return

                self._send_json({"ok": False, "error": f"Unknown ideas endpoint: {path}"}, status=404, private_local_only=True)
                return

            if path == "/api/input/import_clone_hero_zip":
                fname = Path((query.get("filename") or ["clone_hero_song.zip"])[0].strip()).name or "clone_hero_song.zip"
                if not fname.lower().endswith(".zip"):
                    self._send_json({"ok": False, "error": "Please upload a .zip Clone Hero song archive."}, status=400)
                    return
                custom_slug = (query.get("slug") or [""])[0].strip() or None
                if custom_slug and not _SAFE_SLUG_RE.match(custom_slug):
                    self._send_json({"ok": False, "error": "Invalid slug."}, status=400)
                    return

                length = int(self.headers.get("Content-Length", "0") or "0")
                if length <= 0:
                    self._send_json({"ok": False, "error": "Empty ZIP upload body."}, status=400)
                    return
                if length > 512 * 1024 * 1024:
                    self._send_json({"ok": False, "error": "ZIP file exceeds 512 MB limit."}, status=413)
                    return

                with tempfile.TemporaryDirectory(prefix="ghwt_ch_up_") as up_tmp:
                    tmp_zip = Path(up_tmp) / fname
                    remaining = length
                    with tmp_zip.open("wb") as out_f:
                        while remaining > 0:
                            chunk = self.rfile.read(min(131072, remaining))
                            if not chunk:
                                break
                            out_f.write(chunk)
                            remaining -= len(chunk)

                    try:
                        res = import_clone_hero_zip(
                            tmp_zip,
                            slug=custom_slug,
                            config_path=app.config_path,
                        )
                    except (ValueError, FileNotFoundError) as exc:
                        self._send_json({"ok": False, "error": str(exc)}, status=400)
                        return
                    except Exception as exc:
                        app.jobs.emit_log(f"CLONE HERO ZIP IMPORT ERROR [{fname}]: {exc}", level="err")
                        self._send_json({"ok": False, "error": str(exc)}, status=500)
                        return

                slug_out = res["slug"]
                res["song"] = app.get_song_summary(slug_out)
                app.jobs.emit_log(
                    f"CLONE HERO ZIP IMPORTED [{slug_out}]: {res['artist']} - {res['title']} "
                    f"(.{res['chart_format']}, {len(res['stems'])} stems) — ready to edit & export to GHWT:DE!",
                    level="ok",
                )
                self._send_json(res)
                return

            if path == "/api/input/import_youtube":
                payload = self._read_json_body()
                url = str(payload.get("url") or "").strip()
                if not url:
                    self._send_json({"ok": False, "error": "Missing YouTube URL or query."}, status=400)
                    return
                if bool(payload.get("enqueue", False)):
                    try:
                        label_hint = str(payload.get("title") or url)[:48]
                        added = app.jobs.enqueue(
                            [
                                {
                                    "type": "youtube_import",
                                    "slug": None,
                                    "label": f"YouTube Import: {label_hint}",
                                    "options": dict(payload),
                                }
                            ],
                            app,
                        )
                    except ValueError as exc:
                        self._send_json({"ok": False, "error": str(exc)}, status=400)
                        return
                    self._send_json({"ok": True, "queued": True, "added": added, "queue": app.jobs.get_queue_snapshot()})
                    return

                try:
                    res = app.import_youtube_song(payload)
                except ValueError as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=400)
                    return
                except Exception as exc:
                    app.jobs.emit_log(f"YOUTUBE IMPORT ERROR: {exc}", level="err")
                    self._send_json({"ok": False, "error": str(exc)}, status=500)
                    return

                if bool(payload.get("auto_convert", False)) and res.get("slug"):
                    app.jobs.enqueue(
                        [{"type": "convert", "slug": res["slug"], "label": f"Convert: {res['slug']}"}],
                        app,
                    )
                    res["auto_convert_queued"] = True
                    res["queue"] = app.jobs.get_queue_snapshot()

                self._send_json(res)
                return

            if path == "/api/lookup/refresh":
                payload = self._read_json_body()
                slug = str(payload.get("slug") or "").strip()
                artist = str(payload.get("artist") or "").strip()
                title = str(payload.get("title") or "").strip()
                fetch_lyrics = bool(payload.get("fetch_lyrics", True))
                fetch_chords = bool(payload.get("fetch_chords", True))

                if not artist and not title:
                    self._send_json({"ok": False, "error": "Missing artist or title."}, status=400)
                    return

                ctx: Dict[str, Any] = {"audio_path": None, "stems_dir": None, "bpm": 120.0, "duration_sec": None}
                if slug and _SAFE_SLUG_RE.match(slug):
                    ctx = app.resolve_song_audio_context(slug)

                meta_res: Dict[str, Any] = {}
                lrc_hits: List[Dict[str, Any]] = []
                chords_res: Optional[Dict[str, Any]] = None
                warnings: List[str] = []

                with ThreadPoolExecutor(max_workers=3) as pool:
                    fut_meta = pool.submit(
                        lookup_song_metadata,
                        artist=artist,
                        title=title,
                        duration_sec=ctx["duration_sec"],
                    )
                    fut_lrc = (
                        pool.submit(search_lrclib_lyrics, artist=artist, title=title)
                        if fetch_lyrics
                        else None
                    )
                    fut_chords = (
                        pool.submit(
                            find_and_verify_chords,
                            artist=artist,
                            title=title,
                            stems_dir=ctx["stems_dir"],
                            audio_path=ctx["audio_path"],
                            bpm=ctx["bpm"],
                        )
                        if fetch_chords
                        else None
                    )

                    try:
                        meta_res = fut_meta.result() or {}
                    except Exception as exc:
                        warnings.append(f"Metadata lookup failed: {exc}")

                    if fut_lrc is not None:
                        try:
                            lrc_hits = fut_lrc.result() or []
                        except Exception as exc:
                            warnings.append(f"Lyrics lookup failed: {exc}")

                    if fut_chords is not None:
                        try:
                            chords_res = fut_chords.result()
                        except Exception as exc:
                            warnings.append(f"Chord lookup failed: {exc}")

                if isinstance(meta_res, dict):
                    warnings.extend(meta_res.get("warnings") or [])
                if isinstance(chords_res, dict):
                    warnings.extend(chords_res.get("warnings") or [])

                lyrics_out = str(meta_res.get("plain_lyrics") or "").strip()
                if not lyrics_out and lrc_hits:
                    lyrics_out = str(lrc_hits[0].get("plain_lyrics") or "").strip()

                self._send_json(
                    {
                        "ok": True,
                        "artist": meta_res.get("artist") or artist,
                        "title": meta_res.get("title") or title,
                        "year": meta_res.get("year"),
                        "genre": meta_res.get("genre") or "",
                        "lyrics": lyrics_out,
                        "lyrics_results": lrc_hits,
                        "chords": chords_res,
                        "warnings": warnings,
                    }
                )
                return

            if path == "/api/lookup/chords":
                payload = self._read_json_body()
                slug = str(payload.get("slug") or "").strip()
                artist = str(payload.get("artist") or "").strip()
                title = str(payload.get("title") or "").strip()
                existing_chords = str(payload.get("existing_chords") or "")

                ctx: Dict[str, Any] = {"audio_path": None, "stems_dir": None, "bpm": 120.0, "duration_sec": None}
                if slug and _SAFE_SLUG_RE.match(slug):
                    ctx = app.resolve_song_audio_context(slug)

                try:
                    res = find_and_verify_chords(
                        artist=artist,
                        title=title,
                        stems_dir=ctx["stems_dir"],
                        audio_path=ctx["audio_path"],
                        bpm=ctx["bpm"],
                        existing_chords=existing_chords,
                    )
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=500)
                    return

                self._send_json({"ok": True, **res})
                return

            if path.startswith("/api/chart/") and path.endswith("/edit"):
                slug = path[len("/api/chart/") : -len("/edit")].strip("/")
                if not _SAFE_SLUG_RE.match(slug):
                    self._send_json({"error": "Invalid slug"}, status=400)
                    return
                payload = self._read_json_body()
                part = str(payload.get("part") or "").strip()
                difficulty = str(payload.get("difficulty") or "expert").strip()
                notes = payload.get("notes")
                if not isinstance(notes, list):
                    self._send_json({"ok": False, "error": "Expected 'notes' list."}, status=400)
                    return
                cascade = bool(payload.get("cascade_difficulties", True))
                try:
                    res = apply_track_note_edits(
                        slug,
                        part=part,
                        difficulty=difficulty,
                        notes=notes,
                        cascade_difficulties=cascade,
                        config_path=app.config_path,
                    )
                except FileNotFoundError as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=404)
                    return
                except ValueError as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=400)
                    return
                except Exception as exc:
                    app.jobs.emit_log(f"CHART EDIT ERROR [{slug}]: {exc}", level="err")
                    self._send_json({"ok": False, "error": str(exc)}, status=500)
                    return
                midi_path = app.paths()["ready_to_edit"] / slug / "notes.mid"
                if midi_path.is_file():
                    res["chart_updated"] = midi_path.stat().st_mtime
                try:
                    res["timing"] = get_song_timing(slug, config_path=app.config_path)
                except Exception:
                    pass
                app.jobs.emit_log(f"CHART EDITED [{slug}]: {part} ({difficulty}, {len(notes)} notes)", level="ok")
                self._send_json(res)
                return

            if path.startswith("/api/chart/") and path.endswith("/timing"):
                slug = path[len("/api/chart/") : -len("/timing")].strip("/")
                if not _SAFE_SLUG_RE.match(slug):
                    self._send_json({"error": "Invalid slug"}, status=400)
                    return
                payload = self._read_json_body()
                try:
                    res = update_song_timing(
                        slug,
                        lead_in_sec=payload.get("lead_in_sec"),
                        start_trim_sec=float(payload.get("start_trim_sec") or 0.0),
                        outro_sec=payload.get("outro_sec"),
                        song_end_sec=payload.get("song_end_sec"),
                        config_path=app.config_path,
                    )
                except FileNotFoundError as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=404)
                    return
                except ValueError as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=400)
                    return
                except Exception as exc:
                    app.jobs.emit_log(f"SONG TIMING ERROR [{slug}]: {exc}", level="err")
                    self._send_json({"ok": False, "error": str(exc)}, status=500)
                    return
                midi_path = app.paths()["ready_to_edit"] / slug / "notes.mid"
                if midi_path.is_file():
                    res["chart_updated"] = midi_path.stat().st_mtime
                tm = res.get("timing") or {}
                app.jobs.emit_log(
                    f"SONG TIMING [{slug}]: lead_in={'AUTO' if tm.get('lead_in_is_auto') else str(tm.get('lead_in_sec')) + 's'} "
                    f"(+{tm.get('pad_sec', 0):.2f}s) | start_trim={tm.get('start_trim_sec', 0):.2f}s | "
                    f"end={tm.get('effective_end_sec', 0):.2f}s ({tm.get('end_mode', 'auto')})",
                    level="ok",
                )
                self._send_json(res)
                return

            if path.startswith("/api/chart/") and path.endswith("/rechart_region"):
                slug = path[len("/api/chart/") : -len("/rechart_region")].strip("/")
                if not _SAFE_SLUG_RE.match(slug):
                    self._send_json({"error": "Invalid slug"}, status=400)
                    return
                payload = self._read_json_body()
                part = str(payload.get("part") or "").strip()
                overrides = payload.get("overrides") if isinstance(payload.get("overrides"), dict) else {}
                cascade = bool(payload.get("cascade_difficulties", True))
                base_diff = str(payload.get("base_difficulty") or "expert").strip().lower()
                try:
                    start_sec = float(payload.get("start_sec"))
                    end_sec = float(payload.get("end_sec"))
                except (TypeError, ValueError):
                    self._send_json({"ok": False, "error": "Valid numeric 'start_sec' and 'end_sec' required."}, status=400)
                    return
                try:
                    res = rechart_song_region(
                        slug,
                        part=part,
                        start_sec=start_sec,
                        end_sec=end_sec,
                        overrides=overrides,
                        cascade_difficulties=cascade,
                        base_difficulty=base_diff,
                        config_path=app.config_path,
                    )
                except FileNotFoundError as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=404)
                    return
                except ValueError as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=400)
                    return
                except Exception as exc:
                    app.jobs.emit_log(f"RECHART REGION ERROR [{slug}]: {exc}", level="err")
                    self._send_json({"ok": False, "error": str(exc)}, status=500)
                    return
                midi_path = app.paths()["ready_to_edit"] / slug / "notes.mid"
                if midi_path.is_file():
                    res["chart_updated"] = midi_path.stat().st_mtime
                try:
                    res["timing"] = get_song_timing(slug, config_path=app.config_path)
                except Exception:
                    pass
                app.jobs.emit_log(
                    f"RECHART REGION [{slug}]: {part} {start_sec:.2f}s..{end_sec:.2f}s",
                    level="ok",
                )
                self._send_json(res)
                return

            if path.startswith("/api/chart/") and path.endswith("/undo"):
                slug = path[len("/api/chart/") : -len("/undo")].strip("/")
                if not _SAFE_SLUG_RE.match(slug):
                    self._send_json({"error": "Invalid slug"}, status=400)
                    return
                try:
                    res = undo_last_midi_edit(slug, config_path=app.config_path)
                except FileNotFoundError as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=404)
                    return
                except Exception as exc:
                    app.jobs.emit_log(f"CHART UNDO ERROR [{slug}]: {exc}", level="err")
                    self._send_json({"ok": False, "error": str(exc)}, status=500)
                    return
                if res.get("ok"):
                    midi_path = app.paths()["ready_to_edit"] / slug / "notes.mid"
                    if midi_path.is_file():
                        res["chart_updated"] = midi_path.stat().st_mtime
                    try:
                        res["timing"] = get_song_timing(slug, config_path=app.config_path)
                    except Exception:
                        pass
                    app.jobs.emit_log(
                        f"CHART UNDO [{slug}]: restored backup ({res.get('backups_remaining', 0)} remaining)",
                        level="ok",
                    )
                    self._send_json(res, status=200)
                else:
                    self._send_json(res, status=404)
                return

            if path == "/api/open_exports":
                payload = self._read_json_body()
                subdir = str(payload.get("subdir") or "").strip()
                if subdir not in ("", "GHWT_DE", "Clone_Hero"):
                    self._send_json(
                        {"ok": False, "error": "Invalid subdir (expected '', 'GHWT_DE', or 'Clone_Hero')."},
                        status=400,
                    )
                    return
                paths = app.paths()
                target_dir = (paths["exports"] / subdir) if subdir else paths["exports"]
                target_dir.mkdir(parents=True, exist_ok=True)
                try:
                    if sys.platform == "win32":
                        subprocess.Popen(
                            ["explorer.exe", os.path.normpath(str(target_dir))],
                            close_fds=True,
                        )
                    elif hasattr(os, "startfile"):
                        os.startfile(str(target_dir))  # type: ignore[attr-defined]
                    app.jobs.emit_log(f"OPENED EXPORTS ({subdir or 'root'}): {target_dir}", level="ok")
                    self._send_json({"ok": True, "opened": str(target_dir.resolve())})
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=500)
                return

            if path == "/api/lookup/metadata":
                payload = self._read_json_body()
                slug = str(payload.get("slug") or "").strip()
                filename = str(payload.get("filename") or payload.get("query") or "").strip()

                # If an existing inbox song slug is provided, read its embedded audio tags directly!
                audio_path: Optional[Path] = None
                if slug and _SAFE_SLUG_RE.match(slug):
                    in_dir = app.paths()["inbox"] / slug
                    if in_dir.is_dir():
                        for ext in AUDIO_EXTENSIONS:
                            cand = in_dir / f"audio{ext}"
                            if cand.exists():
                                audio_path = cand
                                break
                        if audio_path is None:
                            for ch in sorted(in_dir.iterdir()):
                                if ch.is_file() and ch.suffix.lower() in AUDIO_EXTENSIONS:
                                    audio_path = ch
                                    break

                if not filename and audio_path is None:
                    self._send_json({"ok": False, "error": "Missing filename or audio"}, status=400)
                    return
                info = identify_song_from_audio(audio_path=audio_path, filename=filename)
                self._send_json({"ok": True, **info})
                return

            if path == "/api/probe/metadata":
                fname = (query.get("filename") or [""])[0].strip()
                fname = Path(fname).name if fname else "audio.mp3"
                ext = Path(fname).suffix.lower()
                if ext not in AUDIO_EXTENSIONS:
                    self._send_json({"ok": False, "error": f"Unsupported audio type: {fname}"}, status=400)
                    return
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length <= 0:
                    info = identify_song_from_filename(fname)
                    self._send_json({"ok": True, **info})
                    return

                tmp_path: Optional[Path] = None
                try:
                    with tempfile.NamedTemporaryFile(prefix="ghwt_probe_", suffix=ext, delete=False) as tmp_f:
                        tmp_path = Path(tmp_f.name)
                        remaining = length
                        while remaining > 0:
                            chunk = self.rfile.read(min(131072, remaining))
                            if not chunk:
                                break
                            tmp_f.write(chunk)
                            remaining -= len(chunk)
                    info = identify_song_from_audio(audio_path=tmp_path, filename=fname)
                    self._send_json({"ok": True, **info})
                finally:
                    if tmp_path is not None:
                        try:
                            tmp_path.unlink(missing_ok=True)
                        except Exception:
                            pass
                return

            if path == "/api/open_url":
                payload = self._read_json_body()
                target_url = str(payload.get("url") or "").strip()
                parsed_u = urlparse(target_url)
                if parsed_u.scheme not in ("http", "https") or not parsed_u.netloc:
                    self._send_json({"ok": False, "error": "Invalid URL (must be http/https)."}, status=400)
                    return
                try:
                    browser_used = open_url_in_firefox(target_url)
                    self._send_json({"ok": True, "browser": browser_used, "url": target_url})
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=500)
                return

            if path == "/api/lookup/lyrics":
                payload = self._read_json_body()
                slug = str(payload.get("slug") or "").strip()
                query = str(payload.get("query") or "").strip()
                artist = str(payload.get("artist") or "").strip()
                title = str(payload.get("title") or "").strip()

                # Load auto-transcribed lyrics if available to score match accuracy
                transcribed = ""
                if slug and _SAFE_SLUG_RE.match(slug):
                    tpath = app.paths()["work"] / slug / "transcribed_lyrics.txt"
                    if tpath.exists():
                        transcribed = tpath.read_text(encoding="utf-8")

                try:
                    hits = search_lrclib_lyrics(query=query, artist=artist, title=title)
                except Exception as exc:
                    self._send_json({"ok": False, "error": f"LRCLIB lookup failed: {exc}", "results": []}, status=502)
                    return

                for h in hits:
                    h["whisper_match_percent"] = (
                        int(round(compare_lyrics_overlap(transcribed, h["plain_lyrics"]) * 100))
                        if transcribed.strip()
                        else None
                    )
                if transcribed.strip():
                    hits.sort(key=lambda x: -(x.get("whisper_match_percent") or 0))

                app.jobs.emit_log(f"LYRICS LOOKUP: Found {len(hits)} match(es) on LRCLIB.", level="ok")
                self._send_json({"ok": True, "results": hits})
                return

            if path.startswith("/api/analyze/chords/"):
                slug = path[len("/api/analyze/chords/") :].strip("/")
                if not _SAFE_SLUG_RE.match(slug):
                    self._send_json({"error": "Invalid slug"}, status=400)
                    return
                payload = self._read_json_body()
                user_chords = str(payload.get("user_chords") or "")
                paths = app.paths()
                stems_dir = paths["ready_to_edit"] / slug / "stems"
                if not stems_dir.exists():
                    self._send_json({"error": "Convert the song first so separated stems exist."}, status=404)
                    return

                bpm = 120.0
                tmeta_path = paths["work"] / slug / "tempo_meta.json"
                if tmeta_path.exists():
                    try:
                        bpm = float(json.loads(tmeta_path.read_text(encoding="utf-8")).get("global_bpm", 120.0))
                    except Exception:
                        pass

                try:
                    analysis = analyze_chords_from_stems(stems_dir, bpm=bpm, user_chords_text=user_chords)
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=500)
                    return

                app.jobs.emit_log(
                    f"CHORD ANALYZER [{slug}]: Key={analysis['key']} | Top chords={', '.join(analysis['top_chords'])}",
                    level="ok",
                )
                self._send_json({"ok": True, **analysis})
                return

            if path == "/api/syllabify":
                payload = self._read_json_body()
                text = str(payload.get("text", ""))
                sanitize = bool(payload.get("sanitize", True))
                req_lang = str(payload.get("language") or "auto").strip().lower()
                eff_lang = resolve_lyrics_language(req_lang, text=text, default=UNKNOWN)
                cfg = app.load_cfg()
                default_mode = str(cfg.get("vocals", {}).get("ghwt_accent_mode") or "creative").strip().lower()
                mode = str(payload.get("accent_mode") or default_mode).strip().lower()
                if mode not in GHWT_ACCENT_MODES:
                    mode = "creative"
                out_lines = []
                for raw_line in text.splitlines():
                    syls, is_talkie = parse_lyric_line(raw_line, sanitize_fonts=sanitize, language=eff_lang)
                    if syls:
                        formatted_syls = [s.format_midi_lyric(sanitize_fonts=sanitize) for s in syls]
                        out_lines.append(
                            {
                                "raw": raw_line,
                                "is_talkie": is_talkie,
                                "syllables": formatted_syls,
                                "ghwt_ascii": [format_ghwt_ascii(s, mode=mode) for s in formatted_syls],
                            }
                        )
                self._send_json(
                    {
                        "lines": out_lines,
                        "sanitize": sanitize,
                        "language": req_lang,
                        "detected_language": eff_lang,
                        "accent_mode": mode,
                    }
                )
                return

            if path.startswith("/api/inbox/") and path.endswith("/texts"):
                slug = path[len("/api/inbox/") : -len("/texts")].strip("/")
                if not _SAFE_SLUG_RE.match(slug):
                    self._send_json({"error": "Invalid slug"}, status=400)
                    return
                payload = self._read_json_body()
                paths = app.paths()
                in_dir = paths["inbox"] / slug
                in_dir.mkdir(parents=True, exist_ok=True)

                meta: Dict[str, Any] = {}
                for k in ("artist", "title", "genre", "language", "guitar_source"):
                    if payload.get(k) is not None and str(payload[k]).strip():
                        meta[k] = str(payload[k]).strip()
                if payload.get("year"):
                    try:
                        meta["year"] = int(payload["year"])
                    except ValueError:
                        pass
                if meta:
                    (in_dir / "meta.yaml").write_text(
                        yaml.safe_dump(meta, allow_unicode=True, sort_keys=False),
                        encoding="utf-8",
                    )

                metadata_only = bool(payload.get("metadata_only", False))
                if not metadata_only:
                    if "lyrics" in payload:
                        lyr = str(payload["lyrics"] or "")
                        if lyr.strip():
                            (in_dir / "lyrics.txt").write_text(lyr, encoding="utf-8")
                        elif (in_dir / "lyrics.txt").exists():
                            (in_dir / "lyrics.txt").unlink()

                    if "chords" in payload:
                        chd = str(payload["chords"] or "")
                        if chd.strip():
                            (in_dir / "chords.txt").write_text(chd, encoding="utf-8")
                        elif (in_dir / "chords.txt").exists():
                            (in_dir / "chords.txt").unlink()

                if metadata_only:
                    # Instant (<1s) metadata refresh: updates blueprint.json, song.ini, and .rpp
                    # without touching stems, instruments, or synced vocals!
                    intake_mod = importlib.import_module("scripts.00_intake")
                    reaper_mod = importlib.import_module("scripts.05_build_reaper")
                    if (in_dir).exists():
                        try:
                            intake_mod.run_intake(slug, config_path=app.config_path)
                        except FileNotFoundError:
                            pass
                    if (paths["ready_to_edit"] / slug / "notes.mid").exists() and (paths["work"] / slug / "blueprint.json").exists():
                        reaper_mod.run_build_reaper(slug, config_path=app.config_path)

                    app.jobs.emit_log(f"UPDATED SONG INFO for '{slug}' (instant — song.ini & .rpp refreshed).", level="ok")
                    self._send_json({"ok": True, "slug": slug, "song": app.get_song_summary(slug)})
                    return

                # Smart stage invalidation: reset intake, vocals, merge, reaper (and instruments if chords changed)
                # while KEEPING expensive Demucs stems (01_stems_and_tempo) intact!
                if (paths["work"] / slug / "manifest.json").exists():
                    mf = load_manifest(paths["work"], slug)
                    reset_stages = ["00_intake", "03_chart_vocals", "04_merge_and_validate", "05_build_reaper"]
                    if payload.get("invalidate_instruments"):
                        reset_stages.append("02_chart_instruments")
                    for st_name in reset_stages:
                        mf.stages[st_name] = StageRecord()
                    save_manifest(paths["work"], mf)

                app.jobs.emit_log(f"UPDATED LYRICS/INFO for '{slug}' (Demucs stems preserved).", level="ok")
                self._send_json({"ok": True, "slug": slug, "song": app.get_song_summary(slug)})
                return

            if path.startswith("/api/songs/") and path.endswith("/duplicate"):
                slug = path[len("/api/songs/") : -len("/duplicate")].strip("/")
                if not _SAFE_SLUG_RE.match(slug):
                    self._send_json({"ok": False, "error": "Invalid slug"}, status=400)
                    return
                job = app.jobs.get_state()
                if job.get("running") and job.get("song") in (slug, "__all__"):
                    self._send_json({"ok": False, "error": "Cannot duplicate a song while the pipeline is currently processing it."}, status=409)
                    return
                payload = self._read_json_body()
                new_title = payload.get("title")
                new_slug = payload.get("slug")
                if new_slug and not _SAFE_SLUG_RE.match(sanitize_slug(str(new_slug))):
                    self._send_json({"ok": False, "error": "Invalid target slug"}, status=400)
                    return
                try:
                    res = app.duplicate_song(slug, new_title=new_title, new_slug=new_slug)
                except FileNotFoundError as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=404)
                    return
                except FileExistsError as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=409)
                    return
                except Exception as exc:
                    app.jobs.emit_log(f"DUPLICATE ERROR [{slug}]: {exc}", level="err")
                    self._send_json({"ok": False, "error": str(exc)}, status=500)
                    return
                app.jobs.emit_log(
                    f"DUPLICATED SONG '{slug}' -> '{res['slug']}' (Title: {res['title']}) — original untouched.",
                    level="ok",
                )
                self._send_json(res)
                return

            if path.startswith("/api/songs/") and path.endswith("/delete"):
                slug = path[len("/api/songs/") : -len("/delete")].strip("/")
                if not _SAFE_SLUG_RE.match(slug):
                    self._send_json({"error": "Invalid slug"}, status=400)
                    return
                job = app.jobs.get_state()
                if job.get("running") and job.get("song") in (slug, "__all__"):
                    self._send_json({"error": "Cannot delete a song while the pipeline is currently processing it."}, status=409)
                    return

                paths = app.paths()
                removed_dirs: List[str] = []
                for key in ("inbox", "work", "ready_to_edit"):
                    target_dir = (paths[key] / slug).resolve()
                    base_dir = paths[key].resolve()
                    if str(target_dir).startswith(str(base_dir)) and target_dir != base_dir and target_dir.exists():
                        shutil.rmtree(target_dir, ignore_errors=False)
                        removed_dirs.append(f"{key}/{slug}")

                app.remove_song_state(slug)
                app.jobs.emit_log(f"REMOVED SONG '{slug}' ({', '.join(removed_dirs) or 'none'}).", level="warn")
                self._send_json({"ok": True, "slug": slug, "removed": removed_dirs})
                return

            if path == "/api/inbox/create":
                payload = self._read_json_body()
                raw_slug = str(payload.get("slug") or payload.get("title") or "").strip()
                slug = sanitize_slug(raw_slug)
                in_dir = app.paths()["inbox"] / slug
                in_dir.mkdir(parents=True, exist_ok=True)

                meta: Dict[str, Any] = {}
                for k in ("artist", "title", "genre", "language", "guitar_source"):
                    if payload.get(k):
                        meta[k] = str(payload[k]).strip()
                if payload.get("year"):
                    try:
                        meta["year"] = int(payload["year"])
                    except ValueError:
                        pass
                if meta:
                    (in_dir / "meta.yaml").write_text(
                        yaml.safe_dump(meta, allow_unicode=True, sort_keys=False),
                        encoding="utf-8",
                    )

                if payload.get("lyrics") is not None and str(payload["lyrics"]).strip():
                    (in_dir / "lyrics.txt").write_text(str(payload["lyrics"]), encoding="utf-8")
                if payload.get("chords") is not None and str(payload["chords"]).strip():
                    (in_dir / "chords.txt").write_text(str(payload["chords"]), encoding="utf-8")

                app.jobs.emit_log(f"INBOX READY: inbox/{slug}/ created", level="ok")
                self._send_json({"ok": True, "slug": slug, "song": app.get_song_summary(slug)})
                return

            if path.startswith("/api/inbox/") and path.endswith("/upload"):
                slug = path[len("/api/inbox/") : -len("/upload")].strip("/")
                if not _SAFE_SLUG_RE.match(slug):
                    self._send_json({"error": "Invalid slug"}, status=400)
                    return
                fname = (query.get("filename") or [""])[0].strip()
                fname = Path(fname).name
                ext = Path(fname).suffix.lower()
                if not fname or ext not in _ALLOWED_UPLOAD_EXTS:
                    self._send_json({"error": f"Unsupported file type: {fname}"}, status=400)
                    return

                # Normalize audio file to audio.<ext> and MIDI to instruments.mid
                if ext in AUDIO_EXTENSIONS:
                    target_name = f"audio{ext}"
                elif ext in (".mid", ".midi"):
                    target_name = "instruments.mid"
                else:
                    target_name = fname

                in_dir = app.paths()["inbox"] / slug
                in_dir.mkdir(parents=True, exist_ok=True)
                target_path = in_dir / target_name

                length = int(self.headers.get("Content-Length", "0") or "0")
                if length <= 0:
                    self._send_json({"error": "Empty upload body"}, status=400)
                    return

                remaining = length
                with target_path.open("wb") as out_f:
                    while remaining > 0:
                        chunk = self.rfile.read(min(131072, remaining))
                        if not chunk:
                            break
                        out_f.write(chunk)
                        remaining -= len(chunk)

                app.jobs.emit_log(
                    f"UPLOAD: inbox/{slug}/{target_name} ({length / 1048576:.2f} MB)",
                    level="ok",
                )
                self._send_json(
                    {
                        "ok": True,
                        "slug": slug,
                        "saved_as": target_name,
                        "bytes": length,
                        "song": app.get_song_summary(slug),
                    }
                )
                return

            if path == "/api/config":
                payload = self._read_json_body()
                cfg = app.load_cfg()

                # Safely apply editable hardware-deck controls while preserving Pascal sm_61 rules
                if "demucs_model" in payload and payload["demucs_model"] in ("htdemucs_6s", "htdemucs_ft"):
                    cfg.setdefault("stems", {})["demucs_model"] = payload["demucs_model"]
                if "demucs_segment" in payload:
                    cfg.setdefault("stems", {})["demucs_segment"] = max(3, min(15, int(payload["demucs_segment"])))
                if "whisperx_model" in payload and payload["whisperx_model"] in ("tiny", "base", "small", "medium"):
                    cfg.setdefault("vocals", {})["whisperx_model"] = payload["whisperx_model"]
                if "language" in payload:
                    cfg.setdefault("vocals", {})["language"] = normalize_language(payload["language"])
                if "compute_type" in payload and payload["compute_type"] in ("int8", "float32"):
                    cfg.setdefault("vocals", {})["compute_type"] = payload["compute_type"]
                if "sanitize_hungarian_fonts" in payload:
                    cfg.setdefault("vocals", {})["sanitize_hungarian_fonts"] = bool(payload["sanitize_hungarian_fonts"])
                if "phrase_gap_seconds" in payload:
                    cfg.setdefault("vocals", {})["phrase_gap_seconds"] = max(0.5, min(4.0, float(payload["phrase_gap_seconds"])))
                if "peak_normalize_db" in payload:
                    cfg.setdefault("audio", {})["peak_normalize_db"] = max(-6.0, min(-0.1, float(payload["peak_normalize_db"])))
                if "generate_star_power" in payload:
                    cfg.setdefault("instruments", {})["generate_star_power"] = bool(payload["generate_star_power"])
                if "guitar_source" in payload and payload["guitar_source"] in ("auto", "guitar", "synth_keys", "mix"):
                    cfg.setdefault("instruments", {})["guitar_source"] = payload["guitar_source"]
                if "chords_style" in payload and payload["chords_style"] in ("low", "auto", "high"):
                    cfg.setdefault("instruments", {})["chords_style"] = payload["chords_style"]
                if "hopo_style" in payload and payload["hopo_style"] in ("strums", "auto", "hopos"):
                    cfg.setdefault("instruments", {})["hopo_style"] = payload["hopo_style"]
                if "note_density" in payload:
                    cfg.setdefault("instruments", {})["note_density"] = round(max(0.5, min(1.6, float(payload["note_density"]))), 2)
                if "pattern_consistency" in payload:
                    cfg.setdefault("instruments", {})["pattern_consistency"] = bool(payload["pattern_consistency"])
                if "mark_solos" in payload:
                    cfg.setdefault("instruments", {})["mark_solos"] = bool(payload["mark_solos"])
                if "gameplay_enhancement" in payload and payload["gameplay_enhancement"] in (
                    "raw",
                    "subtle",
                    "balanced",
                    "enhanced",
                    "hero",
                ):
                    cfg.setdefault("instruments", {})["gameplay_enhancement"] = payload["gameplay_enhancement"]
                if "sustain_sensitivity" in payload and payload["sustain_sensitivity"] in ("short", "auto", "long"):
                    cfg.setdefault("instruments", {})["sustain_sensitivity"] = payload["sustain_sensitivity"]
                if "rhythm_fill" in payload and payload["rhythm_fill"] in ("off", "auto", "full"):
                    cfg.setdefault("instruments", {})["rhythm_fill"] = payload["rhythm_fill"]
                if "ghwt_accent_mode" in payload and payload["ghwt_accent_mode"] in ("creative", "digraph", "plain"):
                    cfg.setdefault("vocals", {})["ghwt_accent_mode"] = payload["ghwt_accent_mode"]

                app.config_path.write_text(
                    yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
                    encoding="utf-8",
                )
                app.jobs.emit_log("CONFIG SAVED -> config.yaml", level="ok")
                self._send_json({"ok": True, "config": cfg})
                return

            if path.startswith("/api/pipeline/rechart/"):
                slug = path[len("/api/pipeline/rechart/") :].strip("/")
                if not _SAFE_SLUG_RE.match(slug):
                    self._send_json({"error": "Invalid song slug"}, status=400)
                    return
                payload = self._read_json_body()
                paths = app.paths()
                if not (paths["work"] / slug / "manifest.json").exists():
                    self._send_json({"error": f"Convert '{slug}' first so stems exist."}, status=404)
                    return
                if bool(payload.get("enqueue", False)):
                    added = app.jobs.enqueue(
                        [{"type": "rechart", "slug": slug, "label": f"Re-chart: {slug}"}],
                        app,
                    )
                    self._send_json(
                        {
                            "ok": True,
                            "queued": True,
                            "added": added,
                            "queue": app.jobs.get_queue_snapshot(),
                            "job": app.jobs.get_state(),
                        }
                    )
                    return
                # Invalidate ONLY instruments + merge + reaper (~10s fast re-chart; preserves stems & vocals!)
                mf = load_manifest(paths["work"], slug)
                for st_name in ("02_chart_instruments", "04_merge_and_validate", "05_build_reaper"):
                    mf.stages[st_name] = StageRecord()
                save_manifest(paths["work"], mf)
                # The self-check at the end also replaces an old beat map, which the re-chart alone does not
                ok, msg = app.jobs.start_pipeline(song=slug, max_retries=1, config_path=app.config_path)
                app.jobs.emit_log(f"FAST RE-CHART INSTRUMENTS [{slug}]: keeping stems & vocals intact!", level="ok")
                self._send_json({"ok": ok, "message": msg, "job": app.jobs.get_state()}, status=200 if ok else 409)
                return

            if path == "/api/pipeline/repair":
                payload = self._read_json_body()
                song = payload.get("song")
                if song and not _SAFE_SLUG_RE.match(str(song)):
                    self._send_json({"error": "Invalid song slug"}, status=400)
                    return
                if song and quality_state(app.paths(), str(song)) == "none":
                    self._send_json({"error": f"Convert '{song}' first; there is no chart to check yet."}, status=404)
                    return
                if bool(payload.get("enqueue", False)):
                    added = app.jobs.enqueue(
                        [
                            {
                                "type": "repair",
                                "slug": str(song) if song else None,
                                "label": f"Repair: {song or 'all'}",
                            }
                        ],
                        app,
                    )
                    self._send_json(
                        {
                            "ok": True,
                            "queued": True,
                            "added": added,
                            "queue": app.jobs.get_queue_snapshot(),
                            "job": app.jobs.get_state(),
                        }
                    )
                    return
                ok, msg = app.jobs.start_pipeline(song=str(song) if song else None, repair=True, config_path=app.config_path)
                self._send_json({"ok": ok, "message": msg, "job": app.jobs.get_state()}, status=200 if ok else 409)
                return

            if path == "/api/pipeline/run":
                payload = self._read_json_body()
                song = payload.get("song")
                if song is not None and song != "" and not _SAFE_SLUG_RE.match(str(song)):
                    self._send_json({"error": "Invalid song slug"}, status=400)
                    return
                if bool(payload.get("enqueue", False)):
                    added = app.jobs.enqueue(
                        [
                            {
                                "type": "convert",
                                "slug": str(song) if song else None,
                                "label": f"Convert: {song or 'all'}",
                                "options": {
                                    "force": bool(payload.get("force", False)),
                                    "skip_gpu_models": bool(payload.get("skip_gpu_models", False)),
                                    "max_retries": int(payload.get("max_retries", 2)),
                                },
                            }
                        ],
                        app,
                    )
                    self._send_json(
                        {
                            "ok": True,
                            "queued": True,
                            "added": added,
                            "queue": app.jobs.get_queue_snapshot(),
                            "job": app.jobs.get_state(),
                        }
                    )
                    return
                ok, msg = app.jobs.start_pipeline(
                    song=str(song) if song else None,
                    force=bool(payload.get("force", False)),
                    skip_gpu_models=bool(payload.get("skip_gpu_models", False)),
                    max_retries=int(payload.get("max_retries", 2)),
                    config_path=app.config_path,
                )
                self._send_json({"ok": ok, "message": msg, "job": app.jobs.get_state()}, status=200 if ok else 409)
                return

            if path == "/api/pipeline/stop":
                ok, msg = app.jobs.stop_pipeline()
                self._send_json({"ok": ok, "message": msg, "job": app.jobs.get_state()})
                return

            if path.startswith("/api/validate/"):
                slug = path[len("/api/validate/") :].strip("/")
                if not _SAFE_SLUG_RE.match(slug):
                    self._send_json({"error": "Invalid slug"}, status=400)
                    return
                paths = app.paths()
                midi_path = paths["ready_to_edit"] / slug / "notes.mid"
                cfg = app.load_cfg()
                sanitize = bool(cfg.get("vocals", {}).get("sanitize_hungarian_fonts", True))
                report = validate_midi_file(midi_path, slug=slug, sanitize_hungarian_fonts=sanitize)

                qa_json = paths["work"] / slug / "qa_report.json"
                qa_json.parent.mkdir(parents=True, exist_ok=True)
                qa_json.write_text(report.model_dump_json(indent=2), encoding="utf-8")
                rev_md = paths["ready_to_edit"] / slug / "review_notes.md"
                rev_md.parent.mkdir(parents=True, exist_ok=True)
                rev_md.write_text(render_review_notes_md(report), encoding="utf-8")

                app.jobs.emit_log(
                    f"VALIDATE [{slug}]: {'PASS' if report.valid else 'FAIL'} ({report.error_count} err / {report.warning_count} warn)",
                    level="ok" if report.valid else "err",
                )
                self._send_json(report.model_dump())
                return

            if path == "/api/shutdown":
                self._send_json({"ok": True, "message": "Shutting down server..."})
                if app.httpd is not None:
                    threading.Thread(target=app.httpd.shutdown, daemon=True).start()
                return

            if path.startswith("/api/audit_vocals/"):
                slug = path[len("/api/audit_vocals/") :].strip("/")
                if not _SAFE_SLUG_RE.match(slug):
                    self._send_json({"error": "Invalid song slug"}, status=400)
                    return
                paths = app.paths()
                rd_dir = paths["ready_to_edit"] / slug
                wk_dir = paths["work"] / slug
                midi_path = rd_dir / "notes.mid"
                if not midi_path.is_file():
                    midi_path = wk_dir / "vocals.mid"
                voc_wav = rd_dir / "stems" / "vocals.wav"
                oth_wav = rd_dir / "stems" / "other.wav"
                if not midi_path.is_file() or not voc_wav.is_file():
                    self._send_json({"ok": False, "error": f"Missing notes.mid or stems/vocals.wav for '{slug}'."}, status=404)
                    return
                try:
                    from scripts.vocal_audit import audit_vocal_alignment

                    audit = audit_vocal_alignment(
                        midi_path,
                        voc_wav,
                        other_wav_path=oth_wav if oth_wav.is_file() else None,
                    )
                    vqa_path = wk_dir / "vocals_qa.json"
                    if vqa_path.is_file():
                        try:
                            vqa = json.loads(vqa_path.read_text(encoding="utf-8"))
                        except Exception:
                            vqa = {}
                    else:
                        vqa = {}
                    vqa["sync_score"] = audit["overall_sync_score"]
                    vqa["sync_verdict"] = audit["verdict"]
                    vqa["audit"] = audit
                    wk_dir.mkdir(parents=True, exist_ok=True)
                    vqa_path.write_text(json.dumps(vqa, indent=2, ensure_ascii=False), encoding="utf-8")

                    app.jobs.emit_log(
                        f"VOCAL AUDIT [{slug}]: {audit['overall_sync_score']}/100 ({audit['verdict']}) | "
                        f"{audit['locked_phrases']} LOCKED, {audit['drift_phrases']} DRIFT, {audit['off_phrases']} OFF",
                        level="ok" if audit["verdict"] == "LOCKED" else "warn",
                    )
                    self._send_json({"ok": True, "slug": slug, "audit": audit})
                except Exception as exc:
                    app.jobs.emit_log(f"VOCAL AUDIT ERROR [{slug}]: {exc}", level="err")
                    self._send_json({"ok": False, "error": str(exc)}, status=500)
                return

            if path.startswith("/api/export_clone_hero/"):
                slug = path[len("/api/export_clone_hero/") :].strip("/")
                if not _SAFE_SLUG_RE.match(slug):
                    self._send_json({"error": "Invalid song slug"}, status=400)
                    return
                payload = self._read_json_body()
                if bool(payload.get("enqueue", False)):
                    opts = {"audio_format": payload["audio_format"]} if payload.get("audio_format") else {}
                    added = app.jobs.enqueue(
                        [
                            {
                                "type": "export_clone_hero",
                                "slug": slug,
                                "label": f"Export Clone Hero: {slug}",
                                "options": opts,
                            }
                        ],
                        app,
                    )
                    self._send_json(
                        {
                            "ok": True,
                            "queued": True,
                            "added": added,
                            "queue": app.jobs.get_queue_snapshot(),
                            "job": app.jobs.get_state(),
                        }
                    )
                    return
                try:
                    ch_mod = importlib.import_module("scripts.07_export_clone_hero")
                    app.jobs.emit_log(f"CLONE HERO EXPORTER [{slug}]: Encoding OGG stems + song.ini + notes.mid...", level="info")
                    kwargs: Dict[str, Any] = {"config_path": app.config_path}
                    if payload.get("audio_format"):
                        kwargs["audio_format"] = str(payload["audio_format"])
                    res = ch_mod.export_clone_hero_song(slug, **kwargs)
                    res["exported_at"] = time.time()
                    app.jobs.emit_log(
                        f"CLONE HERO READY [{slug}]: Copy '{res['folder_name']}' into Clone Hero Songs/ ({res['guitar_source']})",
                        level="ok",
                    )
                    self._send_json({"ok": True, **res})
                except FileNotFoundError as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=404)
                except Exception as exc:
                    app.jobs.emit_log(f"CLONE HERO EXPORT ERROR [{slug}]: {exc}", level="err")
                    self._send_json({"ok": False, "error": str(exc)}, status=500)
                return

            if path.startswith("/api/compile_ghwt/"):
                slug = path[len("/api/compile_ghwt/") :].strip("/")
                if not _SAFE_SLUG_RE.match(slug):
                    self._send_json({"error": "Invalid song slug"}, status=400)
                    return
                payload = self._read_json_body()
                if bool(payload.get("enqueue", False)):
                    added = app.jobs.enqueue(
                        [{"type": "export_ghwt", "slug": slug, "label": f"Compile GHWT:DE: {slug}"}],
                        app,
                    )
                    self._send_json(
                        {
                            "ok": True,
                            "queued": True,
                            "added": added,
                            "queue": app.jobs.get_queue_snapshot(),
                            "job": app.jobs.get_state(),
                        }
                    )
                    return
                try:
                    compile_mod = importlib.import_module("scripts.06_compile_ghwt")
                    app.jobs.emit_log(f"GHWT:DE MOD COMPILER [{slug}]: Building .pak.xen & FSB4 audio banks...", level="info")
                    res = compile_mod.compile_ghwt_mod(slug, config_path=app.config_path)
                    res["compiled_at"] = time.time()
                    app.jobs.emit_log(
                        f"GHWT:DE MOD READY [{slug}]: Copy '{res['mod_dir']}' into GHWT:DE DATA\\MODS\\",
                        level="ok",
                    )
                    self._send_json({"ok": True, **res})
                except FileNotFoundError as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=404)
                except Exception as exc:
                    app.jobs.emit_log(f"GHWT:DE MOD COMPILER ERROR [{slug}]: {exc}", level="err")
                    self._send_json({"ok": False, "error": str(exc)}, status=500)
                return

            if path.startswith("/api/open/"):
                slug = path[len("/api/open/") :].strip("/")
                if not _SAFE_SLUG_RE.match(slug):
                    self._send_json({"error": "Invalid slug"}, status=400)
                    return
                payload = self._read_json_body()
                target = str(payload.get("target", "folder"))
                paths = app.paths()
                rd_dir = paths["ready_to_edit"] / slug
                exports_found = find_song_exports(paths, slug)
                if target == "reaper":
                    open_path = rd_dir / f"{slug}.rpp"
                elif target == "ghwt_mod":
                    ghwt_dir = str((exports_found.get("ghwt") or {}).get("dir") or "")
                    if ghwt_dir and Path(ghwt_dir).exists():
                        open_path = Path(ghwt_dir)
                    elif (paths["exports"] / "GHWT_DE").exists():
                        open_path = paths["exports"] / "GHWT_DE"
                    else:
                        open_path = rd_dir
                elif target == "clone_hero":
                    ch_dir = str((exports_found.get("clone_hero") or {}).get("dir") or "")
                    if ch_dir and Path(ch_dir).exists():
                        open_path = Path(ch_dir)
                    elif (paths["exports"] / "Clone_Hero").exists():
                        open_path = paths["exports"] / "Clone_Hero"
                    else:
                        open_path = rd_dir
                elif target == "exports":
                    paths["exports"].mkdir(parents=True, exist_ok=True)
                    open_path = paths["exports"]
                else:
                    open_path = rd_dir
                if not open_path.exists():
                    self._send_json({"error": f"Path does not exist: {open_path}"}, status=404)
                    return
                try:
                    if sys.platform == "win32":
                        if target == "reaper":
                            os.startfile(str(open_path))  # type: ignore[attr-defined]
                        elif target == "folder":
                            # Use explorer.exe /select,<file> when an output file exists so Windows
                            # always opens a fresh visible Explorer window inside ready_to_edit/<slug>/
                            rpp_file = rd_dir / f"{slug}.rpp"
                            notes_file = rd_dir / "notes.mid"
                            select_target = rpp_file if rpp_file.exists() else (notes_file if notes_file.exists() else None)
                            if select_target is not None:
                                subprocess.Popen(
                                    f'explorer.exe /select,"{os.path.normpath(str(select_target))}"',
                                    close_fds=True,
                                )
                            else:
                                subprocess.Popen(
                                    ["explorer.exe", os.path.normpath(str(open_path))],
                                    close_fds=True,
                                )
                        else:
                            subprocess.Popen(
                                ["explorer.exe", os.path.normpath(str(open_path))],
                                close_fds=True,
                            )
                    elif hasattr(os, "startfile"):
                        os.startfile(str(open_path))  # type: ignore[attr-defined]
                    app.jobs.emit_log(f"OPENED ({target}): {open_path}", level="ok")
                    self._send_json({"ok": True, "opened": str(open_path)})
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=500)
                return

            self._send_json({"error": "Unknown API endpoint"}, status=404)

    return GHWTHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 7860,
    root: Path = PROJECT_ROOT,
    config_path: Optional[Path] = None,
) -> Tuple[ThreadingHTTPServer, GHWTAppState]:
    app = GHWTAppState(root=root, config_path=config_path)
    httpd = ThreadingHTTPServer((host, port), make_handler(app))
    httpd.daemon_threads = True
    app.bind_host = host
    app.bind_port = int(httpd.server_address[1])
    app.httpd = httpd
    return httpd, app


def main() -> int:
    parser = argparse.ArgumentParser(description="GHWT_Factory Skeuomorphic Hardware Deck Server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1; use 0.0.0.0 for LAN update sharing)")
    parser.add_argument("--port", type=int, default=7860, help="Port (default: 7860)")
    args = parser.parse_args()

    httpd, app = create_server(host=args.host, port=args.port)
    display_host = "127.0.0.1" if args.host in ("0.0.0.0", "::", "") else args.host
    print(f"[GHWT_Factory GUI] Hardware Deck live at http://{display_host}:{args.port}")
    if args.host in ("0.0.0.0", "::", ""):
        net = app.get_lan_network_info()
        print("[GHWT_Factory GUI] LAN update sharing ACTIVE (read-only code-only bundle).")
        for lan_url in net["lan_urls"]:
            print(f"[GHWT_Factory GUI]   LAN URL: {lan_url}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[GHWT_Factory GUI] Shutting down.")
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
