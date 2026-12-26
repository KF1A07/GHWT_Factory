"""GHWT_Factory — Autonomous, crash-resumable CLI pipeline runner.

Usage:
    python run_pipeline.py                          # Process all songs in inbox/
    python run_pipeline.py --song <slug>            # Process a single song
    python run_pipeline.py --check                  # Dry-run environment & inbox validation
    python run_pipeline.py --song <slug> --force    # Re-run all stages from scratch
    python run_pipeline.py --song <slug> --skip-gpu-models  # Fast CPU-only mode (CI/tests)
    python run_pipeline.py --repair                 # Check and repair every finished song
    python run_pipeline.py --repair --song <slug>   # Check and repair one finished song
    python run_pipeline.py --quality                # Only check finished songs, change nothing

Every conversion ends with the same self-check and repair (scripts/self_repair.py).

VRAM Safety:
    Every stage runs sequentially in its own child Python subprocess so CUDA
    allocations are 100% reclaimed by the OS between Demucs (Stage 01) and
    WhisperX (Stage 03).
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.common import (
    AUDIO_EXTENSIONS,
    STAGE_ORDER,
    bootstrap_env,
    get_cuda_info,
    is_stage_done,
    load_config,
    load_manifest,
    quality_state,
    resolve_paths,
)

STAGE_SCRIPTS: Dict[str, Tuple[str, bool]] = {
    # stage_name: (script_filename, supports_skip_gpu_flag)
    "00_intake": ("00_intake.py", False),
    "01_stems_and_tempo": ("01_stems_and_tempo.py", True),
    "02_chart_instruments": ("02_chart_instruments.py", False),
    "03_chart_vocals": ("03_chart_vocals.py", True),
    "04_merge_and_validate": ("04_merge_and_validate.py", False),
    "05_build_reaper": ("05_build_reaper.py", False),
}


def discover_inbox_songs(inbox_dir: Path, single_song: Optional[str] = None) -> List[str]:
    """Return sorted list of song slugs inside inbox/."""
    if not inbox_dir.exists():
        return []
    if single_song:
        target = inbox_dir / single_song
        if not target.exists() or not target.is_dir():
            raise FileNotFoundError(f"Requested song folder not found in inbox: {target}")
        return [single_song]
    slugs = [
        p.name
        for p in sorted(inbox_dir.iterdir())
        if p.is_dir() and not p.name.startswith(".")
    ]
    return slugs


def _has_audio_file(song_dir: Path) -> Optional[Path]:
    for ext in AUDIO_EXTENSIONS:
        p = song_dir / f"audio{ext}"
        if p.exists():
            return p
    for child in sorted(song_dir.iterdir()):
        if child.is_file() and child.suffix.lower() in AUDIO_EXTENSIONS:
            return child
    return None


def run_check(config_path: Optional[Path] = None, single_song: Optional[str] = None) -> int:
    """Dry-run validation of environment, GPU, cache paths, ffmpeg, and inbox songs."""
    env_vars = bootstrap_env(PROJECT_ROOT)
    cfg = load_config(config_path)
    paths = resolve_paths(cfg, PROJECT_ROOT)
    cuda = get_cuda_info()

    print("=== GHWT_Factory Environment Check ===")
    print(f"Python:      {sys.version.split()[0]} ({sys.executable})")
    print(f"FFmpeg:      {shutil.which('ffmpeg') or 'NOT FOUND'}")
    print(f"HF_HOME:     {env_vars['HF_HOME']}")
    print(f"TORCH_HOME:  {env_vars['TORCH_HOME']}")
    print(f"CUDA:        available={cuda.get('cuda_available')} | device={cuda.get('device_name')} | cap={cuda.get('compute_capability')}")

    for pkg in ("mido", "pretty_midi", "librosa", "soundfile", "pydantic", "demucs", "whisperx", "basic_pitch"):
        try:
            mod = __import__(pkg)
            ver = getattr(mod, "__version__", "installed")
            print(f"  pkg {pkg:12s}: {ver}")
        except Exception:
            print(f"  pkg {pkg:12s}: not installed (optional/fallback active)")

    print("\n=== Inbox Inspection ===")
    slugs = discover_inbox_songs(paths["inbox"], single_song=single_song)
    if not slugs:
        print(f"No song folders found in {paths['inbox']}.")
        return 0

    problems = 0
    for slug in slugs:
        sdir = paths["inbox"] / slug
        audio = _has_audio_file(sdir)
        manifest = load_manifest(paths["work"], slug)
        done_count = sum(1 for st in STAGE_ORDER if is_stage_done(manifest, st))
        status_str = f"audio={audio.name}" if audio else "MISSING AUDIO"
        if not audio:
            problems += 1
        print(f"  - {slug}: {status_str} | lyrics={(sdir / 'lyrics.txt').exists()} | chords={(sdir / 'chords.txt').exists()} | instruments.mid={(sdir / 'instruments.mid').exists()} | stages_done={done_count}/{len(STAGE_ORDER)}")

    return 1 if problems else 0


def run_self_check(
    slug: str,
    config_path: Optional[Path] = None,
    repair: bool = True,
    skip_gpu_models: bool = False,
    force: bool = False,
) -> bool:
    """Check a finished song against its recording (and repair it) in its own process."""
    cmd = [sys.executable, str(PROJECT_ROOT / "scripts" / "self_repair.py"), "--song", slug]
    if config_path is not None:
        cmd.extend(["--config", str(config_path.resolve())])
    for wanted, flag in ((not repair, "--check-only"), (skip_gpu_models, "--skip-gpu-models"), (force, "--force")):
        if wanted:
            cmd.append(flag)
    sys.stdout.flush()
    return subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=False).returncode == 0


def run_self_checks(
    config_path: Optional[Path] = None,
    single_song: Optional[str] = None,
    repair: bool = True,
    skip_gpu_models: bool = False,
    force: bool = False,
) -> int:
    """Self-check one song, or every finished song that changed or was made by an older version."""
    bootstrap_env(PROJECT_ROOT)
    paths = resolve_paths(load_config(config_path), PROJECT_ROOT)
    ready = paths["ready_to_edit"]
    slugs = [single_song] if single_song else sorted(p.name for p in ready.iterdir() if p.is_dir()) if ready.is_dir() else []
    failed = []
    for slug in slugs:
        state = quality_state(paths, slug)
        if state == "none" or not (paths["work"] / slug / "blueprint.json").is_file():
            print(f"[self_check] {slug}: no finished chart yet, convert it first.")
            failed += [slug] if single_song else []
        elif state == "current" and repair and not single_song and not force:
            print(f"[self_check] {slug}: already checked by this version, nothing changed since.")
        elif not run_self_check(slug, config_path, repair, skip_gpu_models, force):
            print(f"  [FAIL] Self-check of '{slug}' stopped with an error; the song itself was not changed.")
            failed.append(slug)
    return 1 if failed else 0


def run_song_pipeline(
    slug: str,
    config_path: Optional[Path] = None,
    force: bool = False,
    skip_gpu_models: bool = False,
    max_retries: int = 2,
) -> bool:
    """Run all 6 stages sequentially in isolated subprocesses with manifest resume & retries."""
    bootstrap_env(PROJECT_ROOT)
    cfg = load_config(config_path)
    paths = resolve_paths(cfg, PROJECT_ROOT)
    work_dir = paths["work"]

    print(f"\n============================================================")
    print(f"[GHWT_Factory] Processing song: {slug}")
    print(f"============================================================")

    ran_any = False
    for stage_name in STAGE_ORDER:
        manifest = load_manifest(work_dir, slug)
        if not force and is_stage_done(manifest, stage_name, verify_artifacts=True):
            print(f"  [SKIP] {stage_name} (already done in manifest.json)")
            continue

        script_file, supports_skip_gpu = STAGE_SCRIPTS[stage_name]
        script_path = PROJECT_ROOT / "scripts" / script_file

        cmd = [sys.executable, str(script_path), "--song", slug]
        if config_path is not None:
            cmd.extend(["--config", str(config_path.resolve())])
        if skip_gpu_models and supports_skip_gpu:
            cmd.append("--skip-gpu-models")

        attempts = max(1, max_retries + 1)
        succeeded = False
        for attempt in range(1, attempts + 1):
            t0 = time.perf_counter()
            print(f"  [RUN ] {stage_name} (attempt {attempt}/{attempts})...")
            proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=False)
            dt = time.perf_counter() - t0
            if proc.returncode == 0:
                print(f"  [DONE] {stage_name} ({dt:.1f}s)")
                succeeded = ran_any = True
                break
            print(f"  [FAIL] {stage_name} exited with code {proc.returncode} ({dt:.1f}s)")

        if not succeeded:
            print(f"[GHWT_Factory] Aborting '{slug}' after failed stage '{stage_name}'.")
            return False

    # A chart nobody touched just now is only offered a check, never changed by surprise
    if ran_any:
        if not run_self_check(slug, config_path, skip_gpu_models=skip_gpu_models):
            print("  [WARN] The self-check stopped with an error. The song is usable but unchecked.")
    elif quality_state(paths, slug) != "current":
        print(f"  [NOTE] Not checked by this version yet. To check and repair: python run_pipeline.py --repair --song {slug}")

    ready_dir = paths["ready_to_edit"] / slug
    print(f"\n[GHWT_Factory] SUCCESS: '{slug}' is ready for REAPER editing at:")
    print(f"  Project: {ready_dir / f'{slug}.rpp'}")
    print(f"  MIDI:    {ready_dir / 'notes.mid'}")
    print(f"  Stems:   {ready_dir / 'stems'}")
    print(f"  QA:      {ready_dir / 'review_notes.md'}")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="GHWT_Factory — Local-First GHWT:DE Song Pipeline")
    parser.add_argument("--song", default=None, help="Process only a specific song slug in inbox/")
    parser.add_argument("--check", action="store_true", help="Dry-run check of environment and inbox/")
    parser.add_argument("--force", action="store_true", help="Re-run all stages even if marked done")
    parser.add_argument(
        "--skip-gpu-models",
        action="store_true",
        help="Skip Demucs & WhisperX GPU inference (fast deterministic CPU fallback)",
    )
    parser.add_argument("--repair", action="store_true", help="Check finished songs against their recording and repair weak parts")
    parser.add_argument("--quality", action="store_true", help="Only check finished songs; change nothing")
    parser.add_argument("--max-retries", type=int, default=2, help="Retries per stage on failure (default: 2)")
    parser.add_argument("--config", type=Path, default=None, help="Optional path to config.yaml")
    args = parser.parse_args()

    if args.check:
        return run_check(config_path=args.config, single_song=args.song)

    if args.repair or args.quality:
        return run_self_checks(args.config, args.song, args.repair, args.skip_gpu_models, args.force)

    bootstrap_env(PROJECT_ROOT)
    cfg = load_config(args.config)
    paths = resolve_paths(cfg, PROJECT_ROOT)
    slugs = discover_inbox_songs(paths["inbox"], single_song=args.song)
    if not slugs:
        print(f"No song folders found in {paths['inbox']}. Drop a song into inbox/<slug>/ and re-run.")
        return 0

    all_ok = True
    for slug in slugs:
        ok = run_song_pipeline(
            slug=slug,
            config_path=args.config,
            force=args.force,
            skip_gpu_models=args.skip_gpu_models,
            max_retries=args.max_retries,
        )
        if not ok:
            all_ok = False
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
