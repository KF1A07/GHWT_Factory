"""Package GHWT_Factory into a clean, portable ZIP archive ready to send to another Windows PC.

Automatically excludes:
- `.venv/` (not portable across PCs; rebuilt cleanly via Setup_First_Time.bat)
- Personal song files (`inbox/*`, `work/`, `ready_to_edit/`)
- Python caches (`__pycache__/`, `.pytest_cache/`, `*.pyc`)

Optionally includes `.cache/` (~2.5 GB of pre-downloaded Demucs + Hungarian WhisperX weights)
when `--include-models` is passed (great for USB / Google Drive offline sharing).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INCLUDE_ROOT_FILES = [
    ".env",
    ".gitignore",
    "AGENTS.md",
    "Create_Desktop_Shortcut.bat",
    "Export_Shareable_Zip.bat",
    "Launch_GHWT_Factory.bat",
    "MORNING_HANDOFF.md",
    "Publish_To_GitHub.bat",
    "README.txt",
    "Setup_First_Time.bat",
    "Share_LAN_Update.bat",
    "Update_From_GitHub.bat",
    "Update_From_LAN.bat",
    "Update_From_Zip.bat",
    "config.yaml",
    "constraints.txt",
    "gui_server.py",
    "launch_gui.py",
    "pytest.ini",
    "requirements.txt",
    "run_pipeline.py",
]

INCLUDE_DIRS = [
    "scripts",
    "gui",
    "tests",
    ".agents",
]

SKIP_DIR_NAMES = {"__pycache__", ".pytest_cache", ".venv", "blobs", "xet", "trees", ".locks", ".update_backups"}
SKIP_SUFFIXES = {".pyc", ".pyo", ".log", ".lock", ".incomplete"}
# Personal / local-only top-level directories that MUST NEVER be included in code-only bundles
FORBIDDEN_CODE_TOP_DIRS = frozenset({"inbox", "work", "ready_to_edit", "exports", ".venv", ".update_backups"})
# Local-only secret / state files that MUST NEVER be bundled into shareable ZIPs or LAN updates
FORBIDDEN_ROOT_FILES = frozenset(
    {
        ".ideas_sync.json",
        ".ideas_local.json",
        ".ideas_inbox.md",
        ".update_source",
        ".update_state.json",
    }
)
# Legacy / unused HuggingFace cache models that are no longer needed by the current pipeline
SKIP_CACHE_PREFIXES = ("models--jonatasgrosman--wav2vec2",)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(131072), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_bundle_files(root: Path = PROJECT_ROOT, include_models: bool = False) -> List[Path]:
    files: List[Path] = []
    for fname in INCLUDE_ROOT_FILES:
        if fname in FORBIDDEN_ROOT_FILES:
            continue
        p = root / fname
        if p.is_file():
            files.append(p)

    dirs_to_walk = list(INCLUDE_DIRS)
    if include_models and (root / ".cache").is_dir():
        dirs_to_walk.append(".cache")

    for dname in dirs_to_walk:
        dpath = root / dname
        if not dpath.is_dir():
            continue
        for item in sorted(dpath.rglob("*")):
            if not item.is_file():
                continue
            rel_parts = item.relative_to(root).parts
            if rel_parts and rel_parts[0] in FORBIDDEN_CODE_TOP_DIRS:
                continue
            if not include_models and rel_parts and rel_parts[0] == ".cache":
                continue
            if any(part in SKIP_DIR_NAMES for part in rel_parts):
                continue
            if any(part.startswith(SKIP_CACHE_PREFIXES) for part in rel_parts):
                continue
            if item.suffix.lower() in SKIP_SUFFIXES:
                continue
            files.append(item)

    return files


def compute_bundle_signature(root: Path = PROJECT_ROOT, include_models: bool = False) -> Tuple[Tuple[str, int, int], ...]:
    """Fast mtime+size signature across bundle files for cheap HTTP cache validation."""
    sig: List[Tuple[str, int, int]] = []
    for f in collect_bundle_files(root=root, include_models=include_models):
        try:
            st = f.stat()
            sig.append((f.relative_to(root).as_posix(), int(st.st_mtime_ns), int(st.st_size)))
        except OSError:
            continue
    return tuple(sig)


def build_bundle_manifest(root: Path = PROJECT_ROOT, include_models: bool = False) -> Dict[str, Any]:
    """Build deterministic SHA-256 manifest metadata for a shareable/update bundle."""
    files = collect_bundle_files(root=root, include_models=include_models)
    file_hashes: Dict[str, str] = {}
    total_bytes = 0
    latest_mtime = 0.0

    for f in files:
        rel = f.relative_to(root).as_posix()
        st = f.stat()
        total_bytes += int(st.st_size)
        latest_mtime = max(latest_mtime, float(st.st_mtime))
        file_hashes[rel] = _sha256_file(f)

    master = hashlib.sha256()
    for rel in sorted(file_hashes):
        master.update(f"{rel}:{file_hashes[rel]}\n".encode("utf-8"))
    full_hash = master.hexdigest()

    return {
        "schema_version": 1,
        "app": "GHWT_Factory",
        "version_hash": full_hash[:12],
        "full_hash": full_hash,
        "requirements_hash": file_hashes.get("requirements.txt", ""),
        "constraints_hash": file_hashes.get("constraints.txt", ""),
        "file_count": len(file_hashes),
        "total_bytes": total_bytes,
        "latest_mtime": round(latest_mtime, 3),
        "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "files": file_hashes,
    }


def _write_bundle_to_zip(
    zf: zipfile.ZipFile,
    files: List[Path],
    root: Path,
    include_models: bool,
    manifest: Dict[str, Any] | None = None,
    show_progress: bool = False,
) -> None:
    import json

    total_bytes = sum(f.stat().st_size for f in files)
    written_bytes = 0
    last_pct = -1

    for idx, f in enumerate(files, start=1):
        arcname = f"GHWT_Factory/{f.relative_to(root).as_posix()}"
        # Compress code/text files even when weights are stored uncompressed for speed
        f_comp = zipfile.ZIP_STORED if (".cache" in f.parts) else zipfile.ZIP_DEFLATED
        zf.write(f, arcname=arcname, compress_type=f_comp)
        written_bytes += f.stat().st_size
        if show_progress and total_bytes > 0:
            pct = min(100, int((written_bytes * 100) / total_bytes))
            if pct >= last_pct + 5 or idx == len(files):
                last_pct = pct
                print(
                    f"  [{pct:3d}%] {idx}/{len(files)} files "
                    f"({written_bytes / (1024 * 1024):.1f} / {total_bytes / (1024 * 1024):.1f} MB)",
                    flush=True,
                )
    if manifest is not None and not include_models:
        zf.writestr(
            "GHWT_Factory/update_manifest.json",
            json.dumps(manifest, indent=2, ensure_ascii=False),
            compress_type=zipfile.ZIP_DEFLATED,
        )
    # Ensure empty inbox/ & exports/ directories exist inside the archive
    zf.writestr("GHWT_Factory/inbox/.gitkeep", "")
    zf.writestr("GHWT_Factory/exports/.gitkeep", "")


def build_shareable_zip_bytes(
    root: Path = PROJECT_ROOT,
    include_models: bool = False,
) -> Tuple[bytes, Dict[str, Any]]:
    """Build a clean code-only update ZIP completely in memory and return (zip_bytes, manifest)."""
    files = collect_bundle_files(root=root, include_models=include_models)
    manifest = build_bundle_manifest(root=root, include_models=include_models)
    buf = io.BytesIO()
    comp = zipfile.ZIP_STORED if include_models else zipfile.ZIP_DEFLATED
    with zipfile.ZipFile(buf, "w", compression=comp, allowZip64=True) as zf:
        _write_bundle_to_zip(zf, files, root=root, include_models=include_models, manifest=manifest, show_progress=False)
    data = buf.getvalue()
    manifest["zip_bytes"] = len(data)
    return data, manifest


def build_shareable_zip(
    out_zip: Path,
    root: Path = PROJECT_ROOT,
    include_models: bool = False,
    show_progress: bool = False,
) -> Path:
    files = collect_bundle_files(root=root, include_models=include_models)
    manifest = None if include_models else build_bundle_manifest(root=root, include_models=False)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    comp = zipfile.ZIP_STORED if include_models else zipfile.ZIP_DEFLATED

    with zipfile.ZipFile(out_zip, "w", compression=comp, allowZip64=True) as zf:
        _write_bundle_to_zip(zf, files, root=root, include_models=include_models, manifest=manifest, show_progress=show_progress)

    return out_zip


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a clean shareable GHWT_Factory ZIP bundle")
    parser.add_argument("--include-models", action="store_true", help="Include .cache/ (~2.5 GB AI weights) for offline sharing")
    parser.add_argument("--output", type=Path, default=None, help="Output ZIP file path")
    parser.add_argument("--dry-run", action="store_true", help="List file count and total size without writing ZIP")
    args = parser.parse_args()

    files = collect_bundle_files(include_models=args.include_models)
    total_bytes = sum(f.stat().st_size for f in files)

    if args.dry_run:
        print(f"[export_bundle] Dry-run: {len(files)} files ({total_bytes / 1024:.1f} KB uncompressed)")
        return 0

    default_name = "GHWT_Factory_Offline_Full.zip" if args.include_models else "GHWT_Factory_Light.zip"
    out_path = args.output or (PROJECT_ROOT / default_name)
    build_shareable_zip(out_path, include_models=args.include_models, show_progress=True)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[export_bundle] Created: {out_path} ({len(files)} files, {size_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
