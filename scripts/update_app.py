"""Safe in-place updater for GHWT_Factory (Same WiFi/LAN + Offline/USB ZIP).

Updates code, GUI, scripts, tests, batch launchers, and requirements/constraints
WITHOUT touching personal songs (`inbox/`, `work/`, `ready_to_edit/`, `exports/`),
the local Python environment (`.venv/`), AI models (`.cache/`), or existing user
overrides in `config.yaml` and `.env`.

Only invokes `pip install` when the SHA-256 hash of `requirements.txt` (or
`constraints.txt`) actually changed.
"""

from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Dict, List, Optional, Tuple

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GITHUB_REPO = "KF1A07/GHWT_Factory"
DEFAULT_GITHUB_BRANCH = "main"
UPDATE_SOURCE_FILE = ".update_source"
UPDATE_STATE_FILE = ".update_state.json"
BACKUP_ROOT_DIR = ".update_backups"
MAX_BACKUP_SNAPSHOTS = 5

PROTECTED_TOP_DIRS = frozenset(
    {"inbox", "work", "ready_to_edit", "exports", ".venv", ".cache", ".git", ".claude", "OTHER", BACKUP_ROOT_DIR}
)
PROTECTED_EXACT_FILES = frozenset(
    {
        UPDATE_SOURCE_FILE,
        UPDATE_STATE_FILE,
        "update_manifest.json",
        ".ideas_sync.json",
        ".ideas_local.json",
        ".ideas_inbox.md",
    }
)
PRESERVE_IF_EXISTS = frozenset({".env"})
SKIP_DIR_NAMES = frozenset({"__pycache__", ".pytest_cache", ".locks"})
SKIP_SUFFIXES = frozenset({".pyc", ".pyo", ".log", ".lock", ".incomplete"})


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    if not path.is_file():
        return ""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(131072), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_server_url(raw: str) -> str:
    url = raw.strip().rstrip("/")
    if not url:
        return ""
    if not url.lower().startswith(("http://", "https://")):
        url = f"http://{url}"
    # Append default port if omitted and no explicit port present
    host_part = url.split("://", 1)[1].split("/", 1)[0]
    if ":" not in host_part and not host_part.startswith("["):
        url = f"{url}:7860"
    return url.rstrip("/")


def load_saved_update_source(app_root: Path = PROJECT_ROOT) -> str:
    src_file = app_root / UPDATE_SOURCE_FILE
    if not src_file.is_file():
        return ""
    try:
        for line in src_file.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                return normalize_server_url(s)
    except OSError:
        pass
    return ""


def save_update_source(url: str, app_root: Path = PROJECT_ROOT) -> Path:
    src_file = app_root / UPDATE_SOURCE_FILE
    clean = normalize_server_url(url)
    src_file.write_text(f"{clean}\n", encoding="utf-8")
    return src_file


def load_local_update_state(app_root: Path = PROJECT_ROOT) -> Dict[str, Any]:
    p = app_root / UPDATE_STATE_FILE
    if not p.is_file():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, ValueError):
        return {}


def save_local_update_state(state: Dict[str, Any], app_root: Path = PROJECT_ROOT) -> None:
    p = app_root / UPDATE_STATE_FILE
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)


def get_local_lan_ips() -> List[str]:
    """Return non-loopback IPv4 addresses on this machine, prioritizing private LAN ranges."""
    candidates: set[str] = set()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            candidates.add(s.getsockname()[0])
    except OSError:
        pass
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            ip = info[4][0]
            if ip:
                candidates.add(ip)
    except OSError:
        pass

    valid: List[str] = []
    for ip in candidates:
        try:
            addr = ipaddress.IPv4Address(ip)
        except ipaddress.AddressValueError:
            continue
        if addr.is_loopback or addr.is_link_local or addr.is_unspecified or addr.is_multicast:
            continue
        valid.append(ip)

    def _sort_key(ip: str) -> Tuple[int, str]:
        if ip.startswith("192.168."):
            return (0, ip)
        if ip.startswith("10."):
            return (1, ip)
        if ip.startswith("172."):
            return (2, ip)
        return (3, ip)

    return sorted(set(valid), key=_sort_key)


def fetch_lan_update_info(base_url: str, timeout: float = 2.0) -> Optional[Dict[str, Any]]:
    url = normalize_server_url(base_url)
    if not url:
        return None
    try:
        with urllib.request.urlopen(f"{url}/api/lan_update/info", timeout=timeout) as resp:
            if resp.status != 200:
                return None
            data = json.loads(resp.read().decode("utf-8"))
            if isinstance(data, dict) and data.get("app") == "GHWT_Factory" and data.get("bundle_url"):
                data["_base_url"] = url
                return data
    except Exception:
        return None
    return None


def discover_lan_hosts(
    port: int = 7860,
    timeout: float = 0.35,
    max_workers: int = 48,
    include_self: bool = False,
) -> List[Dict[str, Any]]:
    """Scan local /24 subnet(s) concurrently for a GHWT_Factory server sharing LAN updates."""
    local_ips = get_local_lan_ips()
    local_set = set(local_ips)
    subnets: List[str] = []
    for ip in local_ips:
        parts = ip.split(".")
        if len(parts) == 4:
            prefix = ".".join(parts[:3])
            if prefix not in subnets:
                subnets.append(prefix)

    targets: List[str] = []
    for prefix in subnets:
        for host_octet in range(1, 255):
            cand_ip = f"{prefix}.{host_octet}"
            if not include_self and cand_ip in local_set:
                continue
            targets.append(f"http://{cand_ip}:{int(port)}")

    found: List[Dict[str, Any]] = []
    if not targets:
        return found

    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(targets)))) as pool:
        futs = {pool.submit(fetch_lan_update_info, url, timeout): url for url in targets}
        for fut in as_completed(futs):
            info = fut.result()
            if info is not None:
                found.append(info)

    found.sort(key=lambda d: str(d.get("_base_url", "")))
    return found


def download_lan_bundle(base_url: str, dest_zip: Path, timeout: float = 30.0) -> Path:
    url = normalize_server_url(base_url)
    dest_zip.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(f"{url}/api/lan_update/bundle.zip", method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if resp.status != 200:
            raise RuntimeError(f"Server returned HTTP {resp.status} while downloading update bundle.")
        with dest_zip.open("wb") as out_f:
            shutil.copyfileobj(resp, out_f)
    return dest_zip


def normalize_github_repo(raw: str) -> str:
    """Normalize a GitHub repo spec (`owner/repo` or `https://github.com/owner/repo(.git)`) -> `owner/repo`."""
    s = str(raw or "").strip().rstrip("/")
    if not s:
        return DEFAULT_GITHUB_REPO
    for prefix in ("https://github.com/", "http://github.com/", "github.com/"):
        if s.lower().startswith(prefix):
            s = s[len(prefix) :]
            break
    if s.lower().endswith(".git"):
        s = s[:-4]
    parts = [p for p in s.split("/") if p]
    if len(parts) < 2:
        raise ValueError(f"Invalid GitHub repository spec (expected owner/repo): {raw!r}")
    return f"{parts[0]}/{parts[1]}"


def _github_headers(token: Optional[str] = None) -> Dict[str, str]:
    import os

    headers = {
        "User-Agent": "GHWT_Factory-Updater/1.0",
        "Accept": "application/vnd.github+json",
    }
    tok = (token or os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or "").strip()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    return headers


def get_local_git_sha(app_root: Path = PROJECT_ROOT) -> str:
    """Return local git HEAD SHA if `app_root` is a git checkout, else saved `.update_state.json` GitHub SHA."""
    if (app_root / ".git").exists() and shutil.which("git"):
        try:
            proc = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=str(app_root),
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            sha = (proc.stdout or "").strip()
            if proc.returncode == 0 and len(sha) >= 7:
                return sha
        except Exception:
            pass
    st = load_local_update_state(app_root)
    return str(st.get("installed_github_sha") or "").strip()


def fetch_github_latest_commit(
    repo: str = DEFAULT_GITHUB_REPO,
    branch: str = DEFAULT_GITHUB_BRANCH,
    *,
    timeout: float = 8.0,
    token: Optional[str] = None,
) -> Dict[str, Any]:
    """Query GitHub REST API for the latest commit on `repo` / `branch`."""
    clean_repo = normalize_github_repo(repo)
    clean_branch = str(branch or DEFAULT_GITHUB_BRANCH).strip() or DEFAULT_GITHUB_BRANCH
    api_url = f"https://api.github.com/repos/{clean_repo}/commits/{clean_branch}"
    req = urllib.request.Request(api_url, headers=_github_headers(token), method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if resp.status != 200:
            raise RuntimeError(f"GitHub API returned HTTP {resp.status} for {clean_repo}@{clean_branch}")
        payload = json.loads(resp.read().decode("utf-8"))
    sha = str(payload.get("sha") or "")
    commit_obj = payload.get("commit") if isinstance(payload.get("commit"), dict) else {}
    committer = commit_obj.get("committer") if isinstance(commit_obj.get("committer"), dict) else {}
    msg = str(commit_obj.get("message") or "").splitlines()[0].strip() if commit_obj.get("message") else ""
    return {
        "repo": clean_repo,
        "branch": clean_branch,
        "sha": sha,
        "short_sha": sha[:7] if sha else "",
        "message": msg,
        "committed_at": str(committer.get("date") or ""),
        "html_url": str(payload.get("html_url") or f"https://github.com/{clean_repo}"),
        "repo_url": f"https://github.com/{clean_repo}",
        "zip_url": f"https://codeload.github.com/{clean_repo}/zip/refs/heads/{clean_branch}",
    }


def download_github_archive(
    repo: str = DEFAULT_GITHUB_REPO,
    branch: str = DEFAULT_GITHUB_BRANCH,
    dest_zip: Path = Path("github_update.zip"),
    *,
    timeout: float = 60.0,
    token: Optional[str] = None,
) -> Path:
    """Download the branch source ZIP archive from GitHub (works without git installed)."""
    clean_repo = normalize_github_repo(repo)
    clean_branch = str(branch or DEFAULT_GITHUB_BRANCH).strip() or DEFAULT_GITHUB_BRANCH
    dest_zip.parent.mkdir(parents=True, exist_ok=True)
    # Use API zipball when authenticated (works on private repos too), codeload for public fast path
    headers = _github_headers(token)
    if "Authorization" in headers:
        url = f"https://api.github.com/repos/{clean_repo}/zipball/{clean_branch}"
    else:
        url = f"https://codeload.github.com/{clean_repo}/zip/refs/heads/{clean_branch}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if resp.status != 200:
            raise RuntimeError(f"GitHub returned HTTP {resp.status} while downloading {clean_repo}@{clean_branch}.")
        with dest_zip.open("wb") as out_f:
            shutil.copyfileobj(resp, out_f)
    return dest_zip


def check_github_update(
    app_root: Path = PROJECT_ROOT,
    *,
    repo: str = DEFAULT_GITHUB_REPO,
    branch: str = DEFAULT_GITHUB_BRANCH,
    timeout: float = 8.0,
    token: Optional[str] = None,
) -> Dict[str, Any]:
    """Compare local installed commit SHA against the latest commit on GitHub."""
    remote = fetch_github_latest_commit(repo=repo, branch=branch, timeout=timeout, token=token)
    local_sha = get_local_git_sha(app_root)
    remote_sha = remote["sha"]
    up_to_date = bool(local_sha and remote_sha and (remote_sha.startswith(local_sha) or local_sha.startswith(remote_sha)))
    return {
        "ok": True,
        "repo": remote["repo"],
        "branch": remote["branch"],
        "repo_url": remote["repo_url"],
        "local_sha": local_sha,
        "local_short_sha": local_sha[:7] if local_sha else "",
        "remote_sha": remote_sha,
        "remote_short_sha": remote["short_sha"],
        "remote_message": remote["message"],
        "remote_date": remote["committed_at"],
        "commit_url": remote["html_url"],
        "up_to_date": up_to_date,
        "update_available": not up_to_date,
    }


def update_from_github(
    app_root: Path = PROJECT_ROOT,
    *,
    repo: str = DEFAULT_GITHUB_REPO,
    branch: str = DEFAULT_GITHUB_BRANCH,
    force: bool = False,
    dry_run: bool = False,
    skip_pip: bool = False,
    pip_runner: Optional[Callable[[Path, bool], Tuple[bool, str]]] = None,
    token: Optional[str] = None,
) -> Dict[str, Any]:
    """Check GitHub, download branch ZIP if newer (or forced), and apply safely in-place."""
    status = check_github_update(app_root=app_root, repo=repo, branch=branch, token=token)
    if not force and status["up_to_date"]:
        return {
            "ok": True,
            "already_up_to_date": True,
            "dry_run": dry_run,
            "repo": status["repo"],
            "branch": status["branch"],
            "remote_sha": status["remote_sha"],
            "remote_short_sha": status["remote_short_sha"],
            "remote_message": status["remote_message"],
            "updated_files": [],
            "added_files": [],
            "unchanged_files": [],
            "preserved_files": [],
            "merged_config_keys": [],
            "backup_dir": None,
            "requirements_changed": False,
            "pip_ran": False,
            "pip_ok": True,
            "pip_output": "",
            "version_hash": status["remote_short_sha"],
        }

    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(prefix="ghwt_github_update_", suffix=".zip", delete=False) as tf:
            tmp_path = Path(tf.name)
        download_github_archive(status["repo"], status["branch"], tmp_path, token=token)
        res = apply_update_zip(
            tmp_path,
            app_root=app_root,
            dry_run=dry_run,
            skip_pip=skip_pip,
            pip_runner=pip_runner,
            source_label=f"github:{status['repo']}@{status['branch']}#{status['remote_short_sha']}",
            github_meta={
                "installed_github_sha": status["remote_sha"],
                "github_repo": status["repo"],
                "github_branch": status["branch"],
            },
        )
        res["already_up_to_date"] = False
        res["repo"] = status["repo"]
        res["branch"] = status["branch"]
        res["remote_sha"] = status["remote_sha"]
        res["remote_short_sha"] = status["remote_short_sha"]
        res["remote_message"] = status["remote_message"]
        if not res.get("version_hash"):
            res["version_hash"] = status["remote_short_sha"]
        return res
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def _detect_archive_top_prefix(zf: zipfile.ZipFile) -> Optional[str]:
    """Detect a single common wrapper directory (e.g. `GHWT_Factory/`, `GHWT_Factory-main/`) in a ZIP."""
    top_dirs: set[str] = set()
    has_root_file = False
    for info in zf.infolist():
        norm = info.filename.replace("\\", "/").lstrip("/")
        if not norm or norm.endswith("/"):
            continue
        parts = PurePosixPath(norm).parts
        if len(parts) == 1:
            has_root_file = True
            break
        top_dirs.add(parts[0])
    if not has_root_file and len(top_dirs) == 1:
        only_top = next(iter(top_dirs))
        if only_top not in PROTECTED_TOP_DIRS:
            return only_top
    return None


def _sanitize_archive_relpath(raw_name: str, strip_top_dir: Optional[str] = None) -> Optional[PurePosixPath]:
    """Validate zip member path, strip optional wrapper prefix, and reject unsafe/protected paths."""
    norm = raw_name.replace("\\", "/")
    if not norm or norm.endswith("/"):
        return None
    if norm.startswith("/") or (len(norm) >= 2 and norm[1] == ":"):
        raise ValueError(f"Unsafe absolute path in update ZIP: {raw_name!r}")

    parts = list(PurePosixPath(norm).parts)
    if any(p in ("..", "") for p in parts):
        raise ValueError(f"Unsafe path traversal in update ZIP: {raw_name!r}")

    if strip_top_dir and parts and parts[0] == strip_top_dir:
        parts = parts[1:]
    elif parts and parts[0] == "GHWT_Factory":
        parts = parts[1:]
    if not parts:
        return None

    top = parts[0]
    if top in PROTECTED_TOP_DIRS:
        return None
    if len(parts) == 1 and top in PROTECTED_EXACT_FILES:
        return None
    if any(p in SKIP_DIR_NAMES for p in parts):
        return None
    rel = PurePosixPath(*parts)
    if rel.suffix.lower() in SKIP_SUFFIXES:
        return None
    return rel


def _deep_merge_missing_keys(existing: Any, incoming: Any, prefix: str = "") -> Tuple[Any, List[str]]:
    """Return a copy of `existing` with ONLY missing keys copied from `incoming`."""
    if not isinstance(existing, dict) or not isinstance(incoming, dict):
        return existing, []
    merged = dict(existing)
    added_keys: List[str] = []
    for k, v in incoming.items():
        full_key = f"{prefix}.{k}" if prefix else str(k)
        if k not in merged:
            merged[k] = v
            added_keys.append(full_key)
        elif isinstance(merged[k], dict) and isinstance(v, dict):
            sub_merged, sub_added = _deep_merge_missing_keys(merged[k], v, prefix=full_key)
            if sub_added:
                merged[k] = sub_merged
                added_keys.extend(sub_added)
    return merged, added_keys


def _prune_old_backups(backup_root: Path, keep: int = MAX_BACKUP_SNAPSHOTS) -> None:
    if not backup_root.is_dir():
        return
    snaps = sorted([p for p in backup_root.iterdir() if p.is_dir()], key=lambda p: p.name)
    for old in snaps[:-keep] if len(snaps) > keep else []:
        shutil.rmtree(old, ignore_errors=True)


def _has_nvidia_gpu() -> bool:
    return shutil.which("nvidia-smi") is not None


def _default_pip_runner(app_root: Path, use_gpu: bool) -> Tuple[bool, str]:
    venv_py = app_root / ".venv" / "Scripts" / "python.exe"
    py_exe = str(venv_py) if venv_py.is_file() else sys.executable
    if use_gpu:
        cmd = [
            py_exe,
            "-m",
            "pip",
            "install",
            "-c",
            "constraints.txt",
            "--extra-index-url",
            "https://download.pytorch.org/whl/cu124",
            "-r",
            "requirements.txt",
        ]
    else:
        cmd = [
            py_exe,
            "-m",
            "pip",
            "install",
            "-r",
            "requirements.txt",
            "torch==2.6.0",
            "torchvision==0.21.0",
            "torchaudio==2.6.0",
            "setuptools<81",
            "ctranslate2==4.5.0",
        ]
    proc = subprocess.run(cmd, cwd=str(app_root), capture_output=True, text=True)
    out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    return proc.returncode == 0, out.strip()


def apply_update_zip(
    zip_path: Path,
    app_root: Path = PROJECT_ROOT,
    *,
    dry_run: bool = False,
    skip_pip: bool = False,
    pip_runner: Optional[Callable[[Path, bool], Tuple[bool, str]]] = None,
    source_label: str = "",
    github_meta: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Safely apply a GHWT_Factory code-only update ZIP over `app_root`.

    Preserves personal folders, `.venv/`, `.cache/`, `.env`, and user overrides
    in `config.yaml`. Only runs pip when `requirements.txt` or `constraints.txt`
    SHA-256 changes.
    """
    app_root = app_root.resolve()
    if not zip_path.is_file():
        raise FileNotFoundError(f"Update ZIP not found: {zip_path}")

    req_before = _sha256_file(app_root / "requirements.txt")
    con_before = _sha256_file(app_root / "constraints.txt")

    backup_stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    backup_dir = app_root / BACKUP_ROOT_DIR / backup_stamp

    updated_files: List[str] = []
    added_files: List[str] = []
    unchanged_files: List[str] = []
    preserved_files: List[str] = []
    merged_config_keys: List[str] = []
    manifest_info: Dict[str, Any] = {}
    backed_up_any = False

    def _backup_existing(target: Path, rel_posix: str) -> None:
        nonlocal backed_up_any
        if dry_run or not target.is_file():
            return
        dest = backup_dir / Path(*rel_posix.split("/"))
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(target, dest)
        backed_up_any = True

    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise zipfile.BadZipFile(f"Corrupted file inside update ZIP: {bad}")

        top_prefix = _detect_archive_top_prefix(zf)

        # Read embedded update_manifest.json if present
        for info in zf.infolist():
            norm = info.filename.replace("\\", "/")
            if norm in (
                "GHWT_Factory/update_manifest.json",
                "update_manifest.json",
                f"{top_prefix}/update_manifest.json" if top_prefix else "",
            ):
                try:
                    manifest_info = json.loads(zf.read(info).decode("utf-8"))
                except Exception:
                    manifest_info = {}
                break

        for info in zf.infolist():
            rel = _sanitize_archive_relpath(info.filename, strip_top_dir=top_prefix)
            if rel is None:
                continue
            rel_posix = rel.as_posix()
            target = (app_root / Path(*rel.parts)).resolve()
            if not str(target).startswith(str(app_root)):
                raise ValueError(f"Zip entry escapes app root: {info.filename!r}")

            incoming_bytes = zf.read(info)

            # Never overwrite existing .env on the target PC
            if rel_posix in PRESERVE_IF_EXISTS and target.is_file():
                preserved_files.append(rel_posix)
                continue

            # Preserve all existing user overrides in config.yaml; merge only brand-new missing keys
            if rel_posix == "config.yaml" and target.is_file():
                try:
                    existing_cfg = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
                    incoming_cfg = yaml.safe_load(incoming_bytes.decode("utf-8")) or {}
                    merged_cfg, added_keys = _deep_merge_missing_keys(existing_cfg, incoming_cfg)
                except Exception:
                    preserved_files.append(rel_posix)
                    continue

                if not added_keys:
                    preserved_files.append(rel_posix)
                    continue

                _backup_existing(target, rel_posix)
                if not dry_run:
                    target.write_text(
                        yaml.safe_dump(merged_cfg, sort_keys=False, allow_unicode=True),
                        encoding="utf-8",
                    )
                merged_config_keys = added_keys
                updated_files.append(rel_posix)
                continue

            if target.is_file():
                old_hash = _sha256_file(target)
                new_hash = _sha256_bytes(incoming_bytes)
                if old_hash == new_hash:
                    unchanged_files.append(rel_posix)
                    continue
                _backup_existing(target, rel_posix)
                if not dry_run:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(incoming_bytes)
                updated_files.append(rel_posix)
            else:
                if not dry_run:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(incoming_bytes)
                added_files.append(rel_posix)

    req_after = _sha256_file(app_root / "requirements.txt")
    con_after = _sha256_file(app_root / "constraints.txt")
    if dry_run:
        # In dry-run, compare against manifest hashes if present
        if manifest_info.get("requirements_hash"):
            req_after = str(manifest_info["requirements_hash"])
        if manifest_info.get("constraints_hash"):
            con_after = str(manifest_info["constraints_hash"])

    requirements_changed = (req_before != req_after) or (con_before != con_after)
    pip_ran = False
    pip_ok = True
    pip_output = ""

    if requirements_changed and not skip_pip and not dry_run:
        runner = pip_runner or _default_pip_runner
        pip_ran = True
        pip_ok, pip_output = runner(app_root, _has_nvidia_gpu())

    if backed_up_any and not dry_run:
        _prune_old_backups(app_root / BACKUP_ROOT_DIR, keep=MAX_BACKUP_SNAPSHOTS)

    version_hash = str(manifest_info.get("version_hash") or (github_meta or {}).get("installed_github_sha", "")[:7] or "")
    if not dry_run:
        prev_state = load_local_update_state(app_root)
        state_payload = {
            **prev_state,
            "installed_version_hash": version_hash,
            "requirements_hash": req_after,
            "constraints_hash": con_after,
            "updated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "source": source_label or str(zip_path),
            "updated_count": len(updated_files),
            "added_count": len(added_files),
            "pip_ran": pip_ran,
            "pip_ok": pip_ok,
        }
        if github_meta:
            state_payload.update(github_meta)
        save_local_update_state(state_payload, app_root=app_root)

    return {
        "ok": pip_ok,
        "dry_run": dry_run,
        "version_hash": version_hash,
        "updated_files": updated_files,
        "added_files": added_files,
        "unchanged_files": unchanged_files,
        "preserved_files": preserved_files,
        "merged_config_keys": merged_config_keys,
        "backup_dir": str(backup_dir) if backed_up_any else None,
        "requirements_changed": requirements_changed,
        "pip_ran": pip_ran,
        "pip_ok": pip_ok,
        "pip_output": pip_output,
    }


def _print_result(res: Dict[str, Any]) -> None:
    prefix = "[DRY-RUN] " if res.get("dry_run") else ""
    ver = res.get("version_hash") or "custom-zip"
    print(f"\n{prefix}GHWT_Factory update complete (version: {ver})")
    print(f"  Updated files   : {len(res['updated_files'])}")
    print(f"  Added files     : {len(res['added_files'])}")
    print(f"  Unchanged files : {len(res['unchanged_files'])}")
    if res["preserved_files"]:
        print(f"  Preserved local : {', '.join(res['preserved_files'])}")
    if res["merged_config_keys"]:
        print(f"  New config keys : {', '.join(res['merged_config_keys'])}")
    if res["backup_dir"]:
        print(f"  Backup saved to : {res['backup_dir']}")
    if res["requirements_changed"]:
        if res["pip_ran"]:
            status = "OK" if res["pip_ok"] else "FAILED"
            print(f"  Dependencies    : requirements.txt changed -> pip install {status}")
            if not res["pip_ok"] and res["pip_output"]:
                print(res["pip_output"])
        else:
            print("  Dependencies    : requirements.txt changed (pip skipped)")
    else:
        print("  Dependencies    : unchanged (pip install skipped — .venv & .cache untouched!)")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Safely update GHWT_Factory from GitHub, LAN host, or local ZIP.")
    parser.add_argument("target", nargs="?", default="", help="Optional host URL (http://192.168.x.x:7860) or path to .zip")
    parser.add_argument("--github", nargs="?", const=DEFAULT_GITHUB_REPO, default="", help=f"Update from GitHub repo (default: {DEFAULT_GITHUB_REPO})")
    parser.add_argument("--check-github", action="store_true", help="Check GitHub for newer commits without modifying files")
    parser.add_argument("--branch", default=DEFAULT_GITHUB_BRANCH, help=f"GitHub branch name (default: {DEFAULT_GITHUB_BRANCH})")
    parser.add_argument("--url", default="", help="Host PC LAN URL serving /api/lan_update/*")
    parser.add_argument("--zip", dest="zip_path", default="", help="Path to local/USB/shared GHWT_Factory_Light.zip")
    parser.add_argument("--discover", action="store_true", help="Auto-scan the local WiFi/LAN for a host PC")
    parser.add_argument("--port", type=int, default=7860, help="LAN discovery port (default: 7860)")
    parser.add_argument("--force", action="store_true", help="Apply update even if version hash already matches")
    parser.add_argument("--dry-run", action="store_true", help="Show what would change without modifying files")
    parser.add_argument("--skip-pip", action="store_true", help="Skip pip install even if requirements.txt changed")
    parser.add_argument("--non-interactive", action="store_true", help="Do not prompt on stdin")
    args = parser.parse_args(argv)

    app_root = PROJECT_ROOT

    # Mode 0: GitHub check / update (works on any PC with internet, zero git required!)
    if args.check_github:
        repo = args.github or DEFAULT_GITHUB_REPO
        try:
            st = check_github_update(app_root=app_root, repo=repo, branch=args.branch)
        except Exception as exc:
            print(f"[ERROR] GitHub check failed for {repo}@{args.branch}: {exc}")
            return 1
        print(f"GitHub Repo : {st['repo']} ({st['branch']})")
        print(f"Local SHA   : {st['local_short_sha'] or '(not tracked yet)'}")
        print(f"Latest SHA  : {st['remote_short_sha']}  ({st['remote_date']})")
        if st["remote_message"]:
            print(f"Commit Msg  : {st['remote_message']}")
        print("Status      :", "Up to date!" if st["up_to_date"] else "Update available!")
        return 0

    if args.github:
        try:
            print(f"Checking GitHub ({args.github} @ {args.branch}) ...")
            res = update_from_github(
                app_root=app_root,
                repo=args.github,
                branch=args.branch,
                force=args.force,
                dry_run=args.dry_run,
                skip_pip=args.skip_pip,
            )
        except Exception as exc:
            print(f"[ERROR] GitHub update failed: {exc}")
            return 1
        if res.get("already_up_to_date"):
            print(f"Already up to date with GitHub! ({res['repo']}@{res['branch']} #{res['remote_short_sha']})")
            if res.get("remote_message"):
                print(f"  Latest commit: {res['remote_message']}")
            return 0
        _print_result(res)
        if res.get("remote_message"):
            print(f"  GitHub commit   : {res['remote_short_sha']} — {res['remote_message']}")
        print("\nNext step: Restart GHWT_Factory using Launch_GHWT_Factory.bat to load updates.")
        return 0 if res["ok"] else 1

    raw_zip = args.zip_path.strip()
    raw_url = args.url.strip()

    if args.target.strip():
        t = args.target.strip().strip('"')
        if t.lower().startswith(("http://", "https://")) and not raw_url:
            raw_url = t
        elif t.lower().endswith(".zip") and not raw_zip:
            raw_zip = t
        elif not raw_url and not raw_zip:
            if Path(t).is_file():
                raw_zip = t
            else:
                raw_url = t

    # Mode 1: Offline / USB / Network-share ZIP
    if raw_zip:
        zp = Path(raw_zip)
        if not zp.is_file():
            print(f"[ERROR] ZIP file not found: {zp}")
            return 1
        print(f"Applying offline update from ZIP: {zp}")
        res = apply_update_zip(
            zp,
            app_root=app_root,
            dry_run=args.dry_run,
            skip_pip=args.skip_pip,
            source_label=str(zp),
        )
        _print_result(res)
        return 0 if res["ok"] else 1

    # Mode 2: Explicit or saved LAN URL
    chosen_url = normalize_server_url(raw_url) if raw_url else ""
    info: Optional[Dict[str, Any]] = None

    if chosen_url:
        print(f"Checking host: {chosen_url} ...")
        info = fetch_lan_update_info(chosen_url, timeout=3.0)
        if info is None:
            print(f"[ERROR] Could not reach GHWT_Factory update host at {chosen_url}")
            print("Make sure the host PC is running Share_LAN_Update.bat on the same WiFi/LAN.")
            return 1
    elif not args.discover:
        saved = load_saved_update_source(app_root)
        if saved:
            print(f"Checking saved host ({UPDATE_SOURCE_FILE}): {saved} ...")
            info = fetch_lan_update_info(saved, timeout=2.0)
            if info is not None:
                chosen_url = saved
            else:
                print(f"[!] Saved host {saved} did not respond — scanning local WiFi/LAN...")

    # Mode 3: Auto-discover on LAN
    if info is None:
        print(f"Scanning local WiFi/LAN (port {args.port}) for a GHWT_Factory host...")
        hosts = discover_lan_hosts(port=args.port)
        if len(hosts) == 1:
            info = hosts[0]
            chosen_url = str(info["_base_url"])
            print(f"Found GHWT_Factory host at: {chosen_url} (version {info.get('version_hash', '?')})")
        elif len(hosts) > 1:
            print("Found multiple GHWT_Factory hosts:")
            for idx, h in enumerate(hosts, start=1):
                print(f"  [{idx}] {h['_base_url']} (v{h.get('version_hash', '?')}, {h.get('file_count', '?')} files)")
            if args.non_interactive:
                info = hosts[0]
                chosen_url = str(info["_base_url"])
            else:
                pick = input(f"Select host [1-{len(hosts)}, default 1]: ").strip()
                sel = int(pick) - 1 if pick.isdigit() and 1 <= int(pick) <= len(hosts) else 0
                info = hosts[sel]
                chosen_url = str(info["_base_url"])

    # Mode 4: Prompt user if still not found
    if info is None:
        if args.non_interactive:
            print("[ERROR] No GHWT_Factory LAN host found on this network.")
            return 1
        print()
        print("No LAN host found automatically.")
        print("  - Make sure the host PC ran Share_LAN_Update.bat (same WiFi/LAN).")
        print("  - Or paste the host URL (e.g. http://192.168.1.42:7860)")
        print("  - Or paste/drag a GHWT_Factory_Light.zip path (USB / shared folder).")
        entered = input("Host URL or ZIP path: ").strip().strip('"')
        if not entered:
            print("Cancelled.")
            return 1
        if entered.lower().endswith(".zip") or Path(entered).is_file():
            zp = Path(entered)
            res = apply_update_zip(zp, app_root=app_root, dry_run=args.dry_run, skip_pip=args.skip_pip, source_label=str(zp))
            _print_result(res)
            return 0 if res["ok"] else 1
        chosen_url = normalize_server_url(entered)
        info = fetch_lan_update_info(chosen_url, timeout=3.0)
        if info is None:
            print(f"[ERROR] Could not connect to {chosen_url}/api/lan_update/info")
            return 1

    local_state = load_local_update_state(app_root)
    remote_ver = str(info.get("version_hash") or "")
    local_ver = str(local_state.get("installed_version_hash") or "")
    if not args.force and remote_ver and remote_ver == local_ver:
        save_update_source(chosen_url, app_root=app_root)
        print(f"Already up to date! (version {remote_ver}, host {chosen_url})")
        return 0

    zip_kb = (int(info.get("zip_bytes") or 0) / 1024.0)
    print(
        f"Downloading update v{remote_ver or '?'} from {chosen_url} "
        f"({info.get('file_count', '?')} files, ~{zip_kb:.0f} KB)..."
    )
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(prefix="ghwt_lan_update_", suffix=".zip", delete=False) as tf:
            tmp_path = Path(tf.name)
        download_lan_bundle(chosen_url, tmp_path)
        save_update_source(chosen_url, app_root=app_root)
        res = apply_update_zip(
            tmp_path,
            app_root=app_root,
            dry_run=args.dry_run,
            skip_pip=args.skip_pip,
            source_label=chosen_url,
        )
        _print_result(res)
        print(f"  Saved host URL  : {chosen_url} -> {UPDATE_SOURCE_FILE}")
        print("\nNext step: Restart GHWT_Factory using Launch_GHWT_Factory.bat to load updates.")
        return 0 if res["ok"] else 1
    except urllib.error.URLError as exc:
        print(f"[ERROR] Download failed: {exc}")
        return 1
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
