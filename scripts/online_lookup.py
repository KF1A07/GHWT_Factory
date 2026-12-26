"""Online discovery, YouTube search/download, multi-API metadata/chord lookup, and song diagnostics.

Uses ONLY Python standard library + existing GHWT_Factory modules (`scripts.chord_analyzer`,
`scripts.common`, `scripts.00_intake`) — zero new pip dependencies.

All network requests respect remote servers: CAPTCHAs, HTTP 403/429 responses, or timeouts
are cleanly recorded in `notes`/`warnings` without attempting to bypass anti-bot protections.
"""

from __future__ import annotations

import difflib
import html
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

from scripts.chord_analyzer import (
    _to_ascii_folded,
    analyze_chords_from_audio,
    analyze_chords_from_stems,
    clean_artist_and_title,
    extract_audio_tags,
    parse_audio_filename,
    search_lrclib_lyrics,
    strip_download_junk,
)
from scripts.common import AUDIO_EXTENSIONS, load_quality, quality_state

_USER_AGENT = "GHWT_Factory/2.0 (local-charting-tool)"
_YEAR_RE = re.compile(r"\b(19[5-9]\d|20[0-3]\d)\b")
_ANTIBOT_MARKERS = (
    "cf-browser-verification",
    "challenge-platform",
    "attention required! | cloudflare",
    "just a moment...",
    "g-recaptcha",
    "hcaptcha",
    "cf-turnstile",
    "verify you are human",
    "are you a robot",
    "captcha",
)
_LUCENE_SPECIAL_RE = re.compile(r'([+\-&|!(){}\[\]^"~*?:\\/])')
_SECTION_HEADER_LINE_RE = re.compile(
    r"^\s*(?:\[[^\[\]]{1,48}\]|(?:intro|verse|verze|versszak|pre-?chorus|chorus|refr[ée]n|bridge|solo|sz[óo]l[óo]|outro|interlude)(?:\s+\w{1,4})?\s*:?)\s*$",
    re.IGNORECASE,
)
_CAPO_HEADER_RE = re.compile(r"^\s*capo\s*:?\s*\d{1,2}", re.IGNORECASE)
_SUPPORTED_DL_FORMATS = {"m4a", "mp3", "wav", "ogg", "flac"}
_UNKNOWN_ARTISTS = {"", "unknown", "unknown artist", "various artists", "va"}
_UNKNOWN_TITLES = {"", "untitled", "unknown", "audio", "track"}


# ---------------------------------------------------------------------------
# Internal text, HTTP, and similarity helpers
# ---------------------------------------------------------------------------


def _norm_ascii(text: str) -> str:
    return re.sub(r"[^a-z0-9\s]+", " ", _to_ascii_folded(text or "").lower()).strip()


def _compact_ascii(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", _to_ascii_folded(text or "").lower())


def _text_similarity(a: str, b: str) -> float:
    """Return 0.0..1.0 similarity combining compact char ratio, containment, and token overlap."""
    na = _norm_ascii(a)
    nb = _norm_ascii(b)
    if not na or not nb:
        return 0.0
    ca = na.replace(" ", "")
    cb = nb.replace(" ", "")
    if ca == cb:
        return 1.0
    if (len(ca) >= 3 and ca in cb) or (len(cb) >= 3 and cb in ca):
        shorter = min(len(ca), len(cb))
        longer = max(len(ca), len(cb))
        contain_score = 0.72 + 0.25 * (shorter / float(max(1, longer)))
    else:
        contain_score = 0.0
    seq_score = difflib.SequenceMatcher(None, ca, cb, autojunk=False).ratio()
    ta = set(na.split())
    tb = set(nb.split())
    tok_score = len(ta & tb) / float(max(1, len(ta | tb)))
    return round(min(1.0, max(contain_score, 0.55 * seq_score + 0.45 * tok_score)), 3)


def _extract_year(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, int) and 1950 <= value <= 2039:
        return value
    s = str(value).strip()
    # Handle compact YYYYMMDD upload_date / release_date strings from yt-dlp (e.g. "20100514")
    m_compact = re.match(r"^(19[5-9]\d|20[0-3]\d)(?:\d{4})?$", s)
    if m_compact:
        return int(m_compact.group(1))
    m = _YEAR_RE.search(s)
    return int(m.group(1)) if m else None


def _looks_like_antibot_or_captcha(body: str) -> bool:
    low = (body or "")[:20000].lower()
    return any(marker in low for marker in _ANTIBOT_MARKERS)


def _http_get_bytes(
    url: str,
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 10.0,
) -> Tuple[Optional[bytes], Optional[str]]:
    """Fetch raw bytes via stdlib urllib with clean error reporting (never bypasses blocks)."""
    req_headers = {"User-Agent": _USER_AGENT}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read(), None
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403, 429, 503):
            return None, f"HTTP {exc.code} (rate-limited or access blocked)"
        return None, f"HTTP {exc.code}"
    except urllib.error.URLError as exc:
        return None, f"network error ({exc.reason})"
    except TimeoutError:
        return None, "request timed out"
    except OSError as exc:
        return None, f"connection error ({exc})"


def _http_get_json(
    url: str,
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 8.0,
) -> Tuple[Optional[Any], Optional[str]]:
    hdrs = {"Accept": "application/json"}
    if headers:
        hdrs.update(headers)
    raw, err = _http_get_bytes(url, headers=hdrs, timeout=timeout)
    if err is not None or raw is None:
        return None, err or "empty response"
    try:
        return json.loads(raw.decode("utf-8", errors="replace")), None
    except json.JSONDecodeError as exc:
        return None, f"invalid JSON ({exc})"


def _http_get_text(
    url: str,
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 10.0,
) -> Tuple[Optional[str], Optional[str]]:
    hdrs = {"Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.8"}
    if headers:
        hdrs.update(headers)
    raw, err = _http_get_bytes(url, headers=hdrs, timeout=timeout)
    if err is not None or raw is None:
        return None, err or "empty response"
    text = raw.decode("utf-8", errors="replace")
    if _looks_like_antibot_or_captcha(text):
        return None, "blocked by anti-bot/CAPTCHA challenge"
    return text, None


# ---------------------------------------------------------------------------
# 1-4. YouTube detection, search, and audio download via yt-dlp
# ---------------------------------------------------------------------------


def is_youtube_url(text: str) -> bool:
    """Return True if text is a YouTube watch, short, music, or youtu.be URL."""
    s = (text or "").strip()
    if not s or " " in s:
        return False

    if re.match(r"^(?:www\.|m\.|music\.)?(?:youtube\.com|youtu\.be)/", s, re.IGNORECASE):
        s = "https://" + s

    parsed = urllib.parse.urlparse(s)
    if parsed.scheme.lower() not in ("http", "https"):
        return False

    host = (parsed.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    if host.startswith("m."):
        host = host[2:]

    path = parsed.path or ""
    if host in ("youtube.com", "music.youtube.com"):
        if path.rstrip("/") == "/watch":
            qs = urllib.parse.parse_qs(parsed.query)
            return bool((qs.get("v") or [""])[0].strip())
        if path.startswith("/shorts/"):
            seg = path[len("/shorts/") :].split("/", 1)[0].strip()
            return bool(seg)
        return False

    if host == "youtu.be":
        seg = path.lstrip("/").split("/", 1)[0].strip()
        return bool(seg)

    return False


def find_ytdlp() -> Optional[str]:
    """Locate the yt-dlp executable in the active venv or on PATH."""
    venv_exe = Path(sys.executable).resolve().parent / ("yt-dlp.exe" if os.name == "nt" else "yt-dlp")
    if venv_exe.is_file():
        return str(venv_exe)
    return shutil.which("yt-dlp") or shutil.which("yt-dlp.exe")


def _parse_youtube_item(item: Dict[str, Any]) -> Dict[str, Any]:
    vid = str(item.get("id") or "").strip()
    raw_url = str(item.get("webpage_url") or item.get("url") or "").strip()
    if raw_url and not raw_url.startswith(("http://", "https://")) and vid:
        url = f"https://www.youtube.com/watch?v={vid}"
    elif raw_url:
        url = raw_url
    elif vid:
        url = f"https://www.youtube.com/watch?v={vid}"
    else:
        url = ""

    raw_title = str(item.get("title") or "").strip()
    uploader = str(item.get("uploader") or item.get("channel") or item.get("artist") or "").strip()

    dur_val = item.get("duration")
    duration_sec: Optional[float] = None
    if isinstance(dur_val, (int, float)) and dur_val >= 0:
        duration_sec = round(float(dur_val), 1)

    upload_year = (
        _extract_year(item.get("release_year"))
        or _extract_year(item.get("release_date"))
        or _extract_year(item.get("upload_date"))
    )

    yt_artist = str(item.get("artist") or "").strip()
    yt_track = str(item.get("track") or "").strip()
    if yt_artist and yt_track:
        parsed_artist, parsed_title = clean_artist_and_title(yt_artist, yt_track)
    else:
        stripped_title = strip_download_junk(raw_title)
        if any(sep in stripped_title for sep in (" - ", " – ", " — ")):
            parsed_artist, parsed_title = clean_artist_and_title("", stripped_title)
        else:
            parsed_artist, parsed_title = clean_artist_and_title(uploader, stripped_title)

    thumbnail = str(item.get("thumbnail") or "").strip()
    if not thumbnail:
        thumbs = item.get("thumbnails")
        if isinstance(thumbs, list) and thumbs:
            last_t = thumbs[-1]
            if isinstance(last_t, dict):
                thumbnail = str(last_t.get("url") or "").strip()
    if not thumbnail and vid:
        thumbnail = f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg"

    warnings: List[str] = []
    if duration_sec is not None:
        if duration_sec > 720:
            warnings.append("Long video (>12 min) — might be a full album or live set")
        elif duration_sec < 30:
            warnings.append("Very short clip (<30s) — might be a preview or short")
    if re.search(r"\b(full\s+album|live\s+at|concert|1\s*hour|10\s*hours?|loop)\b", raw_title, re.IGNORECASE):
        warnings.append("Title suggests a full album, live concert, or loop rather than a studio track")

    return {
        "id": vid,
        "url": url,
        "title": raw_title,
        "uploader": uploader,
        "duration_sec": duration_sec,
        "upload_year": upload_year,
        "parsed_artist": parsed_artist,
        "parsed_title": parsed_title,
        "thumbnail": thumbnail,
        "warnings": warnings,
    }


def search_youtube(
    query: str,
    limit: int = 5,
    timeout: float = 20.0,
) -> List[Dict[str, Any]]:
    """Search YouTube or probe a direct YouTube URL via yt-dlp without downloading audio."""
    q = (query or "").strip()
    if not q:
        return []

    ytdlp = find_ytdlp()
    if not ytdlp:
        raise RuntimeError("yt-dlp is not installed or not found on PATH.")

    safe_limit = max(1, min(15, int(limit)))
    if is_youtube_url(q):
        cmd = [ytdlp, "--dump-single-json", "--no-playlist", "--no-warnings", q]
    else:
        cmd = [ytdlp, "--dump-json", "--flat-playlist", "--no-warnings", f"ytsearch{safe_limit}:{q}"]

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )
    stdout = (proc.stdout or "").strip()
    if proc.returncode != 0 and not stdout:
        err_msg = (proc.stderr or "").strip() or f"yt-dlp exited with code {proc.returncode}"
        raise RuntimeError(f"YouTube search failed: {err_msg}")

    results: List[Dict[str, Any]] = []
    # --dump-single-json may be multi-line or single-line JSON; --dump-json emits JSON lines
    parsed_single = False
    if is_youtube_url(q):
        try:
            obj = json.loads(stdout)
            if isinstance(obj, dict):
                results.append(_parse_youtube_item(obj))
                parsed_single = True
        except json.JSONDecodeError:
            parsed_single = False

    if not parsed_single:
        for line in stdout.splitlines():
            line = line.strip()
            if not line or not line.startswith("{"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                results.append(_parse_youtube_item(obj))
                if len(results) >= safe_limit:
                    break

    return results[:safe_limit]


def download_youtube_audio(
    url_or_query: str,
    dest_dir: Path,
    preferred_format: str = "m4a",
    timeout: float = 180.0,
) -> Dict[str, Any]:
    """Download best audio from a YouTube URL or search query into `dest_dir/audio.<ext>`."""
    target = (url_or_query or "").strip()
    if not target:
        raise ValueError("Empty YouTube URL or search query.")

    ytdlp = find_ytdlp()
    if not ytdlp:
        raise RuntimeError("yt-dlp is not installed or not found on PATH.")

    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)

    fmt = (preferred_format or "m4a").lower().lstrip(".")
    if fmt not in _SUPPORTED_DL_FORMATS:
        fmt = "m4a"

    input_arg = target if is_youtube_url(target) else f"ytsearch1:{target}"
    out_template = str(dest / "audio.%(ext)s")
    warnings: List[str] = []

    has_ffmpeg = bool(shutil.which("ffmpeg"))
    cmd = [
        ytdlp,
        "--no-playlist",
        "--no-warnings",
        "--print-json",
        "-o",
        out_template,
    ]
    if has_ffmpeg:
        cmd.extend(
            [
                "-f",
                "bestaudio",
                "--extract-audio",
                "--audio-format",
                fmt,
                "--audio-quality",
                "0",
                "--embed-metadata",
            ]
        )
    else:
        cmd.extend(["-f", "bestaudio[ext=m4a]/bestaudio"])
        warnings.append("ffmpeg not found on PATH; downloaded native audio stream without format conversion.")

    cmd.append(input_arg)

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        err_msg = (proc.stderr or "").strip() or f"yt-dlp exited with code {proc.returncode}"
        raise RuntimeError(f"YouTube audio download failed: {err_msg}")

    info: Dict[str, Any] = {}
    for line in reversed((proc.stdout or "").splitlines()):
        s = line.strip()
        if s.startswith("{"):
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    info = obj
                    break
            except json.JSONDecodeError:
                continue

    # Locate the downloaded audio file in dest_dir
    audio_file: Optional[Path] = None
    preferred_path = dest / f"audio.{fmt}"
    if preferred_path.is_file():
        audio_file = preferred_path
    else:
        for ext in AUDIO_EXTENSIONS + (".webm", ".opus", ".aac"):
            cand = dest / f"audio{ext}"
            if cand.is_file():
                audio_file = cand
                break
        if audio_file is None:
            for cand in sorted(dest.iterdir()):
                if cand.is_file() and cand.name.startswith("audio."):
                    audio_file = cand
                    break

    if audio_file is None:
        raise FileNotFoundError(f"yt-dlp completed but no audio file was found in {dest}")

    parsed = _parse_youtube_item(info) if info else {}
    tags = extract_audio_tags(audio_file)

    artist = parsed.get("parsed_artist") or tags.get("artist") or ""
    title = parsed.get("parsed_title") or tags.get("title") or ""
    artist, title = clean_artist_and_title(artist, title)
    year = parsed.get("upload_year") or tags.get("year")
    duration_sec = parsed.get("duration_sec")
    youtube_url = parsed.get("url") or (target if is_youtube_url(target) else "")
    warnings.extend(parsed.get("warnings") or [])

    return {
        "audio_path": str(audio_file.resolve()),
        "filename": audio_file.name,
        "artist": artist,
        "title": title,
        "year": year,
        "duration_sec": duration_sec,
        "youtube_url": youtube_url,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# 5. Multi-API Song Metadata Lookup (iTunes + MusicBrainz + LRCLIB)
# ---------------------------------------------------------------------------


def _query_itunes(search_q: str, timeout: float = 8.0) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    url = (
        "https://itunes.apple.com/search?"
        + urllib.parse.urlencode({"term": search_q, "media": "music", "entity": "song", "limit": 6})
    )
    data, err = _http_get_json(url, timeout=timeout)
    if err or not isinstance(data, dict):
        return [], f"iTunes lookup failed: {err or 'unexpected response'}"

    out: List[Dict[str, Any]] = []
    for item in data.get("results") or []:
        if not isinstance(item, dict):
            continue
        art = str(item.get("artistName") or "").strip()
        trk = str(item.get("trackName") or "").strip()
        if not art and not trk:
            continue
        dur_ms = item.get("trackTimeMillis")
        dur_sec = round(float(dur_ms) / 1000.0, 1) if isinstance(dur_ms, (int, float)) and dur_ms > 0 else None
        out.append(
            {
                "artist": art,
                "title": trk,
                "year": _extract_year(item.get("releaseDate")),
                "genre": str(item.get("primaryGenreName") or "").strip(),
                "album": str(item.get("collectionName") or "").strip(),
                "duration_sec": dur_sec,
                "plain_lyrics": "",
                "source": "itunes",
            }
        )
    return out, None


def _escape_lucene(text: str) -> str:
    return _LUCENE_SPECIAL_RE.sub(r"\\\1", text.strip())


def _query_musicbrainz(
    artist: str,
    title: str,
    search_q: str,
    timeout: float = 8.0,
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    if artist and title:
        mb_query = f"recording:({_escape_lucene(title)}) AND artist:({_escape_lucene(artist)})"
    else:
        mb_query = _escape_lucene(search_q)

    url = (
        "https://musicbrainz.org/ws/2/recording/?"
        + urllib.parse.urlencode({"query": mb_query, "fmt": "json", "limit": 5})
    )
    data, err = _http_get_json(url, headers={"User-Agent": _USER_AGENT}, timeout=timeout)
    if err or not isinstance(data, dict):
        return [], f"MusicBrainz lookup failed: {err or 'unexpected response'}"

    out: List[Dict[str, Any]] = []
    for rec in data.get("recordings") or []:
        if not isinstance(rec, dict):
            continue
        title_val = str(rec.get("title") or "").strip()
        art_parts: List[str] = []
        for ac in rec.get("artist-credit") or []:
            if isinstance(ac, dict):
                name = str(ac.get("name") or (ac.get("artist") or {}).get("name") or "")
                joinp = str(ac.get("joinphrase") or "")
                art_parts.append(name + joinp)
        artist_val = "".join(art_parts).strip()
        if not artist_val and not title_val:
            continue

        years: List[int] = []
        first_yr = _extract_year(rec.get("first-release-date"))
        if first_yr:
            years.append(first_yr)
        album_val = ""
        for rel in rec.get("releases") or []:
            if isinstance(rel, dict):
                if not album_val and rel.get("title"):
                    album_val = str(rel["title"]).strip()
                ry = _extract_year(rel.get("date"))
                if ry:
                    years.append(ry)
        best_year = min(years) if years else None

        genre_val = ""
        tags = rec.get("tags") or []
        if isinstance(tags, list) and tags:
            best_tag = max(
                (t for t in tags if isinstance(t, dict) and t.get("name")),
                key=lambda t: int(t.get("count") or 0),
                default=None,
            )
            if best_tag:
                genre_val = str(best_tag["name"]).strip().title()

        length_ms = rec.get("length")
        dur_sec = round(float(length_ms) / 1000.0, 1) if isinstance(length_ms, (int, float)) and length_ms > 0 else None
        out.append(
            {
                "artist": artist_val,
                "title": title_val,
                "year": best_year,
                "genre": genre_val,
                "album": album_val,
                "duration_sec": dur_sec,
                "plain_lyrics": "",
                "source": "musicbrainz",
            }
        )
    return out, None


def _score_metadata_candidate(
    cand: Dict[str, Any],
    target_artist: str,
    target_title: str,
    target_query: str,
    target_duration_sec: Optional[float],
) -> Tuple[float, Optional[str]]:
    """Score a metadata/lyrics candidate in [0.0, 1.0], guarding against artist/duration mismatches."""
    c_art = str(cand.get("artist") or "")
    c_tit = str(cand.get("title") or "")
    c_dur = cand.get("duration_sec")

    has_art = bool(target_artist and target_artist.strip().lower() not in _UNKNOWN_ARTISTS)
    has_tit = bool(target_title and target_title.strip().lower() not in _UNKNOWN_TITLES)

    reason: Optional[str] = None
    if has_art and has_tit:
        art_sim = _text_similarity(target_artist, c_art)
        tit_sim = _text_similarity(target_title, c_tit)
        base = 0.45 * art_sim + 0.55 * tit_sim
        if art_sim < 0.35:
            # Guard against wrong artist with the same track title (e.g. Karan Aujla vs Yot Club)
            base = min(base, 0.28)
            reason = f"artist mismatch ({c_art} vs {target_artist})"
        elif tit_sim < 0.35:
            base = min(base, 0.32)
            reason = f"title mismatch ({c_tit} vs {target_title})"
    elif has_tit:
        tit_sim = _text_similarity(target_title, c_tit)
        q_sim = _text_similarity(target_query, f"{c_art} {c_tit}") if target_query else tit_sim
        base = 0.65 * tit_sim + 0.35 * q_sim
    elif has_art:
        art_sim = _text_similarity(target_artist, c_art)
        q_sim = _text_similarity(target_query, f"{c_art} {c_tit}") if target_query else art_sim
        base = 0.60 * art_sim + 0.40 * q_sim
    else:
        base = _text_similarity(target_query, f"{c_art} {c_tit}")

    # Duration guard: rewards close match and strongly penalizes wrong tracks / covers / remixes
    if target_duration_sec and target_duration_sec > 0 and isinstance(c_dur, (int, float)) and c_dur > 0:
        diff = abs(float(c_dur) - float(target_duration_sec))
        if diff <= 4.0:
            base += 0.16
        elif diff <= 10.0:
            base += 0.08
        elif diff <= 20.0:
            base += 0.0
        elif diff <= 35.0:
            base -= 0.18
        elif diff <= 60.0:
            base -= 0.40
            reason = f"duration mismatch ({c_dur:.0f}s vs {target_duration_sec:.0f}s)"
        else:
            base -= 0.60
            reason = f"severe duration mismatch ({c_dur:.0f}s vs {target_duration_sec:.0f}s)"

    return round(max(0.0, min(1.0, base)), 3), reason


def lookup_song_metadata(
    artist: str = "",
    title: str = "",
    query: str = "",
    duration_sec: Optional[float] = None,
    timeout: float = 8.0,
) -> Dict[str, Any]:
    """Query iTunes, MusicBrainz, and LRCLIB to merge authoritative artist, title, year, genre, album & lyrics."""
    clean_art, clean_tit = clean_artist_and_title(artist or "", title or "")
    if not clean_art and not clean_tit and query:
        parsed_q = parse_audio_filename(query)
        clean_art = parsed_q["artist"]
        clean_tit = parsed_q["title"]

    if clean_art.lower() in _UNKNOWN_ARTISTS:
        clean_art = ""
    if clean_tit.lower() in _UNKNOWN_TITLES:
        clean_tit = ""

    search_q = (query or "").strip()
    if clean_art and clean_tit:
        search_q = f"{clean_art} {clean_tit}"
    elif not search_q:
        search_q = clean_tit or clean_art

    empty_result: Dict[str, Any] = {
        "artist": clean_art,
        "title": clean_tit,
        "year": None,
        "genre": "",
        "album": "",
        "duration_sec": duration_sec,
        "plain_lyrics": "",
        "lyrics_source": "",
        "matched_sources": [],
        "confidence": 0.0,
        "candidates": [],
        "warnings": [],
    }
    if not search_q:
        empty_result["warnings"].append("No artist, title, or search query provided.")
        return empty_result

    warnings: List[str] = []
    all_raw: List[Dict[str, Any]] = []

    itunes_hits, itunes_err = _query_itunes(search_q, timeout=timeout)
    if itunes_err:
        warnings.append(itunes_err)
    all_raw.extend(itunes_hits)

    mb_hits, mb_err = _query_musicbrainz(clean_art, clean_tit, search_q, timeout=timeout)
    if mb_err:
        warnings.append(mb_err)
    all_raw.extend(mb_hits)

    lrc_hits: List[Dict[str, Any]] = []
    try:
        raw_lrc = search_lrclib_lyrics(query=search_q, artist=clean_art, title=clean_tit, timeout=timeout)
        for h in raw_lrc:
            lrc_hits.append(
                {
                    "artist": str(h.get("artist") or "").strip(),
                    "title": str(h.get("title") or "").strip(),
                    "year": None,
                    "genre": "",
                    "album": str(h.get("album") or "").strip(),
                    "duration_sec": h.get("duration"),
                    "plain_lyrics": str(h.get("plain_lyrics") or "").strip(),
                    "source": "lrclib",
                }
            )
    except Exception as exc:
        warnings.append(f"LRCLIB lookup failed: {exc}")
    all_raw.extend(lrc_hits)

    scored: List[Dict[str, Any]] = []
    rejected_notes: List[str] = []
    for cand in all_raw:
        sc, reject_reason = _score_metadata_candidate(cand, clean_art, clean_tit, search_q, duration_sec)
        enriched = {**cand, "score": sc, "reject_reason": reject_reason}
        scored.append(enriched)
        if reject_reason and sc < 0.50:
            rejected_notes.append(f"Skipped {cand['source']} candidate '{cand['artist']} - {cand['title']}': {reject_reason}")

    scored.sort(key=lambda c: (-c["score"], 0 if c["source"] == "itunes" else (1 if c["source"] == "musicbrainz" else 2)))

    # Pick accepted best per source (threshold >= 0.50)
    accept_thresh = 0.50
    best_by_source: Dict[str, Dict[str, Any]] = {}
    for c in scored:
        if c["score"] >= accept_thresh and c["source"] not in best_by_source:
            best_by_source[c["source"]] = c

    matched_sources = [s for s in ("itunes", "musicbrainz", "lrclib") if s in best_by_source]
    meta_picks = [best_by_source[s] for s in ("itunes", "musicbrainz") if s in best_by_source]
    lrc_pick = best_by_source.get("lrclib")

    final_artist = clean_art
    final_title = clean_tit
    final_year: Optional[int] = None
    final_genre = ""
    final_album = ""
    final_duration: Optional[float] = duration_sec
    plain_lyrics = ""
    lyrics_source = ""
    confidence = 0.0

    if meta_picks:
        top_meta = max(meta_picks, key=lambda c: c["score"])
        confidence = max(confidence, float(top_meta["score"]))
        final_artist = top_meta["artist"] or final_artist
        final_title = top_meta["title"] or final_title
        # Earliest release year across matched authoritative sources avoids compilation/remaster inflation
        years = [int(c["year"]) for c in meta_picks if c.get("year")]
        if years:
            final_year = min(years)
        for c in meta_picks:
            if not final_genre and c.get("genre"):
                final_genre = c["genre"]
            if not final_album and c.get("album"):
                final_album = c["album"]
        if final_duration is None and top_meta.get("duration_sec"):
            final_duration = top_meta["duration_sec"]

    if lrc_pick:
        confidence = max(confidence, float(lrc_pick["score"]))
        plain_lyrics = lrc_pick.get("plain_lyrics") or ""
        if plain_lyrics:
            lyrics_source = "lrclib.net"
        if not final_artist:
            final_artist = lrc_pick["artist"]
        if not final_title:
            final_title = lrc_pick["title"]
        if not final_album and lrc_pick.get("album"):
            final_album = lrc_pick["album"]
        if final_duration is None and lrc_pick.get("duration_sec"):
            final_duration = lrc_pick["duration_sec"]

    if not matched_sources and rejected_notes:
        warnings.append(rejected_notes[0])
    elif not matched_sources:
        warnings.append(f"No confident online metadata match found for '{search_q}'.")

    # Build deduplicated top alternate candidates list for user selection
    candidates_out: List[Dict[str, Any]] = []
    seen_keys = set()
    for c in scored:
        key = (_compact_ascii(c["artist"]), _compact_ascii(c["title"]), c["source"])
        if key in seen_keys:
            continue
        seen_keys.add(key)
        candidates_out.append(
            {
                "artist": c["artist"],
                "title": c["title"],
                "year": c.get("year"),
                "genre": c.get("genre", ""),
                "album": c.get("album", ""),
                "duration_sec": c.get("duration_sec"),
                "source": c["source"],
                "score": c["score"],
                "has_lyrics": bool(c.get("plain_lyrics")),
            }
        )
        if len(candidates_out) >= 8:
            break

    return {
        "artist": final_artist,
        "title": final_title,
        "year": final_year,
        "genre": final_genre,
        "album": final_album,
        "duration_sec": final_duration,
        "plain_lyrics": plain_lyrics,
        "lyrics_source": lyrics_source,
        "matched_sources": matched_sources,
        "confidence": round(confidence, 3),
        "candidates": candidates_out,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# 6-7. Public Chord / Tab Search & Audio Verification
# ---------------------------------------------------------------------------


def _html_block_to_lines(fragment: str) -> List[str]:
    """Convert an HTML chord/tab block into clean plain-text lines preserving spacing."""
    txt = re.sub(r"<script\b[^>]*>.*?</script>", "", fragment, flags=re.IGNORECASE | re.DOTALL)
    txt = re.sub(r"<style\b[^>]*>.*?</style>", "", txt, flags=re.IGNORECASE | re.DOTALL)
    txt = re.sub(r"<br\s*/?>", "\n", txt, flags=re.IGNORECASE)
    txt = re.sub(r"</(?:p|div|li|tr|h[1-6])>", "\n", txt, flags=re.IGNORECASE)
    txt = re.sub(r"<[^>]+>", "", txt)
    txt = html.unescape(txt)
    return [ln.rstrip() for ln in txt.replace("\r\n", "\n").replace("\r", "\n").split("\n")]


def _extract_chord_sheet_from_html(html_text: str) -> str:
    """Extract and validate a clean chord sheet from HTML using `scripts.00_intake._is_chord_line`."""
    intake_mod = importlib.import_module("scripts.00_intake")
    is_chord_line = intake_mod._is_chord_line
    detect_hu_h = intake_mod._detect_hungarian_h_notation

    # Prefer <pre> / <code> / explicit chord containers first
    blocks: List[str] = []
    for pat in (
        r"<pre\b[^>]*>(.*?)</pre>",
        r"<div\b[^>]*class=[\"'][^\"']*(?:chord|tab|song-?body|lyrics-?body|coremain)[^\"']*[\"'][^>]*>(.*?)</div>",
        r"<code\b[^>]*>(.*?)</code>",
    ):
        blocks.extend(re.findall(pat, html_text, flags=re.IGNORECASE | re.DOTALL))
    if not blocks:
        blocks = [html_text]

    best_sheet = ""
    best_chord_tokens = 0

    for block in blocks:
        lines = _html_block_to_lines(block)
        raw_joined = "\n".join(lines)
        uses_hu_h = detect_hu_h(raw_joined)

        chord_line_flags: List[bool] = []
        total_tokens = 0
        chord_line_count = 0
        for ln in lines:
            stripped = ln.strip()
            cand = re.sub(r"^\[[^\[\]]{1,48}\]\s+", "", stripped)
            ok, items = is_chord_line(cand, uses_hungarian_h=uses_hu_h)
            chord_line_flags.append(ok and len(items) > 0)
            if ok and items:
                chord_line_count += 1
                total_tokens += len(items)

        if chord_line_count < 2 or total_tokens < 4:
            continue

        # Keep chord lines, Capo/Key headers, section headers, and lyric lines right next to chord lines
        kept: List[str] = []
        n = len(lines)
        for idx, ln in enumerate(lines):
            stripped = ln.strip()
            if not stripped:
                if kept and kept[-1] != "":
                    kept.append("")
                continue
            near_chord = (
                chord_line_flags[idx]
                or (idx > 0 and chord_line_flags[idx - 1])
                or (idx + 1 < n and chord_line_flags[idx + 1])
            )
            if chord_line_flags[idx] or _CAPO_HEADER_RE.match(stripped) or _SECTION_HEADER_LINE_RE.match(stripped):
                kept.append(stripped)
            elif near_chord and len(stripped) <= 120:
                kept.append(stripped)

        sheet = "\n".join(kept).strip()
        if total_tokens > best_chord_tokens and sheet:
            best_chord_tokens = total_tokens
            best_sheet = sheet

    return best_sheet


def _extract_matching_links(
    html_text: str,
    base_url: str,
    href_pattern: str,
    artist: str,
    title: str,
) -> List[Tuple[float, str, str]]:
    """Find and score links matching `href_pattern` against artist & title."""
    matches: List[Tuple[float, str, str]] = []
    seen = set()
    link_re = re.compile(r'<a\b[^>]*href=["\']([^"\']+)["\'][^>]*>(.*?)</a>', re.IGNORECASE | re.DOTALL)
    target = f"{artist} {title}".strip()
    for href, inner in link_re.findall(html_text):
        if not re.search(href_pattern, href, re.IGNORECASE):
            continue
        abs_url = urllib.parse.urljoin(base_url, html.unescape(href.strip()))
        if abs_url in seen:
            continue
        seen.add(abs_url)
        label = html.unescape(re.sub(r"<[^>]+>", " ", inner))
        label = re.sub(r"\s+", " ", label).strip()
        basis = f"{label} {urllib.parse.unquote(abs_url)}"
        tit_sim = _text_similarity(title, label) if title else 0.0
        full_sim = _text_similarity(target, label or basis)
        art_sim = _text_similarity(artist, basis) if artist else 0.5
        score = 0.50 * tit_sim + 0.30 * full_sim + 0.20 * art_sim
        if artist and art_sim < 0.25 and tit_sim < 0.65:
            score *= 0.4
        matches.append((round(score, 3), abs_url, label))
    matches.sort(key=lambda t: -t[0])
    return matches


def _search_gitartab_hu(
    artist: str,
    title: str,
    timeout: float,
    notes: List[str],
    candidates: List[Dict[str, Any]],
) -> Tuple[str, str]:
    q = f"{artist} {title}".strip()
    search_url = f"https://www.gitartab.hu/hu/search?q={urllib.parse.quote(q)}"
    body, err = _http_get_text(search_url, timeout=timeout)
    if err or not body:
        notes.append(f"GitárTab.hu: {err or 'no response'}")
        return "", ""

    links = _extract_matching_links(body, "https://www.gitartab.hu/", r"/(?:hu/)?tabs?/|/gitartab/", artist, title)
    for sc, url, label in links[:3]:
        candidates.append({"source": "gitartab.hu", "label": label, "url": url, "score": sc})
    for sc, url, _label in links[:2]:
        if sc < 0.35:
            continue
        page, perr = _http_get_text(url, timeout=timeout)
        if perr or not page:
            notes.append(f"GitárTab.hu page fetch: {perr or 'empty'}")
            continue
        sheet = _extract_chord_sheet_from_html(page)
        if sheet:
            return sheet, url
    notes.append("GitárTab.hu: no validated chord sheet found")
    return "", ""


def _search_songsterr_api(
    artist: str,
    title: str,
    timeout: float,
    notes: List[str],
    candidates: List[Dict[str, Any]],
) -> str:
    q = f"{artist} {title}".strip()
    url = f"https://www.songsterr.com/api/songs?pattern={urllib.parse.quote(q)}"
    data, err = _http_get_json(url, timeout=timeout)
    if err or not isinstance(data, list):
        notes.append(f"Songsterr API: {err or 'unexpected response'}")
        return ""

    best_url = ""
    best_score = 0.0
    for item in data[:8]:
        if not isinstance(item, dict):
            continue
        s_art = str(item.get("artist") or (item.get("artistObj") or {}).get("name") or "").strip()
        s_tit = str(item.get("title") or "").strip()
        sid = item.get("songId") or item.get("id")
        if not sid:
            continue
        sc, _ = _score_metadata_candidate(
            {"artist": s_art, "title": s_tit, "duration_sec": None},
            artist,
            title,
            q,
            None,
        )
        slug_a = re.sub(r"[^a-z0-9]+", "-", _to_ascii_folded(s_art).lower()).strip("-") or "artist"
        slug_t = re.sub(r"[^a-z0-9]+", "-", _to_ascii_folded(s_tit).lower()).strip("-") or "song"
        tab_url = f"https://www.songsterr.com/a/wsa/{slug_a}-{slug_t}-tab-s{sid}"

        tracks = item.get("tracks") or []
        track_names = [
            str(t.get("instrument") or t.get("name") or "").strip()
            for t in tracks
            if isinstance(t, dict) and (t.get("instrument") or t.get("name"))
        ]
        candidates.append(
            {
                "source": "songsterr",
                "label": f"{s_art} - {s_tit}".strip(" -"),
                "url": tab_url,
                "score": sc,
                "tracks": track_names[:6],
            }
        )
        if sc > best_score:
            best_score = sc
            best_url = tab_url

    if best_score >= 0.50 and best_url:
        return best_url
    notes.append("Songsterr API: no close artist/title tab match")
    return ""


def _search_public_chord_sites(
    artist: str,
    title: str,
    timeout: float,
    notes: List[str],
    candidates: List[Dict[str, Any]],
) -> Tuple[str, str, str]:
    q = f"{artist} {title}".strip()
    sites = (
        ("e-chords.com", f"https://www.e-chords.com/search-all/{urllib.parse.quote(q)}", "https://www.e-chords.com/", r"/chords/"),
        ("chords-and-tabs.net", f"https://www.chords-and-tabs.net/search?q={urllib.parse.quote(q)}", "https://www.chords-and-tabs.net/", r"/song/|/chords?/|/tab/"),
    )
    for name, search_url, base_url, href_pat in sites:
        body, err = _http_get_text(search_url, timeout=timeout)
        if err or not body:
            notes.append(f"{name}: {err or 'no response'}")
            continue
        links = _extract_matching_links(body, base_url, href_pat, artist, title)
        for sc, url, label in links[:2]:
            candidates.append({"source": name, "label": label, "url": url, "score": sc})
        for sc, url, _label in links[:2]:
            if sc < 0.40:
                continue
            page, perr = _http_get_text(url, timeout=timeout)
            if perr or not page:
                notes.append(f"{name} page fetch: {perr or 'empty'}")
                continue
            sheet = _extract_chord_sheet_from_html(page)
            if sheet:
                return sheet, name, url
        notes.append(f"{name}: no validated chord sheet found")
    return "", "", ""


def search_online_chords(
    artist: str,
    title: str,
    timeout: float = 10.0,
) -> Dict[str, Any]:
    """Search public, non-CAPTCHA chord/tab sources (GitárTab.hu, Songsterr API, E-Chords/Chords-and-Tabs)."""
    clean_art, clean_tit = clean_artist_and_title(artist or "", title or "")
    notes: List[str] = []
    candidates: List[Dict[str, Any]] = []

    if not clean_art and not clean_tit:
        return {
            "found": False,
            "chords_text": "",
            "source": "",
            "source_url": "",
            "songsterr_url": "",
            "candidates": [],
            "notes": ["Artist and title are both empty."],
        }

    chords_text = ""
    source = ""
    source_url = ""

    # 1. Songsterr public API (fast JSON check for official multi-track tabs)
    songsterr_url = _search_songsterr_api(clean_art, clean_tit, timeout, notes, candidates)

    # 2. GitárTab.hu (especially strong for Hungarian rock/indie)
    gt_sheet, gt_url = _search_gitartab_hu(clean_art, clean_tit, timeout, notes, candidates)
    if gt_sheet:
        chords_text = gt_sheet
        source = "gitartab.hu"
        source_url = gt_url

    # 3. E-Chords / Chords-and-Tabs fallback
    if not chords_text:
        pub_sheet, pub_src, pub_url = _search_public_chord_sites(clean_art, clean_tit, timeout, notes, candidates)
        if pub_sheet:
            chords_text = pub_sheet
            source = pub_src
            source_url = pub_url

    candidates.sort(key=lambda c: -float(c.get("score") or 0.0))
    return {
        "found": bool(chords_text.strip()),
        "chords_text": chords_text,
        "source": source,
        "source_url": source_url,
        "songsterr_url": songsterr_url,
        "candidates": candidates[:8],
        "notes": notes,
    }


def _has_stem_wavs(stems_dir: Optional[Path]) -> bool:
    if stems_dir is None:
        return False
    d = Path(stems_dir)
    if not d.is_dir():
        return False
    return any((d / name).is_file() for name in ("guitar.wav", "bass.wav", "other.wav", "song.wav"))


def find_and_verify_chords(
    artist: str,
    title: str,
    stems_dir: Optional[Path] = None,
    audio_path: Optional[Path] = None,
    bpm: float = 120.0,
    existing_chords: str = "",
    timeout: float = 10.0,
) -> Dict[str, Any]:
    """Find online (or user-provided) chords and verify them against stems or raw audio with Capo detection."""
    warnings: List[str] = []
    online_chords_text = ""
    source = ""
    source_url = ""
    songsterr_url = ""

    if existing_chords and existing_chords.strip():
        candidate_chords = existing_chords.strip()
        source = "existing"
    else:
        online = search_online_chords(artist, title, timeout=timeout)
        candidate_chords = online["chords_text"] if online["found"] else ""
        online_chords_text = candidate_chords
        source = online["source"]
        source_url = online["source_url"]
        songsterr_url = online["songsterr_url"]

    audio_analysis: Optional[Dict[str, Any]] = None
    if _has_stem_wavs(stems_dir):
        audio_analysis = analyze_chords_from_stems(Path(stems_dir), bpm=bpm, user_chords_text=candidate_chords)
    elif audio_path is not None and Path(audio_path).is_file():
        audio_analysis = analyze_chords_from_audio(Path(audio_path), bpm=bpm, user_chords_text=candidate_chords)

    verification = audio_analysis.get("verification") if audio_analysis else None

    if candidate_chords and verification:
        match_ratio = float(verification.get("match_ratio", 0.0))
        match_pct = int(verification.get("match_percent", 0))
        suggested_capo = int(verification.get("suggested_capo", 0))
        transposed_pct = int(verification.get("transposed_match_percent", match_pct))

        if match_ratio >= 0.70:
            status = "verified_online"
            chords_text = candidate_chords
        elif suggested_capo > 0 and transposed_pct >= 70:
            status = "verified_with_capo"
            if not re.search(r"^\s*capo\s*:", candidate_chords, re.IGNORECASE | re.MULTILINE):
                chords_text = f"Capo: {suggested_capo}\n{candidate_chords}"
            else:
                chords_text = candidate_chords
            warnings.append(
                f"Chord sheet matches audio ({transposed_pct}%) when transposed with Capo fret {suggested_capo} "
                f"(untransposed match was {match_pct}%)."
            )
        elif match_ratio < 0.45:
            status = "mismatch_warning"
            chords_text = audio_analysis["chords_text"] if audio_analysis else candidate_chords
            top_str = ", ".join((audio_analysis or {}).get("top_chords", [])[:4])
            key_str = (audio_analysis or {}).get("key", "?")
            warnings.append(
                f"Online/provided chords strongly disagreed with the recording ({match_pct}% root match vs detected "
                f"key {key_str}, top chords: {top_str}). Falling back to audio-detected chords."
            )
        else:
            status = "mismatch_warning"
            chords_text = candidate_chords
            key_str = (audio_analysis or {}).get("key", "?")
            warnings.append(
                f"Partial chord match ({match_pct}% root match vs detected key {key_str}); "
                "double-check key, tuning, or capo before charting."
            )
    elif candidate_chords and not audio_analysis:
        status = "unverified_online"
        chords_text = candidate_chords
        warnings.append("No audio or stems available to verify these chords against the recording.")
    elif audio_analysis:
        status = "audio_fallback"
        chords_text = audio_analysis["chords_text"]
        source = source or "audio_analysis"
        warnings.append("No online chord sheet found; using offline audio-detected chord progression.")
    else:
        status = "audio_fallback"
        chords_text = ""
        warnings.append("No online chord sheet found and no audio/stems available for offline detection.")

    return {
        "status": status,
        "chords_text": chords_text,
        "online_chords_text": online_chords_text,
        "audio_analysis": audio_analysis,
        "verification": verification,
        "source": source,
        "source_url": source_url,
        "songsterr_url": songsterr_url,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# 8. Song Health & Issue Diagnostics
# ---------------------------------------------------------------------------


def _read_json_safe(path: Path) -> Dict[str, Any]:
    try:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        pass
    return {}


def _read_yaml_safe(path: Path) -> Dict[str, Any]:
    try:
        if path.is_file():
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
    except Exception:
        pass
    return {}


def _find_inbox_audio(in_dir: Path, summary: Dict[str, Any]) -> Optional[Path]:
    audio_name = summary.get("audio_file")
    if audio_name:
        cand = in_dir / str(audio_name)
        if cand.is_file():
            return cand
    if not in_dir.is_dir():
        return None
    for ext in AUDIO_EXTENSIONS:
        cand = in_dir / f"audio{ext}"
        if cand.is_file():
            return cand
    for ch in sorted(in_dir.iterdir()):
        if ch.is_file() and ch.suffix.lower() in AUDIO_EXTENSIONS:
            return ch
    return None


def diagnose_song_issues(
    slug: str,
    paths: Dict[str, Path],
    summary: Dict[str, Any],
) -> List[Dict[str, str]]:
    """Inspect inbox, work, and ready_to_edit artifacts to surface actionable song warnings/errors."""
    in_dir = Path(paths["inbox"]) / slug
    wk_dir = Path(paths["work"]) / slug
    rd_dir = Path(paths["ready_to_edit"]) / slug
    summary = summary or {}

    meta_yaml = _read_yaml_safe(in_dir / "meta.yaml")
    blueprint = _read_json_safe(wk_dir / "blueprint.json")
    bp_meta = blueprint.get("meta") if isinstance(blueprint.get("meta"), dict) else {}
    vocals_qa = _read_json_safe(wk_dir / "vocals_qa.json")
    qa_report = _read_json_safe(wk_dir / "qa_report.json")
    tempo_meta = _read_json_safe(wk_dir / "tempo_meta.json")
    quality_disk = load_quality(Path(paths["work"]), slug)

    issues: List[Dict[str, str]] = []

    def add(severity: str, code: str, message: str, action: str) -> None:
        issues.append({"severity": severity, "code": code, "message": message, "action": action})

    # 1. Embedded audio tag vs user metadata mismatch
    user_artist = str(summary.get("artist") or meta_yaml.get("artist") or bp_meta.get("artist") or "").strip()
    user_title = str(summary.get("title") or meta_yaml.get("title") or bp_meta.get("title") or "").strip()
    audio_path = _find_inbox_audio(in_dir, summary)
    if audio_path is not None:
        tags = extract_audio_tags(audio_path)
        tag_art = str(tags.get("artist") or "").strip()
        tag_tit = str(tags.get("title") or "").strip()

        art_valid = tag_art.lower() not in _UNKNOWN_ARTISTS and user_artist.lower() not in _UNKNOWN_ARTISTS
        tit_valid = tag_tit.lower() not in _UNKNOWN_TITLES and user_title.lower() not in _UNKNOWN_TITLES
        art_bad = art_valid and _text_similarity(tag_art, user_artist) < 0.35
        tit_bad = tit_valid and _text_similarity(tag_tit, user_title) < 0.35

        if art_bad or tit_bad:
            sev = "error" if (art_bad and tit_bad) else "warning"
            add(
                sev,
                "audio_tag_mismatch",
                f"Embedded audio tags ('{tag_art} - {tag_tit}') disagree with song metadata ('{user_artist} - {user_title}').",
                "Verify the uploaded audio file matches the intended song, or fix Artist/Title in metadata.",
            )

    # 2. Missing release year
    year_val = summary.get("year") or meta_yaml.get("year") or bp_meta.get("year")
    if not _extract_year(year_val):
        add(
            "warning",
            "missing_year",
            "Release year is missing from song metadata.",
            "Run Online Metadata Lookup or enter the 4-digit release year in metadata.",
        )

    # 3. Missing lyrics.txt
    lyrics_file = in_dir / "lyrics.txt"
    has_lyrics = (lyrics_file.is_file() and bool(lyrics_file.read_text(encoding="utf-8", errors="ignore").strip())) or (
        summary.get("has_lyrics") is True and not in_dir.exists()
    )
    if not has_lyrics:
        add(
            "warning",
            "missing_lyrics",
            "No lyrics.txt provided — vocal alignment relies on automatic Whisper transcription.",
            "Fetch lyrics via Online Lookup or paste lyrics.txt for tighter vocal sync.",
        )

    # 4. vocals_qa.json warnings
    if vocals_qa:
        v_findings = vocals_qa.get("findings") or []
        lang_uncertain_msg = ""
        for f in v_findings:
            if isinstance(f, dict) and f.get("code") == "vocal_language_uncertain":
                lang_uncertain_msg = str(f.get("message") or "").strip()
                break
        if lang_uncertain_msg or str(vocals_qa.get("language") or "").lower() == "unknown":
            add(
                "warning",
                "vocal_language_uncertain",
                lang_uncertain_msg or "Vocal language could not be detected confidently.",
                "Set the song's language explicitly (en or hu) in metadata and re-run vocals.",
            )

        audit = vocals_qa.get("audit") if isinstance(vocals_qa.get("audit"), dict) else {}
        sync_score = vocals_qa.get("sync_score")
        if sync_score is None:
            sync_score = audit.get("overall_sync_score")
        if isinstance(sync_score, (int, float)) and sync_score < 60:
            add(
                "error" if sync_score < 40 else "warning",
                "vocal_sync_low",
                f"Vocal sync score is low ({round(float(sync_score), 1)}/100).",
                "Verify lyrics.txt matches the recording, set the language explicitly, or run vocal self-repair.",
            )

        off_phrases = vocals_qa.get("off_phrases")
        if off_phrases is None:
            off_phrases = audit.get("off_phrases")
        if isinstance(off_phrases, (int, float)) and off_phrases > 0:
            add(
                "warning",
                "vocal_off_phrases",
                f"{int(off_phrases)} vocal phrase(s) are off-sync with the separated vocal stem.",
                "Inspect the flagged vocal phrases in REAPER or run self-repair.",
            )

    # 5. quality.json weak scores (< 55) or doubts
    summary_quality = summary.get("quality") if isinstance(summary.get("quality"), dict) else {}
    part_scores: Dict[str, Any] = {}
    if isinstance(quality_disk.get("parts"), dict):
        for part, pdata in quality_disk["parts"].items():
            if isinstance(pdata, dict):
                part_scores[part] = pdata.get("score")
    if not part_scores and isinstance(summary_quality.get("scores"), dict):
        part_scores = dict(summary_quality["scores"])

    for part, sc in part_scores.items():
        if isinstance(sc, (int, float)) and sc < 55:
            add(
                "warning",
                f"weak_quality_{part}",
                f"{str(part).title()} chart quality score is weak ({int(round(float(sc)))}/100).",
                f"Run self-repair or review the {part} track against its stem in REAPER.",
            )

    doubts: List[str] = []
    if isinstance(quality_disk.get("summary"), dict) and isinstance(quality_disk["summary"].get("doubts"), list):
        doubts = [str(d) for d in quality_disk["summary"]["doubts"] if str(d).strip()]
    elif isinstance(summary_quality.get("doubts"), list):
        doubts = [str(d) for d in summary_quality["doubts"] if str(d).strip()]
    if doubts:
        preview = " ".join(doubts[:2])
        suffix = f" (+{len(doubts) - 2} more)" if len(doubts) > 2 else ""
        add(
            "info",
            "quality_doubts",
            f"Quality check noted doubts: {preview}{suffix}",
            "Review the listed timestamps in REAPER or re-run quality check after edits.",
        )

    # 6. qa_report.json errors/warnings & BPM drift
    qa_errors = qa_report.get("error_count") if qa_report else summary.get("qa_errors", 0)
    qa_warnings = qa_report.get("warning_count") if qa_report else summary.get("qa_warnings", 0)
    if (isinstance(qa_errors, int) and qa_errors > 0) or qa_report.get("valid") is False:
        err_detail = ""
        for f in qa_report.get("findings") or []:
            if isinstance(f, dict) and f.get("severity") == "error":
                err_detail = f" ({f.get('message', '')})"
                break
        add(
            "error",
            "qa_midi_errors",
            f"MIDI validation reported {int(qa_errors or 1)} error(s){err_detail}.",
            "Fix MIDI validation errors in notes.mid before compiling for GHWT or Clone Hero.",
        )
    if isinstance(qa_warnings, int) and qa_warnings > 0:
        add(
            "warning",
            "qa_midi_warnings",
            f"MIDI validation reported {qa_warnings} warning(s).",
            "Review review_notes.md for exact MM:SS timestamps to polish in REAPER.",
        )

    drift_warnings = tempo_meta.get("drift_warnings") if isinstance(tempo_meta.get("drift_warnings"), list) else []
    qa_has_drift = any(
        isinstance(f, dict) and "drift" in str(f.get("code") or "").lower()
        for f in (qa_report.get("findings") or [])
    )
    if drift_warnings or qa_has_drift:
        n_drift = len(drift_warnings)
        msg = (
            f"Tempo map detected {n_drift} BPM drift segment(s) (live drummer or variable tempo)."
            if n_drift
            else "MIDI QA flagged BPM drift in the tempo map."
        )
        add(
            "warning",
            "bpm_drift",
            msg,
            "Verify the beat grid alignment in REAPER around tempo change markers.",
        )

    # 7. Outdated GHWT / Clone Hero exports
    builds = summary.get("builds") if isinstance(summary.get("builds"), dict) else {}
    notes_mid = rd_dir / "notes.mid"
    chart_mtime = notes_mid.stat().st_mtime if notes_mid.is_file() else None

    for build_key, folder_name, label, action in (
        ("ghwt", "GHWT_MOD", "GHWT mod build", "Re-compile the GHWT mod so in-game files include your latest chart."),
        ("clone_hero", "CLONE_HERO", "Clone Hero export", "Re-export the Clone Hero folder so it matches your latest notes.mid."),
    ):
        outdated = bool((builds.get(build_key) or {}).get("outdated"))
        if not outdated and chart_mtime is not None:
            made = max((p.stat().st_mtime for p in (rd_dir / folder_name).glob("*/song.ini")), default=None)
            if made is not None and chart_mtime > made + 2.0:
                outdated = True
        if outdated:
            add(
                "warning",
                f"outdated_{build_key}_export",
                f"{label} is outdated compared to the latest notes.mid.",
                action,
            )

    # 8. Unchecked / stale chart quality state
    q_state = str(summary_quality.get("state") or "")
    if not q_state:
        q_state = quality_state(paths, slug)
    if q_state in ("unchecked", "old_version", "changed"):
        state_msgs = {
            "unchecked": "Finished chart has not been quality-checked against its stems yet.",
            "old_version": "Chart was generated or checked with an older charter version.",
            "changed": "Chart (notes.mid) was modified since the last quality check.",
        }
        add(
            "info",
            f"chart_{q_state}",
            state_msgs[q_state],
            "Run Check / Self-Repair to verify chart accuracy against the stems.",
        )

    sev_rank = {"error": 0, "warning": 1, "info": 2}
    issues.sort(key=lambda item: sev_rank.get(item["severity"], 3))
    return issues
