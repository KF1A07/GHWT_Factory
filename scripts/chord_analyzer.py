"""Open-API lyrics lookup (LRCLIB) and 100% offline audio key/chord verification.

- `search_lrclib_lyrics(...)`: Queries the free, tokenless public LRCLIB API
  (`https://lrclib.net/api/search`) for English, Hungarian, and international song lyrics.
- `compare_lyrics_overlap(...)`: Computes word-level similarity between auto-transcribed
  Whisper lyrics and fetched reference lyrics so users can verify they matched the right song.
- `analyze_chords_from_stems(...)`: 100% local offline key & bar-by-bar chord detector
  using `librosa.feature.chroma_cqt` on separated `guitar.wav` + `bass.wav` (or `song.wav`).
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import tempfile
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import librosa
import numpy as np
import soundfile as sf
from scipy import signal

_NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

# Krumhansl-Schmuckler key profiles (major & minor)
_KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64)
_KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float64)


def _build_chord_templates() -> Tuple[List[str], np.ndarray]:
    """Build 24 L2-normalized major/minor triad templates (12 major + 12 minor)."""
    names: List[str] = []
    mats: List[np.ndarray] = []
    for root in range(12):
        maj = np.zeros(12, dtype=np.float64)
        maj[root] = 1.0
        maj[(root + 4) % 12] = 0.85
        maj[(root + 7) % 12] = 0.90
        maj /= np.linalg.norm(maj)
        names.append(_NOTE_NAMES[root])
        mats.append(maj)

        mn = np.zeros(12, dtype=np.float64)
        mn[root] = 1.0
        mn[(root + 3) % 12] = 0.85
        mn[(root + 7) % 12] = 0.90
        mn /= np.linalg.norm(mn)
        names.append(f"{_NOTE_NAMES[root]}m")
        mats.append(mn)
    return names, np.vstack(mats)  # (24, 12)


_CHORD_NAMES, _CHORD_TEMPLATES = _build_chord_templates()


def _to_ascii_folded(text: str) -> str:
    """Fold Hungarian & international accented Latin characters cleanly to ASCII."""
    trans = text.translate(_HU_TRANSLIT)
    decomposed = unicodedata.normalize("NFKD", trans)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _normalize_words(text: str) -> List[str]:
    clean = re.sub(r"\[[^\]]*\]", " ", text)
    clean = clean.replace("’", "'").replace("‘", "'").replace("'", "")
    clean = _to_ascii_folded(clean).lower()
    return [w for w in re.findall(r"[a-z]{2,}", clean)]


_YTDLP_ID_RE = re.compile(r"[\s_\-\.]*[\(\[][A-Za-z0-9_\-]{11}[\)\]]\s*$")
_YTDLP_DASH_ID_RE = re.compile(r"\s*[-–—]\s*(?=[A-Za-z0-9_\-]{11}\s*$)(?=.*[A-Z])(?=.*[a-z])(?=.*[0-9_\-])[A-Za-z0-9_\-]{11}\s*$")
_TOPIC_SUFFIX_RE = re.compile(r"\s*[-–—]\s*topic\s*$", re.IGNORECASE)
_JUNK_BRACKET_RE = re.compile(
    r"\s*[\(\[](?:"
    r"official\s*(?:hd\s*|4k\s*)?(?:music\s*)?(?:video|audio|lyric(?:s)?(?:\s*video)?|visualizer)|"
    r"(?:with\s+)?lyric(?:s)?(?:\s*video)?|"
    r"(?:hd|hq|4k|1080p|720p)\s*(?:music\s*)?(?:video|audio)?|"
    r"audio|320\s*kbps|"
    r"(?:\d{4}\s+)?remaster(?:ed)?(?:\s*\d{4})?|"
    r"radio\s*edit|album\s*version|single\s*version|deluxe\s*edition|bonus\s*track|"
    r"explicit|clean|live|visualizer|mv|topic"
    r")[\)\]]",
    re.IGNORECASE,
)
_LEADING_TRACKNO_RE = re.compile(r"^\s*\d{1,3}\s*(?:[\.\)\-_]|\s-\s)\s*")
_YEAR_PAREN_RE = re.compile(r"\s*[\(\[]?(19[5-9]\d|20[0-3]\d)[\)\]]?\s*$")
_HU_TRANSLIT = str.maketrans("áéíóöőúüűÁÉÍÓÖŐÚÜŰ", "aeiooouuuAEIOOOUUU")
_GENERIC_GENRES = {"music", "other", "unknown", "none", "general", "audio"}


def strip_download_junk(text: str) -> str:
    """Remove yt-dlp 11-char IDs ([u4GtXE6tMzs]), YouTube '- Topic' / video tags, and stray spacing."""
    cleaned = text.strip()
    # Iteratively strip trailing yt-dlp IDs, '- Topic' suffixes, and bracketed video/audio tags
    for _ in range(4):
        prev = cleaned
        cleaned = _YTDLP_ID_RE.sub("", cleaned).strip()
        cleaned = _YTDLP_DASH_ID_RE.sub("", cleaned).strip()
        cleaned = _TOPIC_SUFFIX_RE.sub("", cleaned).strip()
        cleaned = _JUNK_BRACKET_RE.sub("", cleaned).strip()
        if cleaned == prev:
            break
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned


def clean_artist_and_title(artist: str, title: str) -> Tuple[str, str]:
    """Clean artist & title tags: strip yt-dlp junk, YouTube '- Topic', and duplicated 'Artist - ' prefix in title."""
    clean_art = strip_download_junk(artist or "")
    clean_tit = strip_download_junk(title or "")

    # If title starts with "Artist - " (common on YouTube MP3 rips like "30Y - Pécsi Tánctanár"), deduplicate!
    if clean_art and clean_tit:
        art_fold = _to_ascii_folded(clean_art).lower().strip()
        for sep in (" - ", " – ", " — ", ": "):
            if sep in clean_tit:
                left, right = clean_tit.split(sep, 1)
                if _to_ascii_folded(left).lower().strip() == art_fold and right.strip():
                    clean_tit = right.strip()
                    break

    # If artist is still empty/unknown and title contains "Artist - Title", split it cleanly
    if (not clean_art or clean_art.lower() == "unknown artist") and clean_tit:
        for sep in (" - ", " – ", " — "):
            if sep in clean_tit:
                left, right = clean_tit.split(sep, 1)
                if left.strip() and right.strip():
                    clean_art = strip_download_junk(left)
                    clean_tit = strip_download_junk(right)
                    break

    # Normalize spaced digit+letter band names like "30 y" -> "30Y"
    clean_art = re.sub(r"\b(\d+)\s+([a-zA-Z])\b", lambda m: f"{m.group(1)}{m.group(2).upper()}", clean_art)
    return clean_art, clean_tit


def extract_audio_tags(audio_path: Path) -> Dict[str, Any]:
    """Read embedded metadata tags (ID3 / FLAC / OGG / MP4 / WAV) via mutagen and clean YouTube junk."""
    tags: Dict[str, Any] = {
        "artist": "",
        "title": "",
        "album": "",
        "year": None,
        "genre": "",
        "has_tags": False,
    }
    try:
        import mutagen

        mf = mutagen.File(str(audio_path), easy=True)
        if mf is None:
            return tags

        raw_artist = ""
        for key in ("artist", "albumartist", "performer"):
            if key in mf and mf[key]:
                raw_artist = str(mf[key][0]).strip()
                if raw_artist:
                    break

        raw_title = str(mf["title"][0]).strip() if ("title" in mf and mf["title"]) else ""
        raw_album = str(mf["album"][0]).strip() if ("album" in mf and mf["album"]) else ""

        year_val: Optional[int] = None
        for key in ("date", "originaldate", "year"):
            if key in mf and mf[key]:
                ym = re.search(r"(19[5-9]\d|20[0-3]\d)", str(mf[key][0]))
                if ym:
                    year_val = int(ym.group(1))
                    break

        raw_genre = ""
        if "genre" in mf and mf["genre"]:
            cand_g = str(mf["genre"][0]).strip()
            if cand_g and cand_g.lower() not in _GENERIC_GENRES:
                raw_genre = cand_g

        clean_art, clean_tit = clean_artist_and_title(raw_artist, raw_title)
        tags["artist"] = clean_art
        tags["title"] = clean_tit
        tags["album"] = strip_download_junk(raw_album)
        tags["year"] = year_val
        tags["genre"] = raw_genre
        tags["has_tags"] = bool(clean_art or clean_tit)
    except Exception:
        pass
    return tags


def make_clean_slug(artist: str, title: str, fallback: str = "song") -> str:
    """Create a clean ASCII-transliterated folder slug / GHWT checksum (supports EN, HU & accented bands)."""
    clean_art = strip_download_junk(artist) if artist and artist.strip().lower() != "unknown artist" else ""
    clean_tit = strip_download_junk(title)
    combined = f"{clean_art}_{clean_tit}" if (clean_art and clean_tit) else (clean_tit or clean_art or fallback)
    ascii_s = _to_ascii_folded(combined).lower()
    slug = re.sub(r"[^a-z0-9]+", "_", ascii_s).strip("_")
    return slug or "song"


def parse_audio_filename(filename: str) -> Dict[str, Any]:
    """Parse messy downloaded filenames (YouTube/yt-dlp/Bandcamp/MP3 rips) into clean artist, title, year, slug."""
    stem = Path(filename).stem

    # Strip yt-dlp [11-char ID] & bracketed tags BEFORE replacing underscores with spaces,
    # otherwise underscores inside IDs like `[sBzrzS1Ag_g]` break the 11-char ID pattern!
    stem = strip_download_junk(stem)

    # Replace underscores used as spaces unless explicit `_-_` separator is present
    if "_-_" in stem:
        stem = stem.replace("_-_", " - ").replace("_", " ")
    elif " " not in stem and "_" in stem:
        stem = stem.replace("_", " ")

    # Remove any remaining yt-dlp IDs, YouTube tags, and leading track numbers
    cleaned = strip_download_junk(stem)
    cleaned = _LEADING_TRACKNO_RE.sub("", cleaned).strip()
    cleaned = strip_download_junk(cleaned)

    year: Optional[int] = None
    ym = _YEAR_PAREN_RE.search(cleaned)
    if ym:
        year = int(ym.group(1))
        cleaned = cleaned[: ym.start()].strip(" -–—")

    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()

    artist = ""
    title = cleaned
    for sep in (" - ", " – ", " — "):
        if sep in cleaned:
            a, t = cleaned.split(sep, 1)
            artist = a.strip()
            title = t.strip()
            break

    norm_artist, title = clean_artist_and_title(artist, title)
    norm_query = re.sub(r"\b(\d+)\s+([a-zA-Z])\b", lambda m: f"{m.group(1)}{m.group(2).upper()}", cleaned)

    slug = make_clean_slug(norm_artist, title, fallback=cleaned)
    return {
        "artist": norm_artist,
        "title": title,
        "year": year,
        "slug": slug,
        "clean_query": norm_query,
        "had_separator": bool(norm_artist),
    }


def identify_song_from_audio(
    audio_path: Optional[Path] = None,
    filename: str = "",
    timeout: float = 6.0,
) -> Dict[str, Any]:
    """Identify Artist, Title, Year, Genre, Slug, and optional LRCLIB lyrics.

    Priority:
    1. Embedded audio metadata tags (ID3 / FLAC / OGG / MP4 via mutagen), with YouTube
       `- Topic` and duplicate `Artist - ` title prefixes cleaned automatically.
    2. Filename parsing fallback for any fields missing from embedded tags.
    3. LRCLIB lookup to fetch official lyrics (and refine artist/title ONLY when tags
       were missing — never letting an unrelated LRCLIB hit overwrite embedded tags!).
    """
    fname = filename or (audio_path.name if audio_path is not None else "")
    parsed = parse_audio_filename(fname) if fname else {
        "artist": "",
        "title": "",
        "year": None,
        "slug": "song",
        "clean_query": "",
        "had_separator": False,
    }
    tags = extract_audio_tags(audio_path) if (audio_path is not None and audio_path.exists()) else {
        "artist": "",
        "title": "",
        "album": "",
        "year": None,
        "genre": "",
        "has_tags": False,
    }

    has_tag_artist = bool(tags["artist"])
    has_tag_title = bool(tags["title"])

    # Embedded metadata takes strict priority over filename parsing!
    artist = tags["artist"] or parsed["artist"]
    title = tags["title"] or parsed["title"]
    artist, title = clean_artist_and_title(artist, title)
    year = tags["year"] or parsed["year"]
    genre = tags["genre"] or ""

    candidates: List[str] = []
    if artist and title:
        candidates.append(f"{artist} {title}")
    if parsed["clean_query"] and parsed["clean_query"] not in candidates and not (has_tag_artist and has_tag_title):
        candidates.append(parsed["clean_query"])

    # Tail-title fallback ONLY when artist is still unknown and filename had no separator
    tokens = parsed["clean_query"].split()
    if not artist and not parsed["had_separator"] and len(tokens) >= 3:
        tail = " ".join(tokens[1:])
        if tail not in candidates:
            candidates.append(tail)
        if len(tokens) >= 4:
            tail2 = " ".join(tokens[2:])
            if tail2 not in candidates:
                candidates.append(tail2)

    query_basis = f"{artist} {title}".strip() if (artist and title) else parsed["clean_query"]
    raw_compact = re.sub(r"[^a-z0-9]", "", _to_ascii_folded(query_basis).lower())
    tag_art_compact = re.sub(r"[^a-z0-9]", "", _to_ascii_folded(artist).lower()) if has_tag_artist else ""

    best_hit: Optional[Dict[str, Any]] = None
    best_score = -1.0
    for q in candidates:
        try:
            hits = search_lrclib_lyrics(query=q, timeout=timeout)
        except Exception:
            break
        for h in hits:
            art_c = re.sub(r"[^a-z0-9]", "", _to_ascii_folded(h["artist"]).lower())
            trk_c = re.sub(r"[^a-z0-9]", "", _to_ascii_folded(h["title"]).lower())
            # Guard: if embedded metadata gave us a real Artist, reject LRCLIB hits by completely different artists!
            if tag_art_compact and art_c and (tag_art_compact not in art_c and art_c not in tag_art_compact):
                continue
            score = 0.0
            rem_compact = raw_compact
            if art_c and art_c in rem_compact:
                score += 2.0
                rem_compact = rem_compact.replace(art_c, "", 1)
            if trk_c and trk_c in rem_compact:
                score += 2.5
            q_words = set(re.findall(r"[a-z0-9]{2,}", _to_ascii_folded(query_basis).lower()))
            h_words = set(re.findall(r"[a-z0-9]{2,}", _to_ascii_folded(f"{h['artist']} {h['title']}").lower()))
            if q_words and h_words:
                score += len(q_words & h_words) / float(max(1, len(h_words)))
            if score > best_score:
                best_score = score
                best_hit = h
        if best_hit and best_score >= 3.5:
            break

    plain_lyrics = ""
    matched_via = "metadata" if (has_tag_artist or has_tag_title) else "filename"
    confidence = 0.95 if (has_tag_artist and has_tag_title) else (0.7 if parsed["had_separator"] else 0.4)

    if best_hit and best_score >= 2.2:
        plain_lyrics = best_hit["plain_lyrics"]
        # Only let LRCLIB fill missing artist/title (keep verified embedded tags intact!)
        if not has_tag_artist:
            artist = best_hit["artist"]
        if not has_tag_title:
            trk = best_hit["title"]
            if trk == trk.lower() and trk:
                trk = trk[0].upper() + trk[1:]
            title = trk
        matched_via = "metadata+lrclib" if (has_tag_artist or has_tag_title) else "lrclib"
        confidence = round(min(1.0, max(confidence, best_score / 5.0)), 2)

    return {
        "artist": artist,
        "title": title,
        "year": year,
        "genre": genre,
        "slug": make_clean_slug(artist, title, fallback=parsed["slug"]),
        "matched_via": matched_via,
        "has_embedded_tags": bool(tags["has_tags"]),
        "confidence": confidence,
        "plain_lyrics": plain_lyrics,
    }


def identify_song_from_filename(filename: str, timeout: float = 6.0) -> Dict[str, Any]:
    """Parse downloaded filename and refine Artist/Title via free public LRCLIB lookup."""
    return identify_song_from_audio(audio_path=None, filename=filename, timeout=timeout)


def compare_lyrics_overlap(transcribed: str, reference: str) -> float:
    """Return 0.0..1.0 vocabulary overlap score between auto-transcribed and reference lyrics."""
    w1 = set(_normalize_words(transcribed))
    w2 = set(_normalize_words(reference))
    if not w1 or not w2:
        return 0.0
    inter = len(w1 & w2)
    denom = min(len(w1), len(w2))
    return round(min(1.0, inter / float(max(1, denom))), 3)


def search_lrclib_lyrics(
    query: str = "",
    artist: str = "",
    title: str = "",
    timeout: float = 8.0,
) -> List[Dict[str, Any]]:
    """Query free public LRCLIB API (no API key / no tokens) for matching song lyrics."""
    q_text = query.strip()
    if not q_text:
        parts = [p.strip() for p in (artist, title) if p and p.strip() and p.strip().lower() != "unknown artist"]
        q_text = " ".join(parts)
    if not q_text:
        return []

    url = f"https://lrclib.net/api/search?q={urllib.parse.quote(q_text)}"
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "GHWT_Factory/1.0 (Local GHWT:DE Charting Tool)",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = json.loads(resp.read().decode("utf-8"))

    results: List[Dict[str, Any]] = []
    seen = set()
    for item in raw if isinstance(raw, list) else []:
        plain = (item.get("plainLyrics") or "").strip()
        if not plain:
            # Strip LRC timestamps if only syncedLyrics exists
            synced = (item.get("syncedLyrics") or "").strip()
            if synced:
                plain = "\n".join(re.sub(r"^\[\d+:\d+(?:\.\d+)?\]\s*", "", ln) for ln in synced.splitlines()).strip()
        if not plain:
            continue
        art = str(item.get("artistName") or "").strip()
        trk = str(item.get("trackName") or "").strip()
        alb = str(item.get("albumName") or "").strip()
        dur = item.get("duration")
        dedup_key = (art.lower(), trk.lower(), plain[:80].lower())
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        results.append(
            {
                "artist": art,
                "title": trk,
                "album": alb,
                "duration": round(float(dur), 1) if dur else None,
                "has_synced": bool(item.get("syncedLyrics")),
                "plain_lyrics": plain,
                "source": "lrclib.net",
            }
        )
        if len(results) >= 6:
            break
    return results


def _load_mono_resampled(wav_path: Path, target_sr: int = 22050) -> np.ndarray:
    y, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    mono = np.mean(y, axis=1)
    if sr != target_sr:
        g = math.gcd(int(target_sr), int(sr))
        mono = signal.resample_poly(mono, int(target_sr) // g, int(sr) // g)
    return np.asarray(mono, dtype=np.float32)


def _load_any_audio_mono_resampled(audio_path: Path, target_sr: int = 22050) -> np.ndarray:
    """Load any audio file as mono float32 at target_sr (soundfile -> ffmpeg temp WAV -> librosa fallback)."""
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    try:
        return _load_mono_resampled(audio_path, target_sr=target_sr)
    except Exception:
        pass

    # Fallback via ffmpeg decoding directly to mono target_sr WAV (handles m4a/mp3/aac/opus cleanly)
    with tempfile.TemporaryDirectory(prefix="ghwt_chord_dec_") as tmp_dir:
        tmp_wav = Path(tmp_dir) / "decoded.wav"
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(audio_path),
            "-ar",
            str(int(target_sr)),
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(tmp_wav),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode == 0 and tmp_wav.exists() and tmp_wav.stat().st_size > 44:
                return _load_mono_resampled(tmp_wav, target_sr=target_sr)
        except FileNotFoundError:
            pass

    # Last-resort pure-Python fallback via librosa
    y, _ = librosa.load(str(audio_path), sr=target_sr, mono=True)
    return np.asarray(y, dtype=np.float32)


def _estimate_key(chroma_mean: np.ndarray) -> Tuple[str, float]:
    """Estimate musical key using Krumhansl-Schmuckler correlation."""
    best_key = "C"
    best_score = -2.0
    for root in range(12):
        maj_prof = np.roll(_KS_MAJOR, root)
        min_prof = np.roll(_KS_MINOR, root)
        cmaj = float(np.corrcoef(chroma_mean, maj_prof)[0, 1])
        cmin = float(np.corrcoef(chroma_mean, min_prof)[0, 1])
        if cmaj > best_score:
            best_score = cmaj
            best_key = _NOTE_NAMES[root]
        if cmin > best_score:
            best_score = cmin
            best_key = f"{_NOTE_NAMES[root]}m"
    return best_key, round(max(0.0, best_score), 3)


def verify_chords_against_detected(
    user_chords_text: str,
    detected_chords: Sequence[str],
) -> Optional[Dict[str, Any]]:
    """Compare user-supplied chord symbols against audio-detected chords (with smart Capo detection)."""
    if not user_chords_text or not user_chords_text.strip() or not detected_chords:
        return None

    import importlib

    intake_mod = importlib.import_module("scripts.00_intake")
    _, _, _, parsed_user = intake_mod.parse_chords_and_lyrics(user_chords_text, None, sanitize_fonts=True)
    if not parsed_user:
        return None

    # Map normalized chord roots (0..11) for robust comparison (ignores 7/sus/add embellishments)
    user_roots = {c.root_midi for c in parsed_user}
    det_roots = set()
    for sym in detected_chords:
        base = sym[:-1] if sym.endswith("m") else sym
        if base in _NOTE_NAMES:
            det_roots.add(_NOTE_NAMES.index(base))

    if not user_roots or not det_roots:
        return None

    overlap = len(user_roots & det_roots)
    score = round(overlap / float(len(user_roots)), 3)

    # Smart Capo check: test transposing user roots by +1..+11 semitones
    best_shift = 0
    best_shift_score = score
    for shift in range(1, 12):
        shifted = {(r + shift) % 12 for r in user_roots}
        sh_overlap = len(shifted & det_roots)
        sh_score = round(sh_overlap / float(len(user_roots)), 3)
        if sh_score > best_shift_score:
            best_shift_score = sh_score
            best_shift = shift

    if best_shift > 0 and (best_shift_score - score) >= 0.20 and best_shift_score >= 0.70:
        suggested_capo = best_shift
        transposed_match_percent = int(round(best_shift_score * 100))
    else:
        suggested_capo = 0
        transposed_match_percent = int(round(score * 100))

    if score >= 0.7:
        verdict = "STRONG MATCH"
    elif suggested_capo > 0:
        verdict = f"CAPO {suggested_capo} MATCH"
    elif score >= 0.45:
        verdict = "PARTIAL MATCH"
    else:
        verdict = "CHECK KEY / CAPO"

    return {
        "user_unique_roots": len(user_roots),
        "matched_roots": overlap,
        "match_ratio": score,
        "match_percent": int(round(score * 100)),
        "verdict": verdict,
        "suggested_capo": suggested_capo,
        "transposed_match_percent": transposed_match_percent,
        "user_chord_count": len(parsed_user),
    }


def _analyze_chords_from_signal(
    mix: np.ndarray,
    sr: int,
    bpm: float = 120.0,
    user_chords_text: str = "",
) -> Dict[str, Any]:
    """Run CQT chroma, Krumhansl-Schmuckler key, bar-by-bar chord matching, and verification."""
    hop = 512
    chroma = librosa.feature.chroma_cqt(y=mix, sr=sr, hop_length=hop)
    chroma_mean = np.mean(chroma, axis=1)
    key_est, key_conf = _estimate_key(chroma_mean)

    # Bar-by-bar chord estimation (4 beats per bar, or 2-beat half-bars on short clips)
    safe_bpm = max(60.0, min(200.0, float(bpm or 120.0)))
    bar_sec = 4.0 * (60.0 / safe_bpm)
    duration_sec = float(len(mix)) / float(sr)
    n_bars = max(1, int(duration_sec / bar_sec))

    bar_chords: List[Dict[str, Any]] = []
    raw_seq: List[str] = []
    for b in range(n_bars):
        t0 = b * bar_sec
        t1 = min(duration_sec, (b + 1) * bar_sec)
        f0 = librosa.time_to_frames(t0, sr=sr, hop_length=hop)
        f1 = max(f0 + 1, librosa.time_to_frames(t1, sr=sr, hop_length=hop))
        seg = chroma[:, f0 : min(chroma.shape[1], f1)]
        if seg.size == 0:
            continue
        vec = np.mean(seg, axis=1)
        norm = float(np.linalg.norm(vec))
        if norm < 1e-5:
            continue
        vec_n = vec / norm
        scores = _CHORD_TEMPLATES @ vec_n
        best_idx = int(np.argmax(scores))
        sym = _CHORD_NAMES[best_idx]
        conf = round(float(scores[best_idx]), 3)
        raw_seq.append(sym)
        bar_chords.append({"bar": b + 1, "start_sec": round(t0, 2), "chord": sym, "confidence": conf})

    # Format nicely into 4-bar lines for chords.txt
    lines = [f"Key: {key_est}", "[Detected Progression]"]
    for i in range(0, len(raw_seq), 4):
        lines.append("  ".join(raw_seq[i : i + 4]))
    chords_text = "\n".join(lines)

    # Top most frequent chords summary
    freq: Dict[str, int] = {}
    for c in raw_seq:
        freq[c] = freq.get(c, 0) + 1
    top_chords = [k for k, _ in sorted(freq.items(), key=lambda kv: -kv[1])[:6]]

    verification = verify_chords_against_detected(user_chords_text, raw_seq)
    return {
        "key": key_est,
        "key_confidence": key_conf,
        "bpm_used": round(safe_bpm, 2),
        "bar_count": len(bar_chords),
        "top_chords": top_chords,
        "chords_text": chords_text,
        "bar_chords": bar_chords,
        "verification": verification,
    }


def analyze_chords_from_audio(
    audio_path: Path,
    bpm: float = 120.0,
    user_chords_text: str = "",
) -> Dict[str, Any]:
    """Estimate musical key and bar-by-bar chord progression directly from raw audio (pre-stem)."""
    sr = 22050
    mix = _load_any_audio_mono_resampled(Path(audio_path), target_sr=sr)
    return _analyze_chords_from_signal(mix, sr=sr, bpm=bpm, user_chords_text=user_chords_text)


def analyze_chords_from_stems(
    stems_dir: Path,
    bpm: float = 120.0,
    user_chords_text: str = "",
) -> Dict[str, Any]:
    """Estimate musical key and bar-by-bar chord progression offline from separated stems."""
    sr = 22050
    gtr_path = stems_dir / "guitar.wav"
    bass_path = stems_dir / "bass.wav"
    other_path = stems_dir / "other.wav"
    song_path = stems_dir / "song.wav"

    # Blend harmonic stems (guitar + bass + subtle other) for cleanest chord chroma
    parts: List[np.ndarray] = []
    if gtr_path.exists():
        parts.append(_load_mono_resampled(gtr_path, sr) * 0.55)
    if bass_path.exists():
        parts.append(_load_mono_resampled(bass_path, sr) * 0.45)
    if other_path.exists():
        parts.append(_load_mono_resampled(other_path, sr) * 0.25)

    if parts:
        min_len = min(len(p) for p in parts)
        mix = sum(p[:min_len] for p in parts).astype(np.float32)
    elif song_path.exists():
        mix = _load_mono_resampled(song_path, sr)
    else:
        raise FileNotFoundError(f"No stem WAV files found in {stems_dir}")

    if float(np.max(np.abs(mix))) < 1e-4 and song_path.exists():
        mix = _load_mono_resampled(song_path, sr)

    return _analyze_chords_from_signal(mix, sr=sr, bpm=bpm, user_chords_text=user_chords_text)
