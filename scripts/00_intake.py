"""Stage 00: Intake validation, metadata extraction, and lyrics/chords blueprint generation.

Reads `inbox/<slug>/`:
- `audio.<flac|wav|mp3|ogg|m4a>` (required)
- `meta.yaml` (optional; falls back to audio tags and folder slug)
- `lyrics.txt` (optional; English or Hungarian lyrics with optional [Section] headers and `#` talkies)
- `chords.txt` (optional; Ultimate Guitar / Gitártab chord sheet with optional Capo & section headers)
- `instruments.mid` (optional; pre-generated instrument chart)

Writes `work/<slug>/blueprint.json` validated via Pydantic.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

# Allow running both as `python scripts/00_intake.py` and `import scripts.00_intake`
if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.chord_analyzer import clean_artist_and_title, extract_audio_tags, strip_download_junk
from scripts.common import (
    AUDIO_EXTENSIONS,
    ChordItem,
    LyricLineSpec,
    SectionSpec,
    SongBlueprint,
    SongMeta,
    bootstrap_env,
    load_config,
    load_manifest,
    mark_stage_done,
    mark_stage_failed,
    mark_stage_running,
    resolve_paths,
)
from scripts.hu_syllabify import (
    _INLINE_STAGE_NOTE_RE,
    _TRAILING_REPEAT_RE,
    detect_lyrics_language,
    parse_lyric_line,
)
from scripts.languages import UNKNOWN, normalize_language

# Matches section headers like "[Verse 1]", "[Verse 1: Hetfield]", "[Refrén]", "Refr A:", "Chorus:", etc.
_SECTION_BRACKET_RE = re.compile(r"^\s*\[([^\[\]]{1,64})\]\s*$")
_SECTION_KEYWORDS = (
    r"guitar\s+intro|drum\s+intro|acoustic\s+intro|intro|"
    r"verse|verze|versszak|pre-?chorus|post-?chorus|el[őö]-?refr[ée]n|"
    r"chorus|refrain|hook|refr[ée]n|refr\.?|ref\.?|"
    r"bridge|[áa]tvezet[ée]s|h[íi]d|breakdown|build-?up|"
    r"(?:guitar|bass|drum|keyboard|synth|organ|piano)\s+solo|solo|sz[óo]l[óo]|git[áa]rsz[óo]l[óo]|dob(?:sz[óo]l[óo])?|"
    r"basszus(?:sz[óo]l[óo])?|outro|coda|ending|fade\s*out|bevezet[őö]|bevezet[ée]s|lez[áa]r[áa]s|v[ée]ge|"
    r"hangszeres(?:\s+r[ée]sz)?|instrumental(?:\s+break)?|interlude|k[öő]zj[áa]t[ée]k"
)
_SECTION_COLON_RE = re.compile(
    rf"^\s*(?:{_SECTION_KEYWORDS})(?:\s+[a-z0-9]{{1,3}}|\s*\d+)?\s*\.?\s*:\s*$",
    re.IGNORECASE,
)
# Bare named section line without colon (e.g. "Refr B", "Refrén A", "Refrén", "Chorus 2")
_SECTION_BARE_HEADER_RE = re.compile(
    rf"^\s*({_SECTION_KEYWORDS})(?:\s+([a-z0-9]{{1,3}})|\s*(\d+))?\s*\.?\s*:?\s*$",
    re.IGNORECASE,
)
# Named section repeat reference (e.g. "3X Refr B", "3X Refrén A", "Refrén x2", "2x Chorus", "Repeat Chorus")
_SECTION_REF_PREFIX_RE = re.compile(
    rf"^\s*(?:(\d+)\s*x|x\s*(\d+))\s+({_SECTION_KEYWORDS})(?:\s+([a-z0-9]{{1,3}})|\s*(\d+))?\s*\.?\s*:?\s*$",
    re.IGNORECASE,
)
_SECTION_REF_SUFFIX_RE = re.compile(
    rf"^\s*({_SECTION_KEYWORDS})(?:\s+([a-z0-9]{{1,3}})|\s*(\d+))?\s*\.?\s*:?\s*[\(\[]?(?:(\d+)\s*x|x\s*(\d+))[\)\]]?\s*$",
    re.IGNORECASE,
)
_SECTION_END_MARKER_RE = re.compile(
    r"[\(\[]\s*(?:(?:refr(?:[ée]n)?|verze|chorus|verse|sz[óo]l[óo])\s+(?:v[ée]ge|end)|end\s+(?:chorus|verse|solo))\s*[\)\]]",
    re.IGNORECASE,
)
_SECTION_PAREN_RE = re.compile(
    rf"^\s*\(\s*({_SECTION_KEYWORDS})(?:\s*[a-z0-9]{{1,3}})?(?:\s*\d*x|\s*x\d+)?\s*\.?\s*\)\s*$",
    re.IGNORECASE,
)
_NON_LYRIC_MARKER_RE = re.compile(
    r"^\s*(?:[\(\[]?\s*(?:\d+\s*x|x\s*\d+|repeat(?:\s*\d*x|\s*x\d+)?|ism\.?|ism[ée]tl[ée]s|csend|sz[üű]net|nevet[ée]s|taps|fade\s*out)\s*[\)\]]?)\s*$",
    re.IGNORECASE,
)
_LINE_MULT_SUFFIX_RE = re.compile(
    r"^(.*?)(?:\s+|\.{2,}\s*)[\(\[]?\s*(?:(?:repeat\s*)?(?:(\d+)\s*x|x\s*(\d+)))\s*[\)\]]?\s*$",
    re.IGNORECASE,
)
_STANDALONE_MULT_RE = re.compile(
    r"^\s*[\(\[]?\s*(?:(?:repeat\s*)?(?:(\d+)\s*x|x\s*(\d+)))\s*[\)\]]?\s*$",
    re.IGNORECASE,
)

# Ultimate Guitar / Gitártab chord token pattern (including Hungarian 'H' = B natural and UG extensions)
_CHORD_TOKEN_RE = re.compile(
    r"^([A-GH])([#b]?)"
    r"(mmaj13|mmaj9|mmaj7|m\(maj7\)|minmaj7|mM7|maj13|maj9|maj7|maj|min9|min7|min|M7|m7b5|m13|m11|m9|m7|m6|madd9|m|"
    r"dim7|dim|aug7|aug|7sus4|7sus2|sus2|sus4|sus|add11|add9|add4|add2|6/9|13|11|9|7|6|5)?"
    r"(?:/([A-GH][#b]?))?\*?$"
)

# Ultimate Guitar / tab-site metadata & ASCII guitar tab lines (must NOT become sung lyrics)
_CAPO_LINE_RE = re.compile(r"^\s*capo\s*:?\s*(?:no\s*capo|none|0|(\d{1,2})(?:st|nd|rd|th)?(?:\s*fret)?)\s*$", re.IGNORECASE)
_TAB_META_LINE_RE = re.compile(
    r"^\s*(?:tuning|strumming(?:\s+pattern)?|tempo|bpm|chords?\s+used|tab(?:bed)?\s+by|transcribed\s+by|author|difficulty|artist|song|title)\s*[:\-].*$",
    re.IGNORECASE,
)
_ASCII_TAB_STAFF_RE = re.compile(r"^\s*[eBGDAE]\|[\-0-9hHpPbBrRsS/\\~xX|().\s]{3,}\s*$")
_NO_CHORD_TOKEN_RE = re.compile(r"^(?:N\.?C\.?|x|\/|\\|-+)$", re.IGNORECASE)

_CANON_PITCH_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

_PITCH_CLASS_MAP: Dict[str, int] = {
    "C": 0,
    "C#": 1,
    "Db": 1,
    "D": 2,
    "D#": 3,
    "Eb": 3,
    "E": 4,
    "F": 5,
    "F#": 6,
    "Gb": 6,
    "G": 7,
    "G#": 8,
    "Ab": 8,
    "A": 9,
    "A#": 10,
    "Bb": 10,
    "B": 11,
    "H": 11,
}

_SECTION_MAP = {
    "bevezeto": "intro",
    "bevezetes": "intro",
    "intro": "intro",
    "guitarintro": "intro",
    "drumintro": "intro",
    "acousticintro": "intro",
    "verze": "verse",
    "versszak": "verse",
    "verse": "verse",
    "elorefren": "pre_chorus",
    "prechorus": "pre_chorus",
    "pre_chorus": "pre_chorus",
    "postchorus": "post_chorus",
    "post_chorus": "post_chorus",
    "refren": "chorus",
    "refr": "chorus",
    "ref": "chorus",
    "chorus": "chorus",
    "refrain": "chorus",
    "hook": "chorus",
    "atvezetes": "bridge",
    "hid": "bridge",
    "bridge": "bridge",
    "breakdown": "breakdown",
    "buildup": "buildup",
    "gitarszolo": "gtr_solo",
    "guitarsolo": "gtr_solo",
    "szolo": "gtr_solo",
    "solo": "gtr_solo",
    "dobszolo": "drum_solo",
    "drumsolo": "drum_solo",
    "dob": "drum_solo",
    "basszusszolo": "bass_solo",
    "basssolo": "bass_solo",
    "basszus": "bass_solo",
    "keyboardsolo": "keys_solo",
    "synthsolo": "keys_solo",
    "organsolo": "keys_solo",
    "pianosolo": "keys_solo",
    "hangszeres": "instrumental",
    "hangszeresresz": "instrumental",
    "instrumental": "instrumental",
    "instrumentalbreak": "instrumental",
    "interlude": "interlude",
    "kozjatek": "interlude",
    "outro": "outro",
    "coda": "outro",
    "ending": "outro",
    "fadeout": "outro",
    "lezaras": "outro",
    "vege": "outro",
}
_HU_SECTION_MAP = _SECTION_MAP


def _strip_performer_tag(raw_section: str) -> str:
    """Strip Genius/UG performer suffix like 'Verse 1: Hetfield' or 'Guitar Solo - Slash'."""
    cleaned = raw_section.strip()
    m = re.match(rf"^((?:{_SECTION_KEYWORDS})(?:\s+[a-z0-9]{{1,3}}|\s*\d+)?)\s*(?::|\s[-–—]\s).+$", cleaned, re.IGNORECASE)
    return m.group(1).strip() if m else cleaned


def _canonical_section_alias(keyword: str, qualifier: Optional[str] = None) -> str:
    """Normalize section labels so 'Refr A:', 'Refrén A', and 'Chorus A' share canonical alias 'chorus_a'."""
    base_ascii = re.sub(r"[^a-z]", "", _strip_accents_ascii(keyword).lower())
    canon = _SECTION_MAP.get(base_ascii, base_ascii or "section")
    if qualifier:
        q = re.sub(r"[^a-z0-9]", "", _strip_accents_ascii(qualifier).lower())
        if q:
            return f"{canon}_{q}"
    return canon


def _norm_line_compare(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", _strip_accents_ascii(text).lower()).strip()


def _detect_hungarian_h_notation(chords_text: str) -> bool:
    """Return True ONLY when 'H' (German/Hungarian B natural) appears on an actual chord line.

    Prevents English lyrics containing words like 'Hm' inside a chord sheet from
    falsely triggering Hungarian H/B notation (which would turn English B chords into Bb).
    """
    for raw_line in chords_text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        if re.match(r"^(?:key|hangnem)\s*:\s*H[#b]?m?\s*$", stripped, re.IGNORECASE):
            return True
        if not re.search(r"(?:^|[\s|])H(?:m|7|maj|dim|aug|sus|5|6|9|\b)", stripped):
            continue
        # Verify the line is actually a chord line (or inline [Section] + chords)
        candidate = re.sub(r"^\[[^\[\]]{1,64}\]\s+", "", stripped)
        is_ch, _ = _is_chord_line(candidate, uses_hungarian_h=True)
        if is_ch:
            return True
    return False


def expand_song_sheet(text: str, is_chords: bool = False) -> str:
    """Expand common English & Hungarian lyric-site & guitar-tab quirks before parsing.

    Handles:
    - Named section definitions & back-references (`Refr A:` ... `(refr vége)` -> `3X Refrén A`,
      `Chorus:` -> `2x Chorus`, `Refr B` -> `3X Refr B`, `Chorus x2`, bare section recall).
    - End-of-stanza repeat multipliers (`... 2x`, `... 4x`, `... (x2)`, `(repeat 2x)`).
    - Standalone multiplier lines (`2x`, `(x3)`) immediately following a stanza.
    - Inline mid-stanza repeat annotations without double-expanding adjacent repeated lines.
    - Inline section-end markers (`(refr vége)`, `(end chorus)`).
    """
    raw_lines = text.splitlines()
    out_lines: List[str] = []
    stored_sections: Dict[str, List[str]] = {}
    capturing_alias: Optional[str] = None
    capturing_buf: List[str] = []

    stanza_buf: List[str] = []  # current contiguous stanza lines (for end-of-stanza 2x/4x expansion)
    last_stanza_lines: List[str] = []

    uses_h = _detect_hungarian_h_notation(text) if is_chords else False

    def flush_capture() -> None:
        nonlocal capturing_alias, capturing_buf
        if capturing_alias and capturing_buf:
            stored_sections[capturing_alias] = list(capturing_buf)
        capturing_alias = None
        capturing_buf = []

    def flush_stanza() -> None:
        nonlocal stanza_buf, last_stanza_lines
        if not stanza_buf:
            return
        # Check if the LAST line of a multi-line stanza ends with a repeat multiplier (e.g. "... 2x", "... 4x")
        mult = 1
        last_line = stanza_buf[-1]
        is_last_ch = _is_chord_line(last_line, uses_h)[0] if is_chords else False
        if not is_last_ch and len(stanza_buf) >= 2:
            mm = _LINE_MULT_SUFFIX_RE.match(last_line)
            if mm and mm.group(1).strip():
                n_val = int(mm.group(2) or mm.group(3))
                if 2 <= n_val <= 8:
                    cleaned_last = mm.group(1).strip()
                    stanza_buf[-1] = cleaned_last
                    mult = n_val

        # Also clean inline "(x3)" / "2x" annotations on lines (never leave bare "2x"/"4x" as sung lyrics!)
        expanded_once: List[str] = []
        for idx, sl in enumerate(stanza_buf):
            if is_chords and _is_chord_line(sl, uses_h)[0]:
                expanded_once.append(sl)
                continue
            mm = _LINE_MULT_SUFFIX_RE.match(sl)
            if mm and mm.group(1).strip():
                expanded_once.append(mm.group(1).strip())
            else:
                expanded_once.append(sl)

        block_out: List[str] = []
        for rep in range(mult):
            if rep > 0:
                block_out.append("")
            block_out.extend(expanded_once)

        out_lines.extend(block_out)
        if capturing_alias is not None:
            capturing_buf.extend(block_out)
        last_stanza_lines = list(expanded_once)
        stanza_buf = []

    n_raw = len(raw_lines)
    for idx, raw in enumerate(raw_lines):
        stripped = raw.strip()

        # Blank line closes current stanza (and closes captured section if it already has content)
        if not stripped:
            flush_stanza()
            if capturing_alias and capturing_buf:
                flush_capture()
            out_lines.append("")
            continue

        # 1. Explicit repeat reference to a named section: "3X Refr B", "3X Refrén A", "Refrén x2"
        ref_pref = _SECTION_REF_PREFIX_RE.match(stripped)
        ref_suff = _SECTION_REF_SUFFIX_RE.match(stripped) if not ref_pref else None
        if ref_pref or ref_suff:
            flush_stanza()
            flush_capture()
            if ref_pref:
                mult = max(1, min(8, int(ref_pref.group(1) or ref_pref.group(2))))
                kw, qual = ref_pref.group(3), ref_pref.group(4) or ref_pref.group(5)
            else:
                kw, qual = ref_suff.group(1), ref_suff.group(2) or ref_suff.group(3)
                mult = max(1, min(8, int(ref_suff.group(4) or ref_suff.group(5))))
            alias = _canonical_section_alias(kw, qual)
            # Fall back to generic chorus alias if specific letter wasn't stored
            stored = stored_sections.get(alias) or (stored_sections.get("chorus") if alias.startswith("chorus") else None)
            label = f"{kw} {qual}".strip() if qual else kw.strip()
            if stored:
                for rep in range(mult):
                    out_lines.append(f"[{label}]")
                    out_lines.extend(stored)
                    out_lines.append("")
            else:
                out_lines.append(f"[{label}]")
            continue

        # 2. Standalone multiplier line ("2x", "(x3)") right after a stanza -> repeat last stanza (N-1) more times
        sm = _STANDALONE_MULT_RE.match(stripped)
        if sm:
            flush_stanza()
            n_val = max(1, min(8, int(sm.group(1) or sm.group(2))))
            if n_val >= 2 and last_stanza_lines:
                for _ in range(n_val - 1):
                    out_lines.append("")
                    out_lines.extend(last_stanza_lines)
                    if capturing_alias is not None:
                        capturing_buf.extend(last_stanza_lines)
            continue

        # 3. Section header definition or bare section recall ("Refr A:", "Refr B", "[Refrén]", "(refrén)")
        bm = _SECTION_BRACKET_RE.match(stripped)
        pm = _SECTION_PAREN_RE.match(stripped) if not bm else None
        bare_m = _SECTION_BARE_HEADER_RE.match(stripped) if (not bm and not pm) else None

        # For bare_m (e.g. "Refr B" or "Refr A:" without brackets), make sure it's not a chord-only line
        if bare_m and is_chords and _is_chord_line(stripped, uses_h)[0]:
            bare_m = None

        if bm or pm or bare_m:
            flush_stanza()
            flush_capture()
            last_stanza_lines = []
            if bm:
                raw_sec = _strip_performer_tag(bm.group(1).strip())
                m_in = _SECTION_BARE_HEADER_RE.match(raw_sec)
                alias = _canonical_section_alias(m_in.group(1), m_in.group(2) or m_in.group(3)) if m_in else _canonical_section_alias(raw_sec)
                label = raw_sec
            elif pm:
                raw_sec = pm.group(1).strip()
                alias = _canonical_section_alias(raw_sec)
                label = raw_sec
            else:
                kw, qual = bare_m.group(1), bare_m.group(2) or bare_m.group(3)
                alias = _canonical_section_alias(kw, qual)
                label = f"{kw.rstrip(':.')} {qual}".strip() if qual else kw.rstrip(":.").strip()

            # Check if next non-empty line is another header/EOF -> if so and alias is already stored, recall it!
            next_nonempty = ""
            for j in range(idx + 1, n_raw):
                if raw_lines[j].strip():
                    next_nonempty = raw_lines[j].strip()
                    break
            is_recall = (
                alias in stored_sections
                and (
                    not next_nonempty
                    or bool(_SECTION_BRACKET_RE.match(next_nonempty))
                    or bool(_SECTION_PAREN_RE.match(next_nonempty))
                    or bool(_SECTION_REF_PREFIX_RE.match(next_nonempty))
                    or bool(_SECTION_REF_SUFFIX_RE.match(next_nonempty))
                )
            )
            if is_recall:
                out_lines.append(f"[{label}]")
                out_lines.extend(stored_sections[alias])
                out_lines.append("")
            else:
                out_lines.append(f"[{label}]")
                capturing_alias = alias
                capturing_buf = []
            continue

        # 4. Explicit inline section-end marker "(refr vége)" / "(refrén vége)"
        has_end_marker = bool(_SECTION_END_MARKER_RE.search(stripped))
        if has_end_marker:
            cleaned = _SECTION_END_MARKER_RE.sub("", stripped).strip()
            if cleaned:
                stanza_buf.append(cleaned)
            flush_stanza()
            flush_capture()
            out_lines.append("")
            continue

        stanza_buf.append(raw)

    flush_stanza()
    flush_capture()
    return "\n".join(out_lines)


# Backwards-compatible alias
expand_hungarian_song_sheet = expand_song_sheet


def _strip_accents_ascii(text: str) -> str:
    table = str.maketrans(
        "áéíóöőúüűÁÉÍÓÖŐÚÜŰ",
        "aeiooouuuAEIOOOUUU",
    )
    return text.translate(table)


def normalize_section_midi_name(raw_name: str, seen_counts: Dict[str, int]) -> str:
    """Convert section header text into GHWT/RB MIDI `[section <name>]` token."""
    cleaned_raw = _strip_performer_tag(raw_name)
    ascii_name = _strip_accents_ascii(cleaned_raw).strip().lower()
    m = re.match(r"^([a-z\s\-_]+?)(?:\s*(\d+))?$", ascii_name)
    if m:
        base_raw, explicit_num = m.group(1), m.group(2)
    else:
        base_raw, explicit_num = ascii_name, None

    key = re.sub(r"[\s\-]+", "_", base_raw.strip())
    key = _SECTION_MAP.get(key.replace("_", ""), _SECTION_MAP.get(key, key))
    key = re.sub(r"[^a-z0-9_]", "", key) or "section"

    if explicit_num:
        candidate = f"{key}_{explicit_num}"
    elif key in ("intro", "outro", "bridge", "gtr_solo", "drum_solo", "bass_solo", "keys_solo", "breakdown"):
        count = seen_counts.get(key, 0) + 1
        seen_counts[key] = count
        candidate = key if count == 1 else f"{key}_{count}"
        return candidate
    else:
        count = seen_counts.get(key, 0) + 1
        seen_counts[key] = count
        candidate = f"{key}_{count}"
        return candidate

    # Avoid exact duplicates even with explicit numbers
    count = seen_counts.get(candidate, 0) + 1
    seen_counts[candidate] = count
    if count > 1:
        return f"{candidate}_{count}"
    return candidate


def find_audio_file(song_dir: Path) -> Path:
    """Locate required `audio.<ext>` (or first supported audio file) inside inbox/<slug>/."""
    for ext in AUDIO_EXTENSIONS:
        candidate = song_dir / f"audio{ext}"
        if candidate.exists():
            return candidate
    for child in sorted(song_dir.iterdir()):
        if child.is_file() and child.suffix.lower() in AUDIO_EXTENSIONS:
            return child
    raise FileNotFoundError(
        f"No audio file ({', '.join(AUDIO_EXTENSIONS)}) found in {song_dir}"
    )


def extract_metadata(song_dir: Path, audio_path: Path, slug: str) -> SongMeta:
    """Resolve SongMeta from meta.yaml -> embedded audio tags -> folder slug."""
    meta_dict: Dict[str, object] = {}

    # 1. Try embedded audio tags via mutagen (auto-strips YouTube '- Topic', yt-dlp IDs & duplicate 'Artist - ')
    tags = extract_audio_tags(audio_path)
    if tags.get("artist"):
        meta_dict["artist"] = tags["artist"]
    if tags.get("title"):
        meta_dict["title"] = tags["title"]
    if tags.get("year"):
        meta_dict["year"] = tags["year"]
    if tags.get("genre"):
        meta_dict["genre"] = tags["genre"]

    # 2. Override with meta.yaml if present
    meta_yaml = song_dir / "meta.yaml"
    if meta_yaml.exists():
        loaded = yaml.safe_load(meta_yaml.read_text(encoding="utf-8")) or {}
        if isinstance(loaded, dict):
            for k in (
                "artist",
                "title",
                "year",
                "genre",
                "language",
                "guitar_source",
                "lead_in_sec",
                "start_trim_sec",
                "outro_sec",
                "song_end_sec",
            ):
                if loaded.get(k) is not None:
                    meta_dict[k] = loaded[k]

    # 3. Fallback from folder slug
    if not meta_dict.get("title"):
        if "_-_" in slug:
            a, t = slug.split("_-_", 1)
            meta_dict.setdefault("artist", a.replace("_", " ").strip().title())
            meta_dict["title"] = t.replace("_", " ").strip().title()
        elif " - " in slug:
            a, t = slug.split(" - ", 1)
            meta_dict.setdefault("artist", a.strip())
            meta_dict["title"] = t.strip()
        else:
            meta_dict["title"] = slug.replace("_", " ").replace("-", " ").strip().title()

    # 4. Sanitize download junk ([u4GtXE6tMzs], '- Topic', (Official Video), duplicated 'Artist - ' prefix)
    raw_artist, raw_title = clean_artist_and_title(
        str(meta_dict.get("artist") or ""),
        str(meta_dict.get("title") or slug),
    )

    instruments_mid = song_dir / "instruments.mid"
    return SongMeta(
        slug=slug,
        artist=raw_artist or "Unknown Artist",
        title=raw_title or slug,
        year=int(meta_dict["year"]) if meta_dict.get("year") else None,
        genre=str(meta_dict.get("genre") or "Alternative Rock"),
        language=normalize_language(meta_dict.get("language")),
        guitar_source=str(meta_dict.get("guitar_source") or "auto").strip().lower(),
        source_audio=str(audio_path.resolve()),
        has_lyrics=(song_dir / "lyrics.txt").exists(),
        has_chords=(song_dir / "chords.txt").exists(),
        has_instruments_midi=instruments_mid.exists(),
        instruments_midi_path=str(instruments_mid.resolve()) if instruments_mid.exists() else None,
        lead_in_sec=float(meta_dict["lead_in_sec"]) if meta_dict.get("lead_in_sec") is not None else None,
        start_trim_sec=max(0.0, float(meta_dict.get("start_trim_sec") or 0.0)),
        outro_sec=float(meta_dict["outro_sec"]) if meta_dict.get("outro_sec") is not None else None,
        song_end_sec=float(meta_dict["song_end_sec"]) if meta_dict.get("song_end_sec") is not None else None,
    )


def _parse_chord_token(
    token: str,
    uses_hungarian_h: bool,
    section: str,
    capo_semitones: int = 0,
) -> Optional[ChordItem]:
    cleaned = token.strip().strip("|()[].,;")
    if not cleaned:
        return None
    m = _CHORD_TOKEN_RE.match(cleaned)
    if not m:
        return None

    root_letter, accidental, qual_raw, bass_raw = m.groups()
    if root_letter == "H":
        norm_root = "B" + accidental
    elif root_letter == "B" and not accidental and uses_hungarian_h:
        norm_root = "Bb"
    else:
        norm_root = root_letter + accidental

    root_midi = _PITCH_CLASS_MAP.get(norm_root, 0)
    if capo_semitones:
        root_midi = (root_midi + capo_semitones) % 12
        norm_root = _CANON_PITCH_NAMES[root_midi]

    qual_raw = qual_raw or ""
    if qual_raw.startswith("m") and not qual_raw.startswith("maj"):
        quality = "min"
    elif "dim" in qual_raw:
        quality = "dim"
    elif "aug" in qual_raw:
        quality = "aug"
    elif "sus" in qual_raw:
        quality = "sus"
    elif qual_raw == "5":
        quality = "5"
    elif "7" in qual_raw:
        quality = "7"
    else:
        quality = "maj"

    norm_symbol = f"{norm_root}{qual_raw}"
    if bass_raw:
        norm_bass = "B" + bass_raw[1:] if bass_raw.startswith("H") else bass_raw
        if capo_semitones and norm_bass in _PITCH_CLASS_MAP:
            norm_bass = _CANON_PITCH_NAMES[(_PITCH_CLASS_MAP[norm_bass] + capo_semitones) % 12]
        norm_symbol = f"{norm_symbol}/{norm_bass}"

    return ChordItem(
        symbol=cleaned.rstrip("*"),
        normalized_symbol=norm_symbol,
        root_midi=root_midi,
        quality=quality,
        section=section,
    )


_REPEAT_TOKEN_RE = re.compile(r"^[\(\[]?(?:x(\d+)|(\d+)x)[\)\]]?$", re.IGNORECASE)


def _is_chord_line(
    line: str,
    uses_hungarian_h: bool,
    capo_semitones: int = 0,
) -> Tuple[bool, List[ChordItem]]:
    tokens = [t for t in re.split(r"[\s|]+", line.strip()) if t]
    if not tokens:
        return False, []
    parsed: List[ChordItem] = []
    repeat_mult = 1
    non_repeat_count = 0
    for tok in tokens:
        rm = _REPEAT_TOKEN_RE.match(tok)
        if rm:
            repeat_mult = max(1, min(8, int(rm.group(1) or rm.group(2))))
            continue
        if _NO_CHORD_TOKEN_RE.match(tok):
            continue
        non_repeat_count += 1
        c = _parse_chord_token(tok, uses_hungarian_h, section="verse_1", capo_semitones=capo_semitones)
        if c is not None:
            parsed.append(c)
    if non_repeat_count == 0 or not parsed:
        return False, []
    ratio = len(parsed) / float(non_repeat_count)
    if ratio >= 0.6:
        if repeat_mult > 1:
            repeated: List[ChordItem] = []
            for _ in range(repeat_mult):
                repeated.extend(c.model_copy() for c in parsed)
            return True, repeated
        return True, parsed
    return False, []


def parse_chords_and_lyrics(
    chords_text: Optional[str],
    lyrics_text: Optional[str],
    sanitize_fonts: bool = True,
    language: str = "auto",
) -> Tuple[Optional[str], List[SectionSpec], List[LyricLineSpec], List[ChordItem]]:
    """Parse optional chords.txt and lyrics.txt into structured sections, chords, and lyrics."""
    seen_sections: Dict[str, int] = {}
    sections: List[SectionSpec] = []
    sections_by_midi: Dict[str, SectionSpec] = {}
    chords_flat: List[ChordItem] = []
    extracted_key: Optional[str] = None
    capo_semitones: int = 0
    chord_embedded_lyrics: List[Tuple[str, str]] = []  # (section_midi, line)

    def ensure_section(display_name: str) -> SectionSpec:
        midi_name = normalize_section_midi_name(display_name, seen_sections)
        sec = SectionSpec(name=display_name.strip(), midi_name=midi_name)
        sections.append(sec)
        sections_by_midi[midi_name] = sec
        return sec

    # 1. Parse chords.txt if present (expanding named chorus repeats like "3X Refr B", "2x Chorus", etc.)
    if chords_text:
        chords_text = expand_song_sheet(chords_text, is_chords=True)
        uses_hungarian_h = _detect_hungarian_h_notation(chords_text)
        current_sec: Optional[SectionSpec] = None

        for raw_line in chords_text.splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue

            # Skip ASCII guitar tab staff lines (e|---0---2---|) so they never pollute lyrics
            if _ASCII_TAB_STAFF_RE.match(stripped):
                continue

            # Capo header (e.g. "Capo 2", "Capo: 3rd fret") -> transpose relative UG shapes to concert pitch
            capo_m = _CAPO_LINE_RE.match(stripped)
            if capo_m:
                if capo_m.group(1):
                    capo_val = int(capo_m.group(1))
                    if 0 <= capo_val <= 11:
                        capo_semitones = capo_val
                else:
                    capo_semitones = 0
                continue

            # Key header like "Key: Am" or "Hangnem: Em"
            km = re.match(r"^(?:key|hangnem)\s*:\s*([A-GH][#b]?m?)\s*$", stripped, re.IGNORECASE)
            if km:
                extracted_key = km.group(1)
                continue

            # Skip Ultimate Guitar metadata lines ("Tuning: Standard", "Strumming: D DU UDU", etc.)
            if _TAB_META_LINE_RE.match(stripped):
                continue

            # Inline "[Verse 1] Am F C G" pattern (compact single-line format)
            inline_m = re.match(r"^\[([^\[\]]{1,64})\]\s+(.+)$", stripped)
            if inline_m:
                sec_name, rest = inline_m.group(1), inline_m.group(2)
                current_sec = ensure_section(sec_name)
                is_ch, chords = _is_chord_line(rest, uses_hungarian_h, capo_semitones=capo_semitones)
                if is_ch:
                    for c in chords:
                        c.section = current_sec.midi_name
                        current_sec.chords.append(c)
                        chords_flat.append(c)
                else:
                    chord_embedded_lyrics.append((current_sec.midi_name, rest))
                continue

            bm = _SECTION_BRACKET_RE.match(stripped)
            if bm:
                current_sec = ensure_section(bm.group(1))
                continue

            cm = _SECTION_COLON_RE.match(stripped)
            if cm:
                current_sec = ensure_section(stripped.rstrip(":"))
                continue

            is_ch, chords = _is_chord_line(stripped, uses_hungarian_h, capo_semitones=capo_semitones)
            if is_ch:
                if current_sec is None:
                    current_sec = ensure_section("Verse 1")
                for c in chords:
                    c.section = current_sec.midi_name
                    current_sec.chords.append(c)
                    chords_flat.append(c)
            else:
                if current_sec is None:
                    current_sec = ensure_section("Verse 1")
                chord_embedded_lyrics.append((current_sec.midi_name, stripped))

    # Resolve language across the full lyric body BEFORE syllabifying line-by-line so
    # short lines (e.g. "Oh yeah", "La la", "Na") inherit the song's true language!
    eff_lang = normalize_language(language)
    if eff_lang == "auto":
        sample_lyrics = lyrics_text or "\n".join(ln for _, ln in chord_embedded_lyrics)
        # Stage 03 splits the words again once the language has been heard in the recording
        eff_lang = detect_lyrics_language(sample_lyrics) or UNKNOWN

    # 2. Parse lyrics.txt (takes priority over lyrics embedded in chords.txt)
    lyric_lines: List[LyricLineSpec] = []
    if lyrics_text:
        lyrics_text = expand_song_sheet(lyrics_text, is_chords=False)
        current_midi_sec = sections[0].midi_name if sections else "verse_1"
        if not sections:
            sec = ensure_section("Verse 1")
            current_midi_sec = sec.midi_name

        for raw_line in lyrics_text.splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            bm = _SECTION_BRACKET_RE.match(stripped)
            cm = _SECTION_COLON_RE.match(stripped) if not bm else None
            pm = _SECTION_PAREN_RE.match(stripped) if (not bm and not cm) else None
            if bm or cm or pm:
                if bm:
                    sec_label = bm.group(1)
                elif pm:
                    sec_label = pm.group(1).rstrip(":.").strip()
                else:
                    sec_label = stripped.rstrip(":.").strip()
                # Try matching existing section with same normalized prefix, else create
                matched = next(
                    (s for s in sections if s.name.lower() == sec_label.lower() and not s.lyric_line_indices),
                    None,
                )
                if matched is None:
                    matched = ensure_section(sec_label)
                current_midi_sec = matched.midi_name
                continue

            if _NON_LYRIC_MARKER_RE.match(stripped):
                continue

            syl_objs, is_talkie = parse_lyric_line(stripped, sanitize_fonts=sanitize_fonts, language=eff_lang)
            if not syl_objs:
                continue
            formatted_syls = [s.format_midi_lyric(sanitize_fonts=sanitize_fonts) for s in syl_objs]
            clean_for_words = _TRAILING_REPEAT_RE.sub("", _INLINE_STAGE_NOTE_RE.sub("", stripped)).lstrip("#").strip()
            words = [w for w in clean_for_words.split() if w and not re.fullmatch(r"[\-–—\.…]+", w)]
            idx = len(lyric_lines)
            lyric_lines.append(
                LyricLineSpec(
                    index=idx,
                    raw_text=stripped,
                    section=current_midi_sec,
                    is_talkie=is_talkie,
                    words=words,
                    syllables=formatted_syls,
                )
            )
            if current_midi_sec in sections_by_midi:
                sections_by_midi[current_midi_sec].lyric_line_indices.append(idx)
    elif chord_embedded_lyrics:
        for sec_midi, line_text in chord_embedded_lyrics:
            syl_objs, is_talkie = parse_lyric_line(line_text, sanitize_fonts=sanitize_fonts, language=eff_lang)
            if not syl_objs:
                continue
            formatted_syls = [s.format_midi_lyric(sanitize_fonts=sanitize_fonts) for s in syl_objs]
            clean_emb = _TRAILING_REPEAT_RE.sub("", _INLINE_STAGE_NOTE_RE.sub("", line_text)).lstrip("#").strip()
            words = [w for w in clean_emb.split() if w and not re.fullmatch(r"[\-–—\.…]+", w)]
            idx = len(lyric_lines)
            lyric_lines.append(
                LyricLineSpec(
                    index=idx,
                    raw_text=line_text,
                    section=sec_midi,
                    is_talkie=is_talkie,
                    words=words,
                    syllables=formatted_syls,
                )
            )
            if sec_midi in sections_by_midi:
                sections_by_midi[sec_midi].lyric_line_indices.append(idx)

    # Guarantee at least one default section
    if not sections:
        ensure_section("Verse 1")

    if extracted_key is None and chords_flat:
        extracted_key = chords_flat[0].normalized_symbol

    return extracted_key, sections, lyric_lines, chords_flat


def run_intake(
    slug: str,
    config_path: Optional[Path] = None,
) -> Path:
    """Execute Stage 00 intake for `inbox/<slug>/` -> `work/<slug>/blueprint.json`."""
    bootstrap_env()
    cfg = load_config(config_path)
    paths = resolve_paths(cfg)
    song_dir = paths["inbox"] / slug
    work_dir = paths["work"]

    if not song_dir.exists() or not song_dir.is_dir():
        raise FileNotFoundError(f"Inbox folder not found: {song_dir}")

    manifest = load_manifest(work_dir, slug)
    mark_stage_running(work_dir, manifest, "00_intake")

    try:
        audio_path = find_audio_file(song_dir)
        meta = extract_metadata(song_dir, audio_path, slug)

        lyrics_path = song_dir / "lyrics.txt"
        chords_path = song_dir / "chords.txt"
        lyrics_text = lyrics_path.read_text(encoding="utf-8") if lyrics_path.exists() else None
        chords_text = chords_path.read_text(encoding="utf-8") if chords_path.exists() else None

        # Resolve song language priority:
        # 1. Explicit meta.yaml language ('en', 'hu', etc.)
        # 2. Explicit config.yaml vocals.language (if not 'auto')
        # 3. Hungarian or English when lyrics_text convincingly is (without lyrics: chords text, artist/title)
        # 4. Keep 'auto' so Stage 03 can auto-detect directly from the vocal audio via Whisper!
        cfg_lang = normalize_language(cfg.get("vocals", {}).get("language"))
        req_lang = normalize_language(meta.language)
        meta.language_source = "user"
        if req_lang in ("auto", UNKNOWN):
            if cfg_lang not in ("auto", UNKNOWN):
                resolved_lang = cfg_lang
            else:
                detected = detect_lyrics_language(lyrics_text)
                if not (lyrics_text or "").strip():
                    detected = detect_lyrics_language(chords_text) or detect_lyrics_language(f"{meta.artist} {meta.title}")
                resolved_lang = detected or "auto"
                meta.language_source = "text" if detected else None
        else:
            resolved_lang = req_lang
        meta.language = resolved_lang

        sanitize = bool(cfg.get("vocals", {}).get("sanitize_hungarian_fonts", True))
        key, sections, lyric_lines, chords_flat = parse_chords_and_lyrics(
            chords_text=chords_text,
            lyrics_text=lyrics_text,
            sanitize_fonts=sanitize,
            language=resolved_lang,
        )

        blueprint = SongBlueprint(
            meta=meta,
            key=key,
            sanitize_hungarian_fonts=sanitize,
            sections=sections,
            lyric_lines=lyric_lines,
            chords_flat=chords_flat,
        )

        out_dir = work_dir / slug
        out_dir.mkdir(parents=True, exist_ok=True)
        bp_path = out_dir / "blueprint.json"
        bp_path.write_text(blueprint.model_dump_json(indent=2), encoding="utf-8")

        notes = [
            f"Artist/Title: {meta.artist} - {meta.title} (lang={meta.language})",
            f"Sections: {len(sections)}, Chords: {len(chords_flat)}, Lyric lines: {len(lyric_lines)}",
        ]
        if meta.has_instruments_midi:
            notes.append("External instruments.mid detected — Stage 02 will import it.")
        mark_stage_done(
            work_dir,
            manifest,
            "00_intake",
            artifacts={"blueprint": str(bp_path.resolve())},
            notes=notes,
        )
        return bp_path
    except Exception as exc:
        mark_stage_failed(work_dir, manifest, "00_intake", str(exc))
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 00: Intake & Blueprint Generator")
    parser.add_argument("--song", required=True, help="Song slug inside inbox/")
    parser.add_argument("--config", type=Path, default=None, help="Optional path to config.yaml")
    args = parser.parse_args()

    bp_path = run_intake(args.song, config_path=args.config)
    print(f"[00_intake] Wrote blueprint: {bp_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
