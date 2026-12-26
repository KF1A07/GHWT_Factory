"""Multi-language (Hungarian & English) syllabifier, GHWT font sanitizer, and vocal lyric helpers.

Implements:
- Standard Hungarian syllabification (`syllabify_hungarian_word`):
  - Treats Hungarian digraphs (cs, dz, gy, ly, ny, sz, ty, zs) and trigraph (dzs)
    as indivisible consonant phonemes.
  - Expands geminate digraphs/trigraph (ccs -> cs+cs, ssz -> sz+sz, etc.) across
    syllable boundaries.
  - Applies the Hungarian V-CV / VC-CV rule.
- English syllabification (`syllabify_english_word` from `scripts.en_syllabify`):
  - Handles English vowel digraphs, silent `-e`/`-ed`/`-es`, syllabic `-le`,
    `-tion`/`-sion`, contractions (`don't`, `didn't`, `gonna`), and rock/pop exceptions.
- Language-aware dispatcher (`syllabify_word`; other languages use `scripts.languages`) and automatic EN/HU detector
  (`detect_lyrics_language` / `resolve_lyrics_language`).
- Guitar Hero / Rock Band `PART VOCALS` MIDI lyric formatting (`-`, `#`, `+`) and
  configurable GHWT Font Sanitizer (`ő -> ö`, `ű -> ü`, curly quotes -> ASCII).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from scripts.en_syllabify import detect_lyrics_language, syllabify_english_word
from scripts.languages import normalize_language, syllabify_general_word

HU_VOWELS = set("aáeéiíoóöőõuúüűûAÁEÉIÍOÓÖŐÕUÚÜŰÛ")

# Order matters: longest tokens first
_GEMINATE_DIGRAPHS: dict[str, Tuple[str, str]] = {
    "ddzs": ("dzs", "dzs"),
    "ccs": ("cs", "cs"),
    "ddz": ("dz", "dz"),
    "ggy": ("gy", "gy"),
    "lly": ("ly", "ly"),
    "nny": ("ny", "ny"),
    "ssz": ("sz", "sz"),
    "tty": ("ty", "ty"),
    "zzs": ("zs", "zs"),
}

_MULTI_CONSONANTS = ("dzs", "cs", "dz", "gy", "ly", "ny", "sz", "ty", "zs")

# GHWT legacy font replacement table
_GHWT_FONT_MAP = str.maketrans(
    {
        "ő": "ö",
        "ű": "ü",
        "Ő": "Ö",
        "Ű": "Ü",
        # Legacy Hungarian tab-site Latin-1 mojibake (õ -> ö, û -> ü)
        "õ": "ö",
        "û": "ü",
        "Õ": "Ö",
        "Û": "Ü",
        # Normalize typographic punctuation that legacy GHWT fonts can drop
        "„": '"',
        "”": '"',
        "“": '"',
        "’": "'",
        "‘": "'",
        "–": "-",
        "—": "-",
        "…": "...",
    }
)

_TALKIE_LINE_PREFIX_RE = re.compile(
    r"^\s*(?:#|\((?:spoken|talkie|shouted|whispered|screamed|rapped|narration|beszéd|kiabálva)\)|"
    r"\[(?:spoken|talkie|shouted|whispered|screamed|rapped|narration)\])\s*",
    re.IGNORECASE,
)

# Non-sung section / stage / repeat annotations in Hungarian & English lyric sheets
_STANDALONE_ANNOTATION_RE = re.compile(
    r"^\s*(?:[\(\[]\s*(?:intro|guitar\s+intro|drum\s+intro|acoustic\s+intro|"
    r"verse|verze|versszak|pre-?chorus|post-?chorus|el[őö]-?refr[ée]n|chorus|refrain|hook|refr[ée]n|refr\.?|ref\.?|"
    r"bridge|[áa]tvezet[ée]s|h[íi]d|breakdown|build-?up|solo|sz[óo]l[óo]|"
    r"(?:guitar|bass|drum|keyboard|synth|organ|piano)\s+solo|git[áa]rsz[óo]l[óo]|dob(?:sz[óo]l[óo])?|"
    r"outro|coda|ending|fade\s*out|bevezet[őö]|lez[áa]r[áa]s|"
    r"hangszeres(?:\s+r[ée]sz)?|instrumental(?:\s+break)?|interlude|k[öő]zj[áa]t[ée]k|"
    r"(?:refr(?:[ée]n)?|verze|sz[óo]l[óo]|chorus|verse)\s+(?:v[ée]ge|end)|end\s+(?:chorus|verse|solo)|"
    r"repeat(?:\s+(?:chorus|verse|hook|bridge))?(?:\s*\d*x|\s*x\d+)?|"
    r"\d+\s*x|x\s*\d+|ism\.?|ism[ée]tl[ée]s|csend|sz[üű]net|nevet[ée]s|taps|ad-?libs?|laughter|applause)"
    r"(?:\s*[a-z0-9]+)?(?:\s*\d*x|\s*x\d+)?\s*\.?\s*[\)\]]"
    r"|(?:(?:\d+\s*x|x\s*\d+|repeat)\s+)?(?:refr[ée]n|refr\.?|ref\.?|verze|versszak|"
    r"pre-?chorus|post-?chorus|chorus|refrain|hook|verse|intro|outro|coda|bridge|breakdown|"
    r"(?:guitar|bass|drum|keyboard|synth|piano)\s+solo|solo|sz[óo]l[óo]|git[áa]rsz[óo]l[óo])"
    r"(?:\s*[a-z0-9]+)?\s*(?::|\b)(?:\s*(?:\d+\s*x|x\s*\d+))?"
    r"|(?:\d+\s*x|x\s*\d+))\s*$",
    re.IGNORECASE,
)
_INLINE_STAGE_NOTE_RE = re.compile(
    r"\s*[\(\[]\s*(?:refr[ée]n|refr\.?|ref\.?|sz[óo]l[óo]|git[áa]rsz[óo]l[óo]|"
    r"(?:guitar|bass|drum|keyboard|synth|piano)\s+solo|solo|hangszeres|instrumental(?:\s+break)?|"
    r"(?:refr(?:[ée]n)?|verze|sz[óo]l[óo]|chorus|verse)\s+(?:v[ée]ge|end)|end\s+(?:chorus|verse)|"
    r"repeat(?:\s*\d*x|\s*x\d+)?|fade\s*out|\d+\s*x|x\s*\d+|ism\.?|ism[ée]tl[ée]s|nevet[ée]s|taps)\s*[\)\]]",
    re.IGNORECASE,
)
_TRAILING_REPEAT_RE = re.compile(
    r"(?:\s+|\.{2,}\s*)(?:[\(\[]?\s*(?:(?:repeat\s*)?(?:\d+\s*x|x\s*\d+))\s*[\)\]]?)\s*$",
    re.IGNORECASE,
)


_EXTRA_ASCII_MAP = str.maketrans(
    {
        "ł": "l",
        "Ł": "L",
        "đ": "d",
        "Đ": "D",
        "ß": "ss",
        "œ": "oe",
        "Œ": "OE",
        "æ": "ae",
        "Æ": "AE",
        "ø": "o",
        "Ø": "O",
    }
)

GHWT_ACCENT_MODES = ("creative", "digraph", "plain")

# Normalize typographic quotes/dashes without collapsing ő->ö / ű->ü so creative mode preserves distinction
_PUNCT_NORM_MAP = str.maketrans(
    {
        "„": '"',
        "”": '"',
        "“": '"',
        "’": "'",
        "‘": "'",
        "–": "-",
        "—": "-",
        "…": "...",
        "\u00a0": " ",
    }
)

# Creative pure-ASCII accent representation (every char 32..126, GHWT:DE font/INI/QB safe):
# - Acute / grave / circumflex vowels: single apostrophe (á -> a', é -> e', í -> i', ó -> o', ú -> u')
# - Umlaut / diaeresis vowels: colon mimics two dots (ö -> o:, ü -> u:, ä -> a:)
# - Hungarian double-acute vowels: double apostrophe mimics ˝ (ő -> o'', ű -> u'')
_CREATIVE_ASCII_MAP = str.maketrans(
    {
        # Acute vowels
        "á": "a'",
        "é": "e'",
        "í": "i'",
        "ó": "o'",
        "ú": "u'",
        "ý": "y'",
        "Á": "A'",
        "É": "E'",
        "Í": "I'",
        "Ó": "O'",
        "Ú": "U'",
        "Ý": "Y'",
        # Grave vowels
        "à": "a'",
        "è": "e'",
        "ì": "i'",
        "ò": "o'",
        "ù": "u'",
        "À": "A'",
        "È": "E'",
        "Ì": "I'",
        "Ò": "O'",
        "Ù": "U'",
        # Circumflex vowels
        "â": "a'",
        "ê": "e'",
        "î": "i'",
        "ô": "o'",
        "û": "u'",
        "Â": "A'",
        "Ê": "E'",
        "Î": "I'",
        "Ô": "O'",
        "Û": "U'",
        # Umlaut / diaeresis vowels
        "ö": "o:",
        "ü": "u:",
        "ä": "a:",
        "ë": "e:",
        "ï": "i:",
        "ÿ": "y:",
        "Ö": "O:",
        "Ü": "U:",
        "Ä": "A:",
        "Ë": "E:",
        "Ï": "I:",
        "Ÿ": "Y:",
        # Hungarian double-acute vowels (+ legacy Hungarian Latin-1 mojibake õ/Õ)
        "ő": "o''",
        "ű": "u''",
        "Ő": "O''",
        "Ű": "U''",
        "õ": "o''",
        "Õ": "O''",
        # Special Latin letters
        "ñ": "n~",
        "Ñ": "N~",
        "ç": "c",
        "Ç": "C",
        "ß": "ss",
        "ł": "l",
        "Ł": "L",
        "đ": "d",
        "Đ": "D",
        "æ": "ae",
        "Æ": "AE",
        "œ": "oe",
        "Œ": "OE",
        "ø": "o",
        "Ø": "O",
    }
)

# Digraph pure-ASCII accent representation (acute -> apostrophe, umlaut/double-acute -> oe/ue/ae)
_DIGRAPH_ASCII_MAP = str.maketrans(
    {
        "á": "a'",
        "é": "e'",
        "í": "i'",
        "ó": "o'",
        "ú": "u'",
        "ý": "y'",
        "Á": "A'",
        "É": "E'",
        "Í": "I'",
        "Ó": "O'",
        "Ú": "U'",
        "Ý": "Y'",
        "à": "a'",
        "è": "e'",
        "ì": "i'",
        "ò": "o'",
        "ù": "u'",
        "À": "A'",
        "È": "E'",
        "Ì": "I'",
        "Ò": "O'",
        "Ù": "U'",
        "â": "a'",
        "ê": "e'",
        "î": "i'",
        "ô": "o'",
        "û": "u'",
        "Â": "A'",
        "Ê": "E'",
        "Î": "I'",
        "Ô": "O'",
        "Û": "U'",
        "ö": "oe",
        "ő": "oe",
        "õ": "oe",
        "Ö": "Oe",
        "Ő": "Oe",
        "Õ": "Oe",
        "ü": "ue",
        "ű": "ue",
        "Ü": "Ue",
        "Ű": "Ue",
        "ä": "ae",
        "Ä": "Ae",
        "ë": "e",
        "Ë": "E",
        "ï": "i",
        "Ï": "I",
        "ñ": "n~",
        "Ñ": "N~",
        "ç": "c",
        "Ç": "C",
        "ß": "ss",
        "ł": "l",
        "Ł": "L",
        "đ": "d",
        "Đ": "D",
        "æ": "ae",
        "Æ": "AE",
        "œ": "oe",
        "Œ": "OE",
        "ø": "o",
        "Ø": "O",
    }
)


def sanitize_ghwt_text(text: str, enabled: bool = True) -> str:
    """Replace characters unsupported by older GHWT font tables."""
    if not enabled:
        return text
    return text.translate(_GHWT_FONT_MAP)


def format_ghwt_ascii(text: str, mode: str = "creative") -> str:
    """Convert accented text into 100% printable GHWT:DE-safe ASCII (32..126).

    Modes:
    - ``"creative"`` (default): acute/grave/circumflex -> ``a'``, umlauts -> ``o:``,
      Hungarian double-acute -> ``o''`` / ``u''`` (preserves vowel length & umlaut distinctions
      while remaining 100% pure ASCII and safe for GHWT:DE fonts, INI files, QB scripts,
      and Rock Band / GHWT lyric markers ``-``, ``#``, ``+``).
    - ``"digraph"``: acute -> ``a'``, ``ö/ő -> oe``, ``ü/ű -> ue``, ``ä -> ae``.
    - ``"plain"``: strips all diacritics (``á -> a``, ``ö/ő -> o``, ``ü/ű -> u``).
    """
    if not text:
        return ""
    eff_mode = (mode or "creative").strip().lower()
    if eff_mode not in GHWT_ACCENT_MODES:
        eff_mode = "creative"

    if eff_mode == "plain":
        norm = text.translate(_GHWT_FONT_MAP).translate(_EXTRA_ASCII_MAP)
        decomposed = unicodedata.normalize("NFKD", norm)
        stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
        return "".join(ch for ch in stripped if 32 <= ord(ch) <= 126)

    # Compose to NFC first so NFD combining accents match our explicit tables cleanly
    composed = unicodedata.normalize("NFC", text).translate(_PUNCT_NORM_MAP)
    table = _CREATIVE_ASCII_MAP if eff_mode == "creative" else _DIGRAPH_ASCII_MAP
    mapped = composed.translate(table)
    # Strip any remaining exotic diacritics and enforce strict printable ASCII (32..126)
    decomposed = unicodedata.normalize("NFKD", mapped)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return "".join(ch for ch in stripped if 32 <= ord(ch) <= 126)


def strip_accents_ascii(text: str, mode: str = "plain") -> str:
    """Convert Hungarian & European accented text into pure GHWT:DE-safe ASCII.

    Defaults to ``mode="plain"`` for 100% backwards compatibility (`á->a, ö/ő->o, ü/ű->u`).
    Pass ``mode="creative"`` or ``mode="digraph"`` for expressive ASCII accent formatting.
    """
    if not text:
        return ""
    eff_mode = (mode or "plain").strip().lower()
    if eff_mode not in GHWT_ACCENT_MODES:
        eff_mode = "plain"
    return format_ghwt_ascii(text, mode=eff_mode)


def _match_case(template: str, replacement: str) -> str:
    """Preserve original capitalization pattern when expanding geminate digraphs."""
    if template.isupper():
        return replacement.upper()
    if template[0].isupper():
        return replacement[0].upper() + replacement[1:]
    return replacement


def _tokenize_phonemes(word: str) -> List[Tuple[str, bool]]:
    """Tokenize an alphabetic Hungarian word into (grapheme, is_vowel) pairs.

    Geminate digraphs (e.g. 'ssz' in 'össze') are expanded into two consonant
    tokens ('sz', 'sz') so syllable boundaries split them cleanly ('ösz-sze').
    """
    tokens: List[Tuple[str, bool]] = []
    i = 0
    n = len(word)
    lower = word.lower()

    while i < n:
        ch = word[i]
        if ch in HU_VOWELS:
            tokens.append((ch, True))
            i += 1
            continue

        # Check geminate digraph/trigraph ONLY when surrounded by or preceded by a vowel
        matched_geminate = False
        if tokens and tokens[-1][1]:
            for gem, (c1, c2) in _GEMINATE_DIGRAPHS.items():
                glen = len(gem)
                if lower[i : i + glen] == gem:
                    # Only expand if a vowel follows somewhere later in the word
                    if any(c in HU_VOWELS for c in word[i + glen :]):
                        orig = word[i : i + glen]
                        tokens.append((_match_case(orig[:1], c1), False))
                        tokens.append((_match_case(orig[1:2], c2), False))
                        i += glen
                        matched_geminate = True
                        break
        if matched_geminate:
            continue

        # Check trigraph / digraphs
        matched_multi = False
        for mc in _MULTI_CONSONANTS:
            mlen = len(mc)
            if lower[i : i + mlen] == mc:
                tokens.append((word[i : i + mlen], False))
                i += mlen
                matched_multi = True
                break
        if matched_multi:
            continue

        tokens.append((ch, False))
        i += 1

    return tokens


def syllabify_hungarian_word(word: str) -> List[str]:
    """Split a single Hungarian word into syllables.

    Examples:
        'világvége' -> ['vi', 'lág', 'vé', 'ge']
        'menetszél' -> ['me', 'net', 'szél']
        'erdőben'   -> ['er', 'dő', 'ben']
        'összetört' -> ['ösz', 'sze', 'tört']
        'szív-dobbanás' -> ['szív', 'dob', 'ba', 'nás']
    """
    raw = word.strip()
    if not raw:
        return []

    # Handle explicit internal hyphens (compound words)
    if "-" in raw:
        parts = [p for p in raw.split("-") if p]
        if len(parts) > 1:
            result: List[str] = []
            for p in parts:
                result.extend(syllabify_hungarian_word(p))
            return result

    # Separate leading/trailing punctuation so we only syllabify the alphabetic core
    m = re.match(r"^([^A-Za-zÁÉÍÓÖŐÕÚÜŰÛáéíóöőõúüűû]*)(.*?)([^A-Za-zÁÉÍÓÖŐÕÚÜŰÛáéíóöőõúüűû]*)$", raw)
    if not m:
        return [raw]
    lead_punct, core, trail_punct = m.groups()
    if not core:
        return [raw]

    tokens = _tokenize_phonemes(core)
    vowel_indices = [idx for idx, (_, is_v) in enumerate(tokens) if is_v]

    # 0 or 1 vowel => monosyllabic
    if len(vowel_indices) <= 1:
        return [raw]

    # Determine split indices (index in `tokens` where each new syllable begins)
    split_points: List[int] = [0]
    for k in range(len(vowel_indices) - 1):
        v1 = vowel_indices[k]
        v2 = vowel_indices[k + 1]
        consonants_between = v2 - v1 - 1
        if consonants_between == 0:
            # Hiatus: V - V
            split_points.append(v2)
        else:
            # Hungarian rule: last consonant phoneme goes to the next syllable
            split_points.append(v2 - 1)
    split_points.append(len(tokens))

    syllables: List[str] = []
    for s_idx in range(len(split_points) - 1):
        chunk = "".join(tok for tok, _ in tokens[split_points[s_idx] : split_points[s_idx + 1]])
        if chunk:
            syllables.append(chunk)

    if not syllables:
        return [raw]

    syllables[0] = lead_punct + syllables[0]
    syllables[-1] = syllables[-1] + trail_punct
    return syllables


def resolve_lyrics_language(
    requested: Optional[str] = None,
    text: Optional[str] = None,
    default: str = "hu",
) -> str:
    """Resolve effective language code ('hu', 'es', 'unknown' etc.) with optional auto-detection."""
    req = normalize_language(requested)
    if req != "auto":
        return req
    detected = detect_lyrics_language(text)
    if detected:
        return detected
    fb = (default or "hu").strip().lower()
    return fb if fb and fb != "auto" else "en"


def syllabify_word(word: str, language: str = "hu") -> List[str]:
    """Dispatch word syllabification: Hungarian, English, or by sound pattern for any other language."""
    lang = (language or "hu").strip().lower()
    if lang.startswith("hu"):
        return syllabify_hungarian_word(word)
    if lang.startswith("en") or lang == "auto":
        return syllabify_english_word(word)
    # English spelling rules (silent final 'e') would swallow syllables here: 'amore', 'bade'
    return syllabify_general_word(word)


@dataclass
class LyricSyllable:
    """Single GHWT/RB lyric syllable ready for MIDI emission."""

    text: str
    word_index: int
    syllable_index: int
    is_continuation: bool
    is_talkie: bool = False
    is_pitch_slide: bool = False

    def format_midi_lyric(self, sanitize_fonts: bool = True) -> str:
        """Format as Rock Band / GHWT MIDI lyric meta-event text."""
        if self.is_pitch_slide:
            return "+"
        base = sanitize_ghwt_text(self.text, enabled=sanitize_fonts)
        if self.is_continuation and not base.endswith("-"):
            base = f"{base}-"
        if self.is_talkie and not base.endswith("#"):
            base = f"{base}#"
        return base


def parse_lyric_line(
    line: str,
    sanitize_fonts: bool = True,
    language: str = "hu",
) -> Tuple[List[LyricSyllable], bool]:
    """Parse one lyric line into GHWT/RB syllables and line-level talkie flag.

    Supports:
    - Line-level talkie markers: `# Spoken line`, `(spoken) ...`, `(whispered) ...`
    - Word-level talkie markers: `hey# world` or `hé# világvége`
    - Language-aware syllabification (`language='hu'`, `'en'`, or `'auto'`).
    """
    stripped = line.strip()
    if not stripped or _STANDALONE_ANNOTATION_RE.match(stripped):
        return [], False

    line_is_talkie = False
    if _TALKIE_LINE_PREFIX_RE.match(stripped):
        line_is_talkie = True
        stripped = _TALKIE_LINE_PREFIX_RE.sub("", stripped).strip()

    # Strip inline non-sung notes like "(2x)", "(refr vége)", "(guitar solo)" and trailing bare "2x"/"4x"
    stripped = _INLINE_STAGE_NOTE_RE.sub("", stripped).strip()
    stripped = _TRAILING_REPEAT_RE.sub("", stripped).strip()
    if not stripped:
        return [], False

    # Strip trailing standalone '#' if user wrote "# text #"
    if stripped.endswith("#") and line_is_talkie:
        stripped = stripped[:-1].strip()

    eff_lang = resolve_lyrics_language(language, text=stripped, default="hu")

    raw_words = [w for w in stripped.split() if w]
    syllables: List[LyricSyllable] = []

    for w_idx, raw_word in enumerate(raw_words):
        word_is_talkie = line_is_talkie
        clean_word = raw_word
        if clean_word.startswith("#"):
            word_is_talkie = True
            clean_word = clean_word.lstrip("#")
        if clean_word.endswith("#"):
            word_is_talkie = True
            clean_word = clean_word.rstrip("#")

        # Strip non-lyric punctuation, outer parentheses & standalone dashes/ellipses that clutter in-game scrolling text
        # (preserves internal/elided apostrophes like don't, 'cause, runnin')
        clean_word = re.sub(r"^[,;:\.\!\?\"„“”\(\)\-–—…]+|[,;:\.\!\?\"„“”\(\)\-–—…]+$", "", clean_word)
        if not clean_word:
            continue

        parts = syllabify_word(clean_word, language=eff_lang)
        for s_idx, part in enumerate(parts):
            is_cont = s_idx < len(parts) - 1
            text_clean = sanitize_ghwt_text(part, enabled=sanitize_fonts)
            syllables.append(
                LyricSyllable(
                    text=text_clean,
                    word_index=w_idx,
                    syllable_index=s_idx,
                    is_continuation=is_cont,
                    is_talkie=word_is_talkie,
                    is_pitch_slide=False,
                )
            )

    return syllables, line_is_talkie


def format_word_for_ghwt(
    word: str,
    is_talkie: bool = False,
    sanitize_fonts: bool = True,
    language: str = "hu",
) -> List[str]:
    """Convenience helper returning formatted GHWT/RB syllable strings for a single word."""
    clean = word.strip()
    if clean.startswith("#") or clean.endswith("#"):
        is_talkie = True
        clean = clean.strip("#")
    eff_lang = resolve_lyrics_language(language, text=clean, default="hu")
    parts = syllabify_word(clean, language=eff_lang)
    out: List[str] = []
    for idx, part in enumerate(parts):
        syl = LyricSyllable(
            text=part,
            word_index=0,
            syllable_index=idx,
            is_continuation=(idx < len(parts) - 1),
            is_talkie=is_talkie,
        )
        out.append(syl.format_midi_lyric(sanitize_fonts=sanitize_fonts))
    return out


def detect_pitch_slide(
    pitch_semitones: Sequence[float],
    duration_seconds: float,
    threshold_semitones: float = 2.0,
    min_duration_seconds: float = 0.16,
) -> Tuple[bool, float, float]:
    """Detect whether a voiced syllable contains a >= threshold semitone pitch slide.

    Returns (has_slide, start_midi_pitch, end_midi_pitch).
    """
    valid = [float(p) for p in pitch_semitones if p is not None and p == p and p > 0]
    if not valid:
        return False, 60.0, 60.0
    if len(valid) < 4 or duration_seconds < min_duration_seconds:
        med = sorted(valid)[len(valid) // 2]
        return False, med, med

    mid = len(valid) // 2
    first_half = sorted(valid[:mid])
    second_half = sorted(valid[mid:])
    p1 = first_half[len(first_half) // 2]
    p2 = second_half[len(second_half) // 2]
    if abs(p2 - p1) >= threshold_semitones:
        return True, p1, p2
    med = sorted(valid)[len(valid) // 2]
    return False, med, med


def clamp_vocal_midi_pitch(
    pitch: float,
    min_pitch: int = 36,
    max_pitch: int = 84,
) -> Tuple[int, bool]:
    """Clamp vocal pitch into valid GHWT vocal range (36..84), transposing octaves first.

    Returns (clamped_midi_note, was_adjusted).
    """
    val = int(round(pitch))
    adjusted = False
    while val < min_pitch:
        val += 12
        adjusted = True
    while val > max_pitch:
        val -= 12
        adjusted = True
    if val < min_pitch:
        val = min_pitch
        adjusted = True
    if val > max_pitch:
        val = max_pitch
        adjusted = True
    return val, adjusted
