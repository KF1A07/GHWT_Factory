"""Stage 03: Multi-language vocal alignment (Whisper), pitch extraction (pYIN), and PART VOCALS MIDI.

Rules enforced:
- Pascal GTX 1070 (sm_61) safe precision: `compute_type="int8"` (fallback `"float32"`), NEVER `"float16"`.
- Sequential GPU discipline: unloads Whisper models and calls `cleanup_gpu()` before pitch/MIDI steps.
- Language-aware syllabification (`hu_syllabify.py` & `en_syllabify.py`): supports `"auto"` (auto-detected
  from lyrics or vocal audio via Whisper), `"en"` (English), and `"hu"` (Hungarian), emitting hyphenated
  multi-syllable lyrics, talkie `#` markers, and `+` pitch-slide notes (>= 2 semitones).
- GHWT Font Sanitizer (`ő -> ö`, `ű -> ü`, curly quotes -> ASCII) when enabled in `config.yaml`.
- Vocal pitch clamped to valid GHWT vocal range (MIDI 36..84) with outlier QA flags.
- Vocal phrases wrapped in MIDI Note `105` whenever silence exceeds 1.5s.
"""

from __future__ import annotations

import argparse
import difflib
import json
import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# PyTorch 2.6 changed torch.load default weights_only=True, which breaks WhisperX's
# bundled Pyannote VAD omegaconf checkpoints. Set official PyTorch 2.6 compat flag
# before importing torch / whisperx.
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import librosa
import mido
import numpy as np
import soundfile as sf
import yaml
from scipy.signal import resample_poly

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.common import (
    CHART_VERSION,
    SongBlueprint,
    TempoGrid,
    bootstrap_env,
    cleanup_gpu,
    format_mmss,
    load_config,
    load_manifest,
    mark_stage_done,
    mark_stage_failed,
    mark_stage_running,
    resolve_paths,
    select_whisper_compute_type,
)
from scripts.hu_syllabify import (
    LyricSyllable,
    clamp_vocal_midi_pitch,
    detect_lyrics_language,
    detect_pitch_slide,
    parse_lyric_line,
    sanitize_ghwt_text,
    syllabify_hungarian_word,
    syllabify_word,
)
from scripts.languages import LANGUAGES, UNKNOWN, normalize_language
from scripts.vocal_audit import audit_vocal_alignment
from scripts.vocal_repeats import RepeatFeatures, repair_repeated_lines


def resolve_song_vocal_language(
    blueprint: SongBlueprint,
    cfg: Dict[str, object],
    allow_auto: bool = True,
) -> str:
    """Resolve effective vocal language for a song.

    Priority:
    1. The language the user chose for this song
    2. Global `config.yaml` `vocals.language` (if explicitly set, not 'auto')
    3. Hungarian or English, when the lyrics convincingly are
    4. 'auto' (when `allow_auto=True`, so the caller asks the recording with `detect_sung_language`),
       otherwise 'unknown' for lyrics in some other language and 'en' without lyrics.
    """
    meta_lang = normalize_language(getattr(blueprint.meta, "language", ""))
    if meta_lang not in ("auto", UNKNOWN) and not _guessed_by_older_version(blueprint):
        return meta_lang

    cfg_lang = normalize_language((cfg.get("vocals") or {}).get("language", "auto"))
    if cfg_lang not in ("auto", UNKNOWN):
        return cfg_lang

    sample = "\n".join(ln.raw_text for ln in blueprint.lyric_lines if ln.raw_text)
    detected = detect_lyrics_language(sample)
    if detected:
        return detected

    if allow_auto:
        return "auto"

    title_hint = detect_lyrics_language(f"{blueprint.meta.artist} {blueprint.meta.title}")
    return title_hint or (UNKNOWN if sample.strip() else "en")


def _guessed_by_older_version(blueprint: SongBlueprint) -> bool:
    """True when the stored language is an old guess: older versions saved those like a user's choice."""
    if blueprint.meta.language_source:
        return False
    meta_yaml = Path(blueprint.meta.source_audio).parent / "meta.yaml"
    try:
        said = yaml.safe_load(meta_yaml.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return False
    return isinstance(said, dict) and normalize_language(said.get("language")) == "auto"


@dataclass
class TimedWord:
    text: str
    start_sec: float
    end_sec: float
    is_talkie: bool = False
    confidence: float = 1.0
    line_index: int = 0
    section: str = "verse_1"
    token_spans: Optional[List[Tuple[str, float, float]]] = None


@dataclass
class VocalNoteEvent:
    start_tick: int
    end_tick: int
    pitch: int
    lyric: str
    start_sec: float
    end_sec: float
    line_index: int = 0
    section: str = "verse_1"


def _resample_to_16k(y_mono: np.ndarray, sr: int) -> np.ndarray:
    """Fast polyphase resampling of mono float32 audio to 16 kHz for Whisper."""
    if sr == 16000:
        return y_mono.astype(np.float32, copy=False)
    g = math.gcd(16000, int(sr))
    up = 16000 // g
    down = int(sr) // g
    return resample_poly(y_mono, up, down).astype(np.float32)


def compute_vocal_envelope(
    y_mono: np.ndarray,
    sr: int,
    hop_sec: float = 0.01,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute 10ms-resolution vocal RMS envelope and adaptive silence threshold."""
    if len(y_mono) == 0 or sr <= 0:
        return np.array([0.0], dtype=np.float64), np.array([0.0], dtype=np.float64), 0.015
    hop = max(1, int(round(sr * hop_sec)))
    frame_len = max(hop * 2, int(round(sr * 0.025)))
    rms = librosa.feature.rms(y=y_mono, frame_length=frame_len, hop_length=hop, center=True)[0].astype(np.float64)
    times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop).astype(np.float64)
    nonzero = rms[rms > 1e-4]
    if len(nonzero) == 0:
        return times, rms, 0.015
    p90 = float(np.percentile(nonzero, 90))
    p20 = float(np.percentile(nonzero, 20))
    silence_thresh = max(0.010, min(0.032, max(p90 * 0.11, p20 * 1.4)))
    return times, rms, silence_thresh


def _detect_voiced_spans(y: np.ndarray, sr: int, min_silence_sec: float = 0.6) -> List[Tuple[float, float]]:
    """Detect non-silent vocal regions using RMS energy."""
    duration = float(len(y)) / float(sr)
    if duration <= 0.1 or float(np.max(np.abs(y))) < 1e-4:
        return [(0.5, max(1.0, duration - 0.5))] if duration > 1.0 else [(0.0, max(0.5, duration))]

    hop = 512
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop)[0]
    thresh = max(0.015, float(np.percentile(rms, 30)) * 1.8, float(np.max(rms)) * 0.12)
    active = rms >= thresh

    times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop)
    raw_spans: List[Tuple[float, float]] = []
    in_span = False
    s_t = 0.0
    for idx, flag in enumerate(active):
        if flag and not in_span:
            s_t = float(times[idx])
            in_span = True
        elif not flag and in_span:
            e_t = float(times[idx])
            if e_t - s_t >= 0.12:
                raw_spans.append((s_t, e_t))
            in_span = False
    if in_span:
        e_t = duration
        if e_t - s_t >= 0.12:
            raw_spans.append((s_t, e_t))

    if not raw_spans:
        return [(min(0.5, duration * 0.1), max(duration * 0.9, min(duration, 1.0)))]

    # Merge spans separated by less than min_silence_sec
    merged: List[Tuple[float, float]] = [raw_spans[0]]
    for s, e in raw_spans[1:]:
        ps, pe = merged[-1]
        if s - pe < min_silence_sec:
            merged[-1] = (ps, e)
        else:
            merged.append((s, e))
    return merged


def _build_energy_fallback_words(
    blueprint: SongBlueprint,
    y: np.ndarray,
    sr: int,
    phrase_gap_sec: float = 1.5,
    language: str = "hu",
) -> List[TimedWord]:
    """Distribute known blueprint lyrics across detected voiced spans (deterministic fallback)."""
    spans = _detect_voiced_spans(y, sr, min_silence_sec=0.5)
    duration = float(len(y)) / float(sr)

    lines = blueprint.lyric_lines
    if not lines:
        # Synthesize placeholder vocal syllables on detected voiced spans
        out: List[TimedWord] = []
        for idx, (s, e) in enumerate(spans):
            span_len = max(0.4, e - s)
            n_words = max(1, min(6, int(round(span_len / 0.6))))
            step = span_len / n_words
            for w in range(n_words):
                ws = s + w * step
                we = min(e, ws + step * 0.85)
                out.append(
                    TimedWord(
                        text="la",
                        start_sec=ws,
                        end_sec=max(ws + 0.15, we),
                        is_talkie=False,
                        confidence=0.35,
                        line_index=idx,
                    )
                )
        return out

    # Allocate each line proportionally to its syllable count across total voiced time
    line_weights = [max(1, len(ln.syllables)) for ln in lines]
    total_weight = float(sum(line_weights))

    # Build a timeline of available slots from detected spans; if spans are tighter than
    # phrase_gap needs for multiple lines, distribute evenly over [first_start, last_end]
    total_span_dur = sum(e - s for s, e in spans)
    if total_span_dur < len(lines) * 0.7:
        start_all = min(spans[0][0], duration * 0.08)
        end_all = max(spans[-1][1], duration * 0.92)
        spans = [(start_all, max(start_all + 1.0, end_all))]
        total_span_dur = spans[0][1] - spans[0][0]

    # Map fractional progress u in [0, 1] into actual time along spans
    def _u_to_time(u: float) -> float:
        target = max(0.0, min(1.0, u)) * total_span_dur
        acc = 0.0
        for s, e in spans:
            seg = e - s
            if acc + seg >= target or (s, e) == spans[-1]:
                return s + max(0.0, min(seg, target - acc))
            acc += seg
        return spans[-1][1]

    words_out: List[TimedWord] = []
    acc_w = 0.0
    for ln, w_weight in zip(lines, line_weights):
        u0 = acc_w / total_weight
        u1 = (acc_w + w_weight) / total_weight
        acc_w += w_weight

        t0 = _u_to_time(u0)
        t1 = _u_to_time(u1)
        # Leave small breathing room at end of line if room allows
        line_dur = max(0.35, t1 - t0)
        usable_dur = line_dur * 0.88 if len(lines) > 1 else line_dur * 0.95

        raw_words = [w for w in ln.words if w.strip("#")]
        if not raw_words:
            continue
        word_weights = [max(1, len(syllabify_word(w.strip("#"), language=language))) for w in raw_words]
        sum_ww = float(sum(word_weights))
        cur_t = t0
        for raw_w, ww in zip(raw_words, word_weights):
            w_dur = max(0.14, usable_dur * (ww / sum_ww))
            w_end = min(duration - 0.05, cur_t + w_dur * 0.92)
            w_is_talkie = ln.is_talkie or raw_w.startswith("#") or raw_w.endswith("#")
            clean_w = raw_w.strip("#").strip(",.;:!?\"„“”()–—…")
            if clean_w:
                words_out.append(
                    TimedWord(
                        text=clean_w,
                        start_sec=cur_t,
                        end_sec=max(cur_t + 0.12, w_end),
                        is_talkie=w_is_talkie,
                        confidence=0.45,
                        line_index=ln.index,
                        section=ln.section,
                    )
                )
            cur_t += w_dur

    return words_out


_HU_NORM_TRANS = str.maketrans("áéíóöőúüűÁÉÍÓÖŐÚÜŰ", "aeiooouuuAEIOOOUUU")


def _norm_char_stream(text: str) -> str:
    """Normalize Hungarian text to lowercase ASCII alphanumerics for robust fuzzy alignment."""
    return re.sub(r"[^a-z0-9]", "", text.translate(_HU_NORM_TRANS).lower())


def _word_sim(a: str, b: str) -> float:
    """Fast Hungarian-normalized similarity score in [0, 1] between two normalized tokens."""
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if a in b or b in a:
        return 0.85 * (min(len(a), len(b)) / float(max(len(a), len(b))))
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def anchor_lyrics_to_asr_words(
    lyric_lines: List[object],
    asr_words: List[Tuple[str, float, float]],
    duration_sec: float,
    asr_segments: Optional[List[Dict[str, object]]] = None,
    active_vocal_bounds: Optional[Tuple[float, float]] = None,
    env_times: Optional[np.ndarray] = None,
    env_rms: Optional[np.ndarray] = None,
    silence_thresh: float = 0.015,
    vocal_chunks: Optional[List[Tuple[float, float]]] = None,
) -> Tuple[List[Dict[str, object]], List[Tuple[int, str, bool]]]:
    """Anchor clean `lyrics.txt` lines to exact WhisperX ASR word timestamps via Global Needleman-Wunsch DP.

    Unlike greedy longest-block matching (which can jump from Chorus 1 straight to a
    repeated Final Chorus), global Needleman-Wunsch maximizes total similarity across
    the entire song so Verse 1, Chorus 1, Verse 2, Chorus 2, guitar solos, and Final
    Chorus all lock 1-to-1 to their true sung timestamps.
    """
    if not lyric_lines or not asr_words:
        return [], []

    # 1. Flatten clean lyrics into word tokens with per-line [w_start, w_end) spans + per-word specs
    lyr_tokens: List[str] = []
    word_specs: List[Tuple[str, bool, int, str]] = []  # (clean_word, is_talkie, line_index, section)
    line_word_spans: List[Tuple[int, int, str, int, str, bool]] = []
    for ln in lyric_lines:
        line_clean_words: List[str] = []
        w0 = len(lyr_tokens)
        for raw_w in ln.words:
            w_talkie = bool(ln.is_talkie) or raw_w.startswith("#") or raw_w.endswith("#")
            clean_w = raw_w.strip("#").strip(",.;:!?\"„“”()–—…")
            if not clean_w:
                continue
            nw = _norm_char_stream(clean_w)
            if not nw:
                continue
            lyr_tokens.append(nw)
            word_specs.append((clean_w, w_talkie, ln.index, ln.section))
            line_clean_words.append(clean_w)
        w1 = len(lyr_tokens)
        if w1 > w0:
            line_word_spans.append((w0, w1, " ".join(line_clean_words), ln.index, ln.section, ln.is_talkie))

    # 2. Normalize ASR words (clamp abnormally long ASR words > 4.0s where Whisper attached
    #    a preceding instrumental intro or solo to the first word's start timestamp!)
    asr_norm: List[Tuple[str, float, float]] = []
    for w_txt, ws, we in asr_words:
        nw = _norm_char_stream(w_txt)
        if nw:
            ws_clean = float(ws)
            we_clean = max(ws_clean + 0.05, float(we))
            if (we_clean - ws_clean) > 4.0:
                ws_clean = max(ws_clean, we_clean - 2.0)
            asr_norm.append((nw, ws_clean, we_clean))

    n = len(lyr_tokens)
    m = len(asr_norm)
    if n == 0 or m == 0:
        return [], []

    # 3. Global Needleman-Wunsch DP (supports 1:1 word match and 1:2 ASR split merge like "tinilányok" <-> "fini"+"lányok")
    gap_lyr = -0.35
    gap_asr = -0.25  # Slightly cheaper to skip stray ASR words (e.g. "Egyébként", "Sajt!")
    dp = [[-1e9] * (m + 1) for _ in range(n + 1)]
    bt = [[0] * (m + 1) for _ in range(n + 1)]  # 1=diag(1:1), 2=up(skip lyr), 3=left(skip asr), 4=merge(1 lyr : 2 asr)

    dp[0][0] = 0.0
    for i in range(1, n + 1):
        dp[i][0] = dp[i - 1][0] + gap_lyr
        bt[i][0] = 2
    for j in range(1, m + 1):
        dp[0][j] = dp[0][j - 1] + gap_asr
        bt[0][j] = 3

    for i in range(1, n + 1):
        lw = lyr_tokens[i - 1]
        row_prev = dp[i - 1]
        row_cur = dp[i]
        bt_cur = bt[i]
        for j in range(1, m + 1):
            aw = asr_norm[j - 1][0]
            sim = _word_sim(lw, aw)
            # Reward strong matches, mildly penalize mismatch so DP aligns true chorus/verse words.
            # Tiny earlier-index tie-breaker prefers the immediate first chorus/phrase occurrence
            # over a repeated trailing ad-lib (e.g. echoed "Ezután mi vár?" 15s later).
            tie_bias = 1e-5 * float(m - j)
            sub_score = (2.2 * sim - 0.55 + tie_bias) if sim >= 0.45 else -0.65

            best_val = row_prev[j - 1] + sub_score
            best_op = 1

            up_val = row_prev[j] + gap_lyr
            if up_val > best_val:
                best_val = up_val
                best_op = 2

            left_val = row_cur[j - 1] + gap_asr
            if left_val > best_val:
                best_val = left_val
                best_op = 3

            # 1 lyrics word matched to 2 consecutive ASR words (e.g. "tinilányok" <-> "fini"+"lányok" or "into" <-> "in"+"to")
            # ONLY merge if the two ASR words are temporally adjacent (<= 1.2s apart), never across an intro/solo!
            if j >= 2 and (asr_norm[j - 1][1] - asr_norm[j - 2][2]) <= 1.2:
                aw2 = asr_norm[j - 2][0] + aw
                if len(lw) >= 4 and abs(len(lw) - len(aw2)) <= 4:
                    sim2 = _word_sim(lw, aw2)
                    min_sim2 = 0.65 if len(lw) >= 6 else 0.85
                    if sim2 >= min_sim2:
                        merge_val = row_prev[j - 2] + (2.4 * sim2 - 0.35 + tie_bias)
                        if merge_val > best_val:
                            best_val = merge_val
                            best_op = 4

            row_cur[j] = best_val
            bt_cur[j] = best_op

    # 4. Backtrack to map each matched lyric word index -> (start_sec, end_sec)
    matched_word_times: Dict[int, Tuple[float, float]] = {}
    i, j = n, m
    while i > 0 or j > 0:
        op = bt[i][j]
        if op == 1 and i > 0 and j > 0:
            sim = _word_sim(lyr_tokens[i - 1], asr_norm[j - 1][0])
            if sim >= 0.42:
                matched_word_times[i - 1] = (asr_norm[j - 1][1], asr_norm[j - 1][2])
            i -= 1
            j -= 1
        elif op == 4 and i > 0 and j >= 2:
            matched_word_times[i - 1] = (asr_norm[j - 2][1], asr_norm[j - 1][2])
            i -= 1
            j -= 2
        elif op == 2 and i > 0:
            i -= 1
        elif j > 0:
            j -= 1
        else:
            break

    if len(matched_word_times) < 3:
        return [], []

    sorted_anchors = sorted(matched_word_times.items())  # [(word_idx, (t0, t1)), ...]
    first_anchor_i, (first_anchor_s, _) = sorted_anchors[0]
    last_anchor_i, (_, last_anchor_e) = sorted_anchors[-1]
    vocal_first_t = active_vocal_bounds[0] if active_vocal_bounds else first_anchor_s
    vocal_last_t = active_vocal_bounds[1] if active_vocal_bounds else last_anchor_e

    def _interp_word_time(w_idx: int) -> float:
        if w_idx <= first_anchor_i:
            if w_idx < first_anchor_i and first_anchor_s - vocal_first_t >= 1.5:
                # Spread leading unmatched words across active vocal intro before first ASR anchor
                frac = float(w_idx) / float(max(1, first_anchor_i))
                return vocal_first_t + frac * (first_anchor_s - vocal_first_t)
            return first_anchor_s
        if w_idx >= last_anchor_i:
            if w_idx > last_anchor_i and vocal_last_t - last_anchor_e >= 2.0:
                # Spread trailing unmatched words (e.g. choir "La la la" outro) across remaining active vocal stem!
                rem_words = max(1, (n - 1) - last_anchor_i)
                frac = float(w_idx - last_anchor_i) / float(rem_words)
                return last_anchor_e + frac * (vocal_last_t - last_anchor_e)
            return last_anchor_e
        lo, hi = 0, len(sorted_anchors) - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if sorted_anchors[mid][0] <= w_idx:
                lo = mid
            else:
                hi = mid
        i0, (t0_s, t0_e) = sorted_anchors[lo]
        i1, (t1_s, _) = sorted_anchors[hi]
        gap_sec = max(0.0, t1_s - t0_e)
        unmatched_between = (i1 - i0 - 1)
        if gap_sec > 4.0:
            # If a whole stanza/chorus (>= 6 words) was missed by ASR (e.g. vocoder, shoegaze reverb, scream),
            # map it directly onto the actual active Demucs vocal energy region inside [t0_e, t1_s]!
            if unmatched_between >= 6 and env_times is not None and env_rms is not None and len(env_times) > 2:
                e_i0 = int(np.searchsorted(env_times, t0_e + 0.15, side="left"))
                e_i1 = int(np.searchsorted(env_times, t1_s - 0.15, side="right"))
                e_i0 = max(0, min(len(env_rms) - 1, e_i0))
                e_i1 = max(e_i0, min(len(env_rms), e_i1))
                act_idx = np.where(env_rms[e_i0:e_i1] >= silence_thresh * 1.15)[0]
                if len(act_idx) >= 20:
                    # Drop isolated noise spikes; take 2nd..98th percentile of active vocal frame times
                    v_lo = float(env_times[e_i0 + int(np.percentile(act_idx, 2))])
                    v_hi = float(env_times[e_i0 + int(np.percentile(act_idx, 98))])
                    if v_hi - v_lo >= 1.5:
                        frac = (w_idx - i0) / float(max(1, i1 - i0))
                        return v_lo + frac * (v_hi - v_lo)
            # Across a long instrumental break with only 1-5 verse-edge words, keep them attached
            # to their adjacent vocal anchor rather than stranding them in mid-silence.
            d_left = w_idx - i0
            d_right = i1 - w_idx
            if d_left <= d_right:
                return min(t1_s - 0.5, t0_e + d_left * 0.55)
            return max(t0_e + 0.5, t1_s - d_right * 0.55)
        frac = (w_idx - i0) / float(max(1, i1 - i0))
        return t0_e + frac * gap_sec

    # 5. Compute accurate [start, end] for each lyric line + carry per-word specs & anchor hints
    # Guard against isolated intro/solo ASR hallucinations hijacking the first or last word of a line
    # (e.g. a stray ASR word at 0.5s pulling word 0 away from words 1..5 at 42s!).
    raw_segs: List[Tuple[float, float, str, int, str, bool, List[Dict[str, object]]]] = []
    for w0, w1, clean_text, l_idx, l_sec, l_talkie in line_word_spans:
        in_line = [(wi, matched_word_times[wi]) for wi in range(w0, w1) if wi in matched_word_times]
        while len(in_line) >= 2 and (in_line[1][1][0] - in_line[0][1][1]) > 8.0:
            in_line.pop(0)
        while len(in_line) >= 2 and (in_line[-1][1][0] - in_line[-2][1][1]) > 8.0:
            in_line.pop()
        in_line_map = dict(in_line)

        if in_line:
            first_wi, (first_s, _) = in_line[0]
            last_wi, (_, last_e) = in_line[-1]
            prefix_w = first_wi - w0
            suffix_w = (w1 - 1) - last_wi
            t_start = max(0.0, first_s - min(3.0, prefix_w * 0.90) - 0.45)
            t_end = min(duration_sec, last_e + min(3.0, suffix_w * 0.90) + 0.45)
        else:
            t_start = max(0.0, _interp_word_time(w0) - 0.25)
            t_end = min(duration_sec, max(t_start + 1.0, _interp_word_time(w1 - 1) + 0.40))

        seg_words: List[Dict[str, object]] = []
        for wi in range(w0, w1):
            cw, wt, li, sec = word_specs[wi]
            if wi in in_line_map:
                as0, as1 = in_line_map[wi]
            elif in_line:
                # Interpolate/extrapolate smoothly relative to the coherent line cluster
                if wi < in_line[0][0]:
                    as0 = max(t_start, in_line[0][1][0] - (in_line[0][0] - wi) * 0.55)
                    as1 = as0 + 0.35
                elif wi > in_line[-1][0]:
                    as0 = min(t_end - 0.15, in_line[-1][1][1] + (wi - in_line[-1][0] - 1) * 0.55)
                    as1 = as0 + 0.35
                else:
                    as0 = _interp_word_time(wi)
                    as1 = as0 + 0.25
            else:
                as0 = _interp_word_time(wi)
                as1 = as0 + 0.25
            seg_words.append(
                {
                    "text": cw,
                    "is_talkie": wt,
                    "line_index": li,
                    "section": sec,
                    "anchor_start": round(as0, 3),
                    "anchor_end": round(as1, 3),
                }
            )
        raw_segs.append((t_start, max(t_start + 0.6, t_end), clean_text, l_idx, l_sec, l_talkie, seg_words, len(in_line)))

    # 6. Merge contiguous lines (gap < 0.75s, combined duration <= 15.0s) into tight
    #    pause-separated vocal blocks so Whisper DTW stays locked with minimal mid-verse drift.
    #    NEVER merge two lines across an empty instrumental break between distinct vocal_chunks!
    def _crosses_chunk_gap(t_a: float, t_b: float) -> bool:
        if not vocal_chunks or t_b <= t_a + 1.5:
            return False
        for ci in range(len(vocal_chunks) - 1):
            gap_s = vocal_chunks[ci][1]
            gap_e = vocal_chunks[ci + 1][0]
            if (gap_e - gap_s) >= 2.5 and t_a <= gap_s + 0.6 and t_b >= gap_e - 0.6:
                return True
        return False

    merged_blocks: List[Dict[str, object]] = []
    block_meta: List[Tuple[int, str, bool]] = []
    for s, e, txt, l_idx, l_sec, l_talkie, seg_words, n_matched in raw_segs:
        if merged_blocks:
            prev = merged_blocks[-1]
            prev_s = float(prev["start"])
            prev_e = float(prev["end"])
            prev_l_idx, prev_sec, prev_talkie = block_meta[-1]
            gap = s - prev_e
            combined_dur = max(e, prev_e) - prev_s
            same_mode = (l_sec == prev_sec) and (l_talkie == prev_talkie)
            if gap < 0.75 and combined_dur <= 15.0 and same_mode and not _crosses_chunk_gap(prev_e, s):
                prev["text"] = f"{prev['text']} {txt}"
                prev["end"] = round(min(duration_sec, max(prev_e, e)), 3)
                prev["words"].extend(seg_words)
                prev["matched_count"] = int(prev.get("matched_count", 0)) + n_matched
                continue

            # Otherwise keep separate block and ensure strictly non-overlapping boundaries
            if s < prev_e:
                mid = 0.5 * (prev_e + s)
                if mid > prev_s + 0.35:
                    prev["end"] = round(mid, 3)
                    s = mid
                else:
                    s = prev_e

        e = max(s + 0.5, min(duration_sec, e))
        merged_blocks.append(
            {
                "text": txt,
                "start": round(s, 3),
                "end": round(e, 3),
                "words": list(seg_words),
                "matched_count": n_matched,
            }
        )
        block_meta.append((l_idx, l_sec, l_talkie))

    # 7. Safely snap block tails to enclosing ASR/VAD segment end (capped at +2.5s so an
    #    extra repeated outro ad-lib never stretches a chorus block by 10+ seconds), and
    #    guarantee every block fits inside Whisper's 30s window (<= 29.0s).
    if asr_segments and merged_blocks:
        for bi, blk in enumerate(merged_blocks):
            bs = float(blk["start"])
            be = float(blk["end"])
            next_bs = float(merged_blocks[bi + 1]["start"]) if bi + 1 < len(merged_blocks) else duration_sec
            max_tail = min(duration_sec, bs + 29.0, be + 2.5, next_bs - 0.10 if next_bs > be + 0.20 else be)
            for seg in asr_segments:
                ss, se = float(seg["start"]), float(seg["end"])
                if ss - 1.0 <= be <= se + 0.5 and se > be:
                    new_end = min(se + 0.15, max_tail)
                    if new_end > be:
                        blk["end"] = round(new_end, 3)
                    break

    # 8. Chunk-bounded leading-vocal rescue:
    #    If Whisper ASR missed a heavily vocoded/reverbed leading stanza inside a verified
    #    high-RMS Demucs vocal chunk [ch_s, ch_e], the blocks inside that chunk will start
    #    >= 4s late and be overcrowded (>= 2.5 words/s) with low ASR match ratio (< 0.55).
    #    Redistribute those blocks proportionally across [ch_s, last_end] strictly INSIDE the
    #    same verified vocal chunk (never crossing into preceding instrumental breaks!).
    if vocal_chunks and merged_blocks:
        for ch_s, ch_e in vocal_chunks:
            in_chunk_idxs = [
                bi
                for bi, b in enumerate(merged_blocks)
                if float(b["start"]) >= ch_s - 0.5 and float(b["end"]) <= ch_e + 1.0
            ]
            if not in_chunk_idxs:
                continue
            first_i, last_i = in_chunk_idxs[0], in_chunk_idxs[-1]
            first_s = float(merged_blocks[first_i]["start"])
            last_e = float(merged_blocks[last_i]["end"])
            missing_lead = first_s - ch_s
            if missing_lead < 4.5:
                continue
            # Ensure no earlier block already occupies [ch_s, first_s]
            if first_i > 0 and float(merged_blocks[first_i - 1]["end"]) > ch_s + 1.0:
                continue
            total_words = sum(len(merged_blocks[bi].get("words") or []) for bi in in_chunk_idxs)
            total_matched = sum(int(merged_blocks[bi].get("matched_count", 0)) for bi in in_chunk_idxs)
            covered_dur = max(1.0, last_e - first_s)
            if total_words < 12:
                continue
            wps = total_words / covered_dur
            match_ratio = total_matched / float(total_words)
            if wps < 2.5 or match_ratio >= 0.55:
                continue

            # Expand & re-proportion blocks across [ch_s, last_e] by word count so DTW gets exact windows
            span_s = ch_s + 0.15
            span_e = max(span_s + 2.0, last_e)
            total_span = span_e - span_s
            cur_t = span_s
            for bi in in_chunk_idxs:
                blk = merged_blocks[bi]
                bwords = blk.get("words") or []
                n_bw = max(1, len(bwords))
                b_dur = total_span * (n_bw / float(total_words))
                b_s = cur_t
                b_e = min(span_e, cur_t + b_dur)
                blk["start"] = round(b_s, 3)
                blk["end"] = round(max(b_s + 0.5, b_e), 3)
                w_step = max(0.05, (b_e - b_s) / float(n_bw))
                for wi, bw in enumerate(bwords):
                    bw["anchor_start"] = round(b_s + wi * w_step, 3)
                    bw["anchor_end"] = round(min(b_e, b_s + (wi + 1) * w_step), 3)
                cur_t = b_e

        # Split any rescued block that grew > 16.0s into <= 16.0s sub-blocks at line boundaries
        split_blocks: List[Dict[str, object]] = []
        split_meta: List[Tuple[int, str, bool]] = []
        for blk, meta in zip(merged_blocks, block_meta):
            bwords = list(blk.get("words") or [])
            bs, be = float(blk["start"]), float(blk["end"])
            if (be - bs) > 16.0 and len(bwords) >= 8:
                n_parts = max(2, int(np.ceil((be - bs) / 14.0)))
                chunk_sz = max(4, int(np.ceil(len(bwords) / float(n_parts))))
                for start_i in range(0, len(bwords), chunk_sz):
                    sub_w = bwords[start_i : start_i + chunk_sz]
                    if not sub_w:
                        continue
                    sub_s = float(sub_w[0].get("anchor_start", bs))
                    sub_e = float(sub_w[-1].get("anchor_end", be))
                    split_blocks.append(
                        {
                            "text": " ".join(str(x.get("text", "")) for x in sub_w),
                            "start": round(sub_s, 3),
                            "end": round(max(sub_s + 0.5, sub_e), 3),
                            "words": sub_w,
                            "matched_count": int(blk.get("matched_count", 0)) // n_parts,
                        }
                    )
                    split_meta.append(meta)
            else:
                split_blocks.append(blk)
                split_meta.append(meta)
        merged_blocks, block_meta = split_blocks, split_meta

    return merged_blocks, block_meta


def _score_phrase_match(u_words: List[str], u_chars: str, c_words: List[str], c_chars: str) -> float:
    """Blended char-stream + ordered word-hit similarity in [0, 1] tolerant to ASR split/merged Hungarian words."""
    if not u_chars or not c_chars:
        return 0.0
    len_ratio = min(len(u_chars), len(c_chars)) / float(max(len(u_chars), len(c_chars)))
    if len_ratio < 0.42:
        return 0.0
    char_ratio = difflib.SequenceMatcher(None, u_chars, c_chars, autojunk=False).ratio()
    if char_ratio < 0.42:
        return char_ratio * 0.85

    # Fast greedy ordered word similarity
    matched = 0.0
    ci = 0
    nc = len(c_words)
    for uw in u_words:
        best_s = 0.0
        best_k = -1
        for k in range(ci, min(nc, ci + 4)):
            s = _word_sim(uw, c_words[k])
            if s > best_s:
                best_s = s
                best_k = k
        if best_s >= 0.48 and best_k >= 0:
            matched += best_s
            ci = best_k + 1
    word_ratio = matched / float(max(1, max(len(u_words), len(c_words))))
    return 0.60 * char_ratio + 0.40 * word_ratio


def _snap_window_to_vocal_burst(
    win_s: float,
    win_e: float,
    prev_end: float,
    next_start: float,
    env_times: np.ndarray,
    env_rms: np.ndarray,
    silence_thresh: float,
    max_expand_sec: float = 2.6,
) -> Tuple[float, float]:
    """Expand a Whisper DTW block window outward if it lands mid-vocal-burst (never clipping word onsets/tails)."""
    if len(env_times) < 2:
        return win_s, win_e
    hop = float(env_times[1] - env_times[0])
    sil_run_req = max(2, int(round(0.045 / max(hop, 1e-4))))
    burst_thresh = silence_thresh * 1.25

    new_s, new_e = win_s, win_e

    # Backward snap if win_s lands inside an active vocal burst (e.g. Lidocain "Ezután" starting 1s earlier!)
    idx_s = int(np.searchsorted(env_times, win_s, side="left"))
    idx_s = max(0, min(len(env_rms) - 1, idx_s))
    local_s_rms = float(np.max(env_rms[max(0, idx_s - 2) : min(len(env_rms), idx_s + 3)]))
    if local_s_rms >= burst_thresh and win_s > prev_end + 0.05:
        min_s = max(prev_end, win_s - max_expand_sec)
        min_idx = int(np.searchsorted(env_times, min_s, side="left"))
        sil_cnt = 0
        reached = idx_s
        for fi in range(idx_s, min_idx - 1, -1):
            if float(env_rms[fi]) < silence_thresh:
                sil_cnt += 1
                if sil_cnt >= sil_run_req:
                    reached = fi + sil_run_req
                    break
            else:
                sil_cnt = 0
                reached = fi
        new_s = max(min_s, float(env_times[reached]) - 0.06)

    # Forward snap if win_e lands inside an active vocal burst (respecting Whisper's 29.0s window)
    idx_e = int(np.searchsorted(env_times, win_e, side="left"))
    idx_e = max(0, min(len(env_rms) - 1, idx_e))
    local_e_rms = float(np.max(env_rms[max(0, idx_e - 2) : min(len(env_rms), idx_e + 3)]))
    if local_e_rms >= burst_thresh and win_e < next_start - 0.05:
        max_e = min(next_start, win_e + max_expand_sec, new_s + 29.0)
        max_idx = min(len(env_rms) - 1, int(np.searchsorted(env_times, max_e, side="right")))
        sil_cnt = 0
        reached = idx_e
        for fi in range(idx_e, max_idx + 1):
            if float(env_rms[fi]) < silence_thresh:
                sil_cnt += 1
                if sil_cnt >= sil_run_req:
                    reached = fi - sil_run_req
                    break
            else:
                sil_cnt = 0
                reached = fi
        new_e = min(max_e, float(env_times[reached]) + 0.08)

    return new_s, max(new_s + 0.3, new_e)


def reconcile_uncovered_audio_with_lyrics(
    coarse_blocks: List[Dict[str, object]],
    lyric_lines: List[object],
    asr_timed_words: List[TimedWord],
    env_times: np.ndarray,
    env_rms: np.ndarray,
    silence_thresh: float,
    duration_sec: float,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Audio-First Lyric Reconciliation: reconcile website lyrics against the actual sung vocal stem.

    Solves all real-world lyric-website mismatches automatically:
    1. Unlisted chorus/stanza repetitions (e.g. Kispál — Húsrágó hídverő singing lines 9–17 twice when
       the website wrote them once; Lidocain echoing "Mi vár?" / "Ezután mi vár?" in Chorus 2) ->
       matches the uncovered vocal span back to clean `lyrics.txt` wording & inserts it at exact audio time!
    2. Genuinely extra sung words omitted from `lyrics.txt` (high vocal RMS + high Whisper confidence) ->
       inserts the heard Hungarian words at their exact sung timestamp with a QA note.
    3. Phantom `lyrics.txt` lines that were never sung (0 ASR hits + dead instrumental silence) ->
       skips them cleanly instead of smearing unsung lyrics over silence.
    """
    qa_notes: List[Dict[str, object]] = []
    if not coarse_blocks:
        return coarse_blocks, qa_notes

    def _rms_stats(t0: float, t1: float) -> Tuple[float, float]:
        if len(env_times) < 2:
            return 0.1, 1.0
        i0 = max(0, int(np.searchsorted(env_times, t0, side="left")))
        i1 = min(len(env_rms), max(i0 + 1, int(np.searchsorted(env_times, t1, side="right"))))
        seg = env_rms[i0:i1]
        if len(seg) == 0:
            return 0.0, 0.0
        return float(np.mean(seg)), float(np.mean(seg >= silence_thresh))

    # 1. Drop phantom zero-matched blocks sitting in dead instrumental silence
    active_blocks: List[Dict[str, object]] = []
    for blk in coarse_blocks:
        bs, be = float(blk["start"]), float(blk["end"])
        n_matched = int(blk.get("matched_count", 1))
        mean_r, act_frac = _rms_stats(bs, be)
        if n_matched == 0 and act_frac < 0.12 and mean_r < silence_thresh * 0.75:
            qa_notes.append(
                {
                    "severity": "warning",
                    "code": "phantom_lyric_skipped",
                    "timestamp_sec": round(bs, 2),
                    "timestamp_mmss": format_mmss(bs),
                    "track": "PART VOCALS",
                    "message": f"Skipped unsung lyrics line in silence: '{str(blk.get('text', ''))[:60]}'.",
                }
            )
            continue
        active_blocks.append(dict(blk))

    if not asr_timed_words or not lyric_lines:
        return active_blocks, qa_notes

    # 2. Identify uncovered vocal ASR words (midpoint outside all existing blocks +/- 0.35s)
    uncovered_runs: List[List[TimedWord]] = []
    cur_run: List[TimedWord] = []

    def _is_covered(t_mid: float) -> bool:
        for blk in active_blocks:
            if float(blk["start"]) - 0.35 <= t_mid <= float(blk["end"]) + 0.35:
                return True
        return False

    for aw in asr_timed_words:
        mid_t = 0.5 * (aw.start_sec + aw.end_sec)
        if _is_covered(mid_t):
            if cur_run:
                uncovered_runs.append(cur_run)
                cur_run = []
            continue
        # Only keep words with actual vocal energy
        w_rms, _ = _rms_stats(aw.start_sec, aw.end_sec)
        if w_rms < silence_thresh * 0.85:
            continue
        if cur_run and (aw.start_sec - cur_run[-1].end_sec) >= 2.2:
            uncovered_runs.append(cur_run)
            cur_run = []
        cur_run.append(aw)
    if cur_run:
        uncovered_runs.append(cur_run)

    if not uncovered_runs:
        return active_blocks, qa_notes

    # 3. Build clean library of `lyrics.txt` lines for matching unlisted repeats
    lib_lines: List[Dict[str, object]] = []
    for ln in lyric_lines:
        w_objs: List[Dict[str, object]] = []
        norm_ws: List[str] = []
        for raw_w in ln.words:
            wt = bool(ln.is_talkie) or raw_w.startswith("#") or raw_w.endswith("#")
            cw = raw_w.strip("#").strip(",.;:!?\"„“”()–—…")
            nw = _norm_char_stream(cw)
            if cw and nw:
                w_objs.append(
                    {
                        "text": cw,
                        "is_talkie": wt,
                        "line_index": ln.index,
                        "section": ln.section,
                    }
                )
                norm_ws.append(nw)
        if norm_ws:
            lib_lines.append(
                {
                    "words": w_objs,
                    "norm_words": norm_ws,
                    "norm_chars": "".join(norm_ws),
                    "text": " ".join(x["text"] for x in w_objs),
                    "section": ln.section,
                    "is_talkie": bool(ln.is_talkie),
                }
            )

    inserted_blocks: List[Dict[str, object]] = []
    n_lib = len(lib_lines)

    for run in uncovered_runs:
        u_start = run[0].start_sec
        u_end = run[-1].end_sec
        u_dur = u_end - u_start
        if len(run) < 2 or u_dur < 0.55:
            continue
        mean_r, act_frac = _rms_stats(u_start, u_end)
        if mean_r < silence_thresh * 1.2 or act_frac < 0.25:
            continue

        u_norm_words = [_norm_char_stream(w.text) for w in run if _norm_char_stream(w.text)]
        u_chars = "".join(u_norm_words)
        if len(u_norm_words) < 2 or len(u_chars) < 4:
            continue

        best_score = 0.0
        best_words: Optional[List[Dict[str, object]]] = None
        best_text = ""

        # Candidate search A: contiguous 1..14 line slices from `lyrics.txt`
        max_span_lines = min(14, n_lib)
        for a in range(n_lib):
            c_words: List[str] = []
            c_chars_parts: List[str] = []
            c_objs: List[Dict[str, object]] = []
            for b in range(a, min(n_lib, a + max_span_lines)):
                c_words.extend(lib_lines[b]["norm_words"])
                c_chars_parts.append(str(lib_lines[b]["norm_chars"]))
                c_objs.extend(lib_lines[b]["words"])
                c_chars = "".join(c_chars_parts)
                # Fast length prune
                if len(c_chars) > len(u_chars) * 2.1:
                    break
                if len(c_chars) < len(u_chars) * 0.45:
                    continue
                sc = _score_phrase_match(u_norm_words, u_chars, c_words, c_chars)
                if sc > best_score:
                    best_score = sc
                    best_words = [dict(x) for x in c_objs]
                    best_text = " ".join(str(x["text"]) for x in c_objs)

        # Candidate search B: short sub-line phrases (catches echoes like "Mi vár?" from "Ezután mi vár?")
        if len(u_norm_words) <= 5:
            win_len = len(u_norm_words)
            for item in lib_lines:
                lw = item["norm_words"]
                if len(lw) <= win_len:
                    continue
                for offset in range(0, len(lw) - win_len + 1):
                    sub_w = lw[offset : offset + win_len]
                    sub_c = "".join(sub_w)
                    sc = _score_phrase_match(u_norm_words, u_chars, sub_w, sub_c)
                    if sc > best_score:
                        best_score = sc
                        sub_objs = item["words"][offset : offset + win_len]
                        best_words = [dict(x) for x in sub_objs]
                        best_text = " ".join(str(x["text"]) for x in sub_objs)

        # Candidate search C: repeated short chorus/hook (e.g. 4x "Küldjem el" or 2x "Nagyon jó csávó a Markó")
        if best_score < 0.75 and len(u_norm_words) >= 4:
            for item in lib_lines:
                lw = item["norm_words"]
                lc = str(item["norm_chars"])
                if not lc or len(lc) > len(u_chars) * 0.65:
                    continue
                est_rep = max(2, min(6, int(round(len(u_chars) / float(len(lc))))))
                for rep in {est_rep, max(2, est_rep - 1), min(6, est_rep + 1)}:
                    rep_w = lw * rep
                    rep_c = lc * rep
                    sc = _score_phrase_match(u_norm_words, u_chars, rep_w, rep_c)
                    if sc > best_score:
                        best_score = sc
                        rep_objs = [dict(x) for _ in range(rep) for x in item["words"]]
                        best_words = rep_objs
                        best_text = " ".join(str(x["text"]) for x in rep_objs)

        min_match_score = 0.76 if len(u_norm_words) <= 4 else 0.60
        if best_score >= min_match_score and best_words:
            # Stamp interpolated anchor hints across [u_start, u_end]
            n_bw = len(best_words)
            step = max(0.08, u_dur / float(max(1, n_bw)))
            for wi, bw in enumerate(best_words):
                bw["anchor_start"] = round(u_start + wi * step, 3)
                bw["anchor_end"] = round(min(u_end, u_start + (wi + 1) * step), 3)
            inserted_blocks.append(
                {
                    "text": best_text,
                    "start": round(max(0.0, u_start - 0.25), 3),
                    "end": round(min(duration_sec, u_end + 0.35), 3),
                    "words": best_words,
                    "matched_count": len(run),
                }
            )
            qa_notes.append(
                {
                    "severity": "warning",
                    "code": "audio_repeat_reconciled",
                    "timestamp_sec": round(u_start, 2),
                    "timestamp_mmss": format_mmss(u_start),
                    "track": "PART VOCALS",
                    "message": f"Audio-first sync added unlisted sung repeat (match {best_score:.0%}): '{best_text[:70]}'.",
                }
            )
            continue

        # Otherwise: check if this is genuinely extra sung Hungarian text not anywhere in lyrics.txt
        mean_prob = float(np.mean([w.confidence for w in run]))
        uniq_ratio = len(set(u_norm_words)) / float(len(u_norm_words))
        if len(run) >= 3 and u_dur >= 1.2 and mean_prob >= 0.52 and mean_r >= silence_thresh * 1.8 and uniq_ratio >= 0.45:
            extra_words = [
                {
                    "text": w.text,
                    "is_talkie": False,
                    "line_index": 9000,
                    "section": "verse_1",
                    "anchor_start": round(w.start_sec, 3),
                    "anchor_end": round(w.end_sec, 3),
                }
                for w in run
            ]
            extra_txt = " ".join(w.text for w in run)
            inserted_blocks.append(
                {
                    "text": extra_txt,
                    "start": round(max(0.0, u_start - 0.20), 3),
                    "end": round(min(duration_sec, u_end + 0.30), 3),
                    "words": extra_words,
                    "matched_count": len(run),
                }
            )
            qa_notes.append(
                {
                    "severity": "warning",
                    "code": "audio_extra_lyric_inserted",
                    "timestamp_sec": round(u_start, 2),
                    "timestamp_mmss": format_mmss(u_start),
                    "track": "PART VOCALS",
                    "message": f"Inserted sung vocal absent from lyrics.txt (conf {mean_prob:.2f}): '{extra_txt[:70]}'.",
                }
            )

    if not inserted_blocks:
        return active_blocks, qa_notes

    # 4. Sort chronologically, enforce non-overlapping boundaries, and fuse adjacent blocks (<= 27.5s)
    # Build line_index -> clean word list lookup so fusing a reconciled repeat with an existing
    # stanza half can cleanly bridge any 1–3 line seam gap (e.g. Kispál — Húsrágó hídverő).
    words_by_line_idx: Dict[int, List[Dict[str, object]]] = {}
    for item in lib_lines:
        if item["words"]:
            li_key = int(item["words"][0]["line_index"])
            words_by_line_idx[li_key] = list(item["words"])

    for blk in active_blocks:
        blk["_reconciled"] = False
    for blk in inserted_blocks:
        blk["_reconciled"] = True

    combined = sorted(active_blocks + inserted_blocks, key=lambda b: float(b["start"]))
    fused: List[Dict[str, object]] = []
    for blk in combined:
        bs, be = float(blk["start"]), float(blk["end"])
        bwords = list(blk.get("words") or [])
        if not bwords:
            continue
        is_rec = bool(blk.get("_reconciled", False))
        if fused:
            prev = fused[-1]
            prev_s, prev_e = float(prev["start"]), float(prev["end"])
            prev_talkie = bool(prev["words"][0].get("is_talkie", False))
            cur_talkie = bool(bwords[0].get("is_talkie", False))
            prev_rec = bool(prev.get("_reconciled", False))
            gap = bs - prev_e
            combined_dur = max(be, prev_e) - prev_s
            if gap < 1.5 and combined_dur <= 27.5 and prev_talkie == cur_talkie:
                # Bridge any 1–3 line seam gap when fusing an existing stanza half with a reconciled repeat
                if is_rec or prev_rec:
                    prev_li = int(prev["words"][-1].get("line_index", -1))
                    cur_li = int(bwords[0].get("line_index", -1))
                    if 0 <= prev_li < cur_li and 1 <= (cur_li - prev_li - 1) <= 3:
                        seam_words: List[Dict[str, object]] = []
                        for mid_li in range(prev_li + 1, cur_li):
                            if mid_li in words_by_line_idx:
                                for wobj in words_by_line_idx[mid_li]:
                                    wcopy = dict(wobj)
                                    wcopy["anchor_start"] = round(0.5 * (prev_e + bs), 3)
                                    wcopy["anchor_end"] = round(0.5 * (prev_e + bs) + 0.25, 3)
                                    seam_words.append(wcopy)
                        if seam_words:
                            seam_txt = " ".join(str(x["text"]) for x in seam_words)
                            prev["text"] = f"{prev['text']} {seam_txt}"
                            prev["words"].extend(seam_words)
                prev["text"] = f"{prev['text']} {blk['text']}"
                prev["end"] = round(min(duration_sec, max(prev_e, be)), 3)
                prev["words"].extend(bwords)
                prev["matched_count"] = int(prev.get("matched_count", 0)) + int(blk.get("matched_count", 0))
                prev["_reconciled"] = prev_rec or is_rec
                continue
            if bs < prev_e:
                mid = 0.5 * (prev_e + bs)
                if mid > prev_s + 0.35:
                    prev["end"] = round(mid, 3)
                    bs = mid
                else:
                    bs = prev_e
        fused.append(
            {
                "text": str(blk["text"]),
                "start": round(bs, 3),
                "end": round(max(bs + 0.4, min(duration_sec, be)), 3),
                "words": bwords,
                "matched_count": int(blk.get("matched_count", 0)),
                "_reconciled": is_rec,
            }
        )

    return fused, qa_notes


def _decode_word_token_spans(
    tokenizer: object,
    word_tokens: List[int],
    token_starts: List[float],
    token_ends: List[float],
) -> List[Tuple[str, float, float]]:
    """Decode GPT-2 BPE word tokens into clean UTF-8 (piece, start, end) spans without mojibake."""
    spans: List[Tuple[str, float, float]] = []
    buf_toks: List[int] = []
    buf_start: Optional[float] = None
    buf_end: float = 0.0

    for tok_id, ts, te in zip(word_tokens, token_starts, token_ends):
        if buf_start is None:
            buf_start = ts
        buf_toks.append(tok_id)
        buf_end = te
        decoded = tokenizer.decode(buf_toks)
        # Keep accumulating if multi-byte UTF-8 Hungarian character (e.g. ő/ű) is split across tokens
        if "\ufffd" in decoded:
            continue
        clean_piece = decoded.strip()
        if clean_piece:
            spans.append((clean_piece, buf_start, max(buf_start, buf_end)))
        buf_toks = []
        buf_start = None

    if buf_toks and buf_start is not None:
        decoded = tokenizer.decode(buf_toks).replace("\ufffd", "").strip()
        if decoded:
            spans.append((decoded, buf_start, max(buf_start, buf_end)))

    return spans


def _force_align_block_with_whisper(
    wm: object,
    tokenizer: object,
    audio_16k: np.ndarray,
    block_start: float,
    block_end: float,
    block_words: List[Dict[str, object]],
    depth: int = 0,
) -> List[TimedWord]:
    """Run Whisper cross-attention DTW forced alignment (`ctranslate2.models.Whisper.align`) on one block.

    Unlike spoken-speech wav2vec2 CTC (which races through elongated sung vowels and collapses mid-sentence),
    Whisper's cross-attention DTW natively handles singing, sustained notes, and rapid rock verses,
    returning frame-accurate 20ms word and sub-word BPE token timestamps.
    """
    if not block_words:
        return []

    total_dur_audio = len(audio_16k) / 16000.0
    b0 = max(0.0, min(total_dur_audio - 0.1, float(block_start)))
    b1 = max(b0 + 0.15, min(total_dur_audio, float(block_end)))

    # If a block exceeds Whisper's 29.2s safe encoder window, split cleanly at its midpoint word
    if (b1 - b0) > 29.2 and len(block_words) >= 2 and depth < 3:
        mid_i = len(block_words) // 2
        mid_t = float(block_words[mid_i].get("anchor_start", 0.5 * (b0 + b1)))
        mid_t = max(b0 + 1.0, min(b1 - 1.0, mid_t))
        left = _force_align_block_with_whisper(wm, tokenizer, audio_16k, b0, min(b1, mid_t + 0.25), block_words[:mid_i], depth + 1)
        right = _force_align_block_with_whisper(wm, tokenizer, audio_16k, max(b0, mid_t - 0.25), b1, block_words[mid_i:], depth + 1)
        return left + right

    # Build 1-to-1 per-word BPE token slices so hyphens/UTF-8 never misalign word counts
    all_tokens: List[int] = []
    word_slices: List[Tuple[int, int, Dict[str, object]]] = []
    for w_spec in block_words:
        raw_txt = str(w_spec["text"])
        clean_for_tok = re.sub(r"[,.;:!?\"„“”()\[\]…]+", "", raw_txt).strip()
        if not clean_for_tok:
            clean_for_tok = raw_txt.strip()
        wtoks = tokenizer.encode(" " + clean_for_tok)
        if not wtoks:
            continue
        t_lo = len(all_tokens)
        all_tokens.extend(wtoks)
        t_hi = len(all_tokens)
        word_slices.append((t_lo, t_hi, w_spec))

    if not all_tokens or not word_slices:
        return []

    # Whisper decoder context safety cap (~440 tokens max)
    if len(all_tokens) > 380 and len(block_words) >= 4 and depth < 3:
        mid_i = len(block_words) // 2
        mid_t = float(block_words[mid_i].get("anchor_start", 0.5 * (b0 + b1)))
        mid_t = max(b0 + 1.0, min(b1 - 1.0, mid_t))
        left = _force_align_block_with_whisper(wm, tokenizer, audio_16k, b0, min(b1, mid_t + 0.25), block_words[:mid_i], depth + 1)
        right = _force_align_block_with_whisper(wm, tokenizer, audio_16k, max(b0, mid_t - 0.25), b1, block_words[mid_i:], depth + 1)
        return left + right

    i0 = max(0, int(round(b0 * 16000)))
    i1 = min(len(audio_16k), int(round(b1 * 16000)))
    seg_audio = audio_16k[i0:i1]
    if len(seg_audio) < 400:
        return []

    features = wm.feature_extractor(seg_audio)
    max_frames = int(wm.feature_extractor.nb_max_frames)
    num_frames = min(int(features.shape[-1]), max_frames)
    if features.shape[-1] < max_frames:
        pad = np.zeros((features.shape[0], max_frames - features.shape[-1]), dtype=features.dtype)
        feat_padded = np.concatenate([features, pad], axis=-1)
    else:
        feat_padded = features[:, :max_frames]

    enc = wm.encode(feat_padded)
    # NOTE: ctranslate2 Whisper.align takes mel `num_frames` directly (it handles /2 internally).
    align_res = wm.model.align(
        enc,
        tokenizer.sot_sequence,
        [all_tokens],
        num_frames,
        median_filter_width=7,
    )[0]

    alignments = align_res.alignments
    probs = align_res.text_token_probs
    text_idx = np.array([pair[0] for pair in alignments], dtype=np.int32)
    time_idx = np.array([pair[1] for pair in alignments], dtype=np.int32)
    jumps = np.pad(np.diff(text_idx), (1, 0), constant_values=1).astype(bool)
    jump_times = time_idx[jumps] / float(wm.tokens_per_second)

    # Ensure jump_times covers len(all_tokens) + 1 boundaries safely
    n_toks = len(all_tokens)
    if len(jump_times) < n_toks + 1:
        pad_t = float(jump_times[-1]) if len(jump_times) > 0 else (b1 - b0)
        jump_times = np.pad(jump_times, (0, (n_toks + 1) - len(jump_times)), constant_values=pad_t)

    out_words: List[TimedWord] = []
    collapsed_count = 0
    for t_lo, t_hi, w_spec in word_slices:
        ws = b0 + float(jump_times[t_lo])
        we = b0 + float(jump_times[t_hi])
        if we - ws < 0.02:
            collapsed_count += 1
        wp = float(np.mean(probs[t_lo:t_hi])) if t_hi > t_lo and t_hi <= len(probs) else 0.5
        tok_starts = [b0 + float(jump_times[ti]) for ti in range(t_lo, t_hi)]
        tok_ends = [b0 + float(jump_times[ti + 1]) for ti in range(t_lo, t_hi)]
        token_spans = _decode_word_token_spans(tokenizer, all_tokens[t_lo:t_hi], tok_starts, tok_ends)
        out_words.append(
            TimedWord(
                text=str(w_spec["text"]),
                start_sec=ws,
                end_sec=max(ws, we),
                is_talkie=bool(w_spec.get("is_talkie", False)),
                confidence=wp,
                line_index=int(w_spec.get("line_index", 0)),
                section=str(w_spec.get("section", "verse_1")),
                token_spans=token_spans if token_spans else None,
            )
        )

    # Self-healing split: if > 25% of words collapsed to 0s on a multi-line block, bisect at NW midpoint and re-align
    if len(block_words) >= 8 and collapsed_count / float(len(block_words)) > 0.25 and depth < 2:
        mid_i = len(block_words) // 2
        mid_t = float(block_words[mid_i].get("anchor_start", 0.5 * (b0 + b1)))
        if b0 + 0.8 < mid_t < b1 - 0.8:
            left = _force_align_block_with_whisper(wm, tokenizer, audio_16k, b0, min(b1, mid_t + 0.25), block_words[:mid_i], depth + 1)
            right = _force_align_block_with_whisper(wm, tokenizer, audio_16k, max(b0, mid_t - 0.25), b1, block_words[mid_i:], depth + 1)
            split_collapsed = sum(1 for w in (left + right) if (w.end_sec - w.start_sec) < 0.02)
            if split_collapsed < collapsed_count:
                return left + right

    return out_words


def _clamp_token_spans(
    token_spans: Optional[List[Tuple[str, float, float]]],
    new_start: float,
    new_end: float,
    extend_last_to: Optional[float] = None,
) -> Optional[List[Tuple[str, float, float]]]:
    """Clamp word sub-token spans cleanly into [new_start, new_end] while preserving relative durations."""
    if not token_spans:
        return None
    clamped: List[Tuple[str, float, float]] = []
    for idx, (txt, ts, te) in enumerate(token_spans):
        cs = max(new_start, min(new_end, ts))
        ce = max(cs, min(new_end, te))
        if idx == 0:
            cs = new_start
            ce = max(cs, ce)
        if idx == len(token_spans) - 1:
            ce = extend_last_to if extend_last_to is not None else new_end
            cs = min(cs, ce)
        clamped.append((txt, cs, ce))
    return clamped


def refine_words_acoustically(
    timed_words: List[TimedWord],
    env_times: np.ndarray,
    env_rms: np.ndarray,
    silence_thresh: float,
    pitch_times: Optional[np.ndarray] = None,
    pitch_midi: Optional[np.ndarray] = None,
    language: str = "hu",
) -> List[TimedWord]:
    """Refine aligned words against actual vocal RMS energy + voiced F0 pitch.

    Solves three singing-voice artifacts cleanly:
    1. Collapsed zero/tiny word runs (< 0.03s) are redistributed over active vocal frames between anchors.
    2. Leading/trailing dead silence absorbed by Whisper DTW across inter-line pauses is trimmed cleanly,
       restoring exact vocal onsets and natural GHWT Note 105 phrase breaks.
    3. Elongated sung final syllables that extend past a word's alignment end into open space are
       extended smoothly across the continuous vocal RMS + voiced F0 sustain tail.
    """
    if not timed_words or len(env_times) < 2:
        return timed_words

    words = [
        TimedWord(
            text=w.text,
            start_sec=w.start_sec,
            end_sec=max(w.start_sec, w.end_sec),
            is_talkie=w.is_talkie,
            confidence=w.confidence,
            line_index=w.line_index,
            section=w.section,
            token_spans=list(w.token_spans) if w.token_spans else None,
        )
        for w in timed_words
    ]
    audio_end = float(env_times[-1])
    hop = float(env_times[1] - env_times[0]) if len(env_times) > 1 else 0.01

    def _slice_idx(t0: float, t1: float) -> Tuple[int, int]:
        i0 = int(np.searchsorted(env_times, t0, side="left"))
        i1 = int(np.searchsorted(env_times, t1, side="right"))
        i0 = max(0, min(len(env_rms) - 1, i0))
        i1 = max(i0 + 1, min(len(env_rms), i1))
        return i0, i1

    # Pass A: Repair any collapsed zero/tiny word runs (< 0.032s per syllable, capped at 0.055s)
    # so DTW-crushed words (e.g. 40ms "gonna") rebalance cleanly into adjacent open space.
    n = len(words)

    def _is_crushed(w_obj: TimedWord) -> bool:
        n_syl = max(1, len(syllabify_word(w_obj.text, language=language)))
        min_ok = 0.028 if n_syl == 1 else min(0.055, 0.032 * n_syl)
        return (w_obj.end_sec - w_obj.start_sec) < min_ok

    idx = 0
    while idx < n:
        if not _is_crushed(words[idx]):
            idx += 1
            continue
        run_start = idx
        while idx < n and _is_crushed(words[idx]):
            idx += 1
        run_end = idx  # exclusive
        run_len = run_end - run_start

        left_bound = words[run_start - 1].end_sec + 0.01 if run_start > 0 else max(0.0, words[run_start].start_sec - 0.15)
        right_bound = words[run_end].start_sec - 0.01 if run_end < n else min(audio_end, words[run_end - 1].end_sec + 0.30 * run_len)
        avail = right_bound - left_bound
        # If tight against a long following word (e.g. 40ms "gonna" before 900ms "feel"),
        # borrow up to 0.18s * run_len from the overly long neighbor so syllables stay singable.
        if avail < 0.09 * run_len and run_end < n:
            nxt = words[run_end]
            nxt_dur = nxt.end_sec - nxt.start_sec
            if nxt_dur >= 0.45:
                borrow = min(nxt_dur - 0.28, 0.18 * run_len)
                if borrow > 0.03:
                    nxt.start_sec += borrow
                    nxt.token_spans = _clamp_token_spans(nxt.token_spans, nxt.start_sec, nxt.end_sec)
                    right_bound = nxt.start_sec - 0.01
                    avail = right_bound - left_bound
        if avail < 0.04 * run_len:
            # Tiny tight squeeze: ensure minimal legal duration without jumping past right_bound
            step = max(0.03, avail / max(1, run_len))
            cur = left_bound
            for k in range(run_start, run_end):
                words[k].start_sec = cur
                words[k].end_sec = cur + step * 0.9
                words[k].token_spans = None
                cur += step
            continue

        # Find active vocal region inside [left_bound, right_bound]
        i0, i1 = _slice_idx(left_bound, right_bound)
        active_rel = np.where(env_rms[i0:i1] >= silence_thresh)[0]
        if len(active_rel) >= 3:
            v_start = max(left_bound, float(env_times[i0 + int(active_rel[0])]) - 0.02)
            v_end = min(right_bound, float(env_times[i0 + int(active_rel[-1])]) + 0.03)
            if v_end - v_start < 0.06 * run_len:
                v_start, v_end = left_bound, right_bound
        else:
            v_start, v_end = left_bound, right_bound

        syl_weights = [max(1, len(syllabify_word(words[k].text, language=language))) for k in range(run_start, run_end)]
        w_sum = float(sum(syl_weights))
        cur = v_start
        span_dur = max(0.04 * run_len, v_end - v_start)
        for k, sw in zip(range(run_start, run_end), syl_weights):
            wd = span_dur * (sw / w_sum)
            words[k].start_sec = cur
            words[k].end_sec = cur + max(0.03, wd * 0.94)
            words[k].token_spans = None
            cur += wd

    # Pass B: Trim leading & trailing dead silence absorbed across inter-line pauses
    min_sil_frames = max(2, int(round(0.09 / max(hop, 1e-4))))
    sustain_active_run = max(2, int(round(0.025 / max(hop, 1e-4))))
    for w in words:
        dur = w.end_sec - w.start_sec
        if dur < 0.14:
            continue
        i0, i1 = _slice_idx(w.start_sec, w.end_sec)
        seg = env_rms[i0:i1]
        if len(seg) < min_sil_frames + sustain_active_run:
            continue

        active = seg >= silence_thresh
        if not np.any(active):
            continue

        new_s = w.start_sec
        new_e = w.end_sec

        # Leading silence trim: find first sustained active run if prefix has >= 90ms of silence
        first_active = -1
        consec = 0
        for fi, flag in enumerate(active):
            if flag:
                consec += 1
                if consec >= sustain_active_run:
                    first_active = fi - sustain_active_run + 1
                    break
            else:
                consec = 0
        if first_active >= min_sil_frames:
            cand_s = float(env_times[i0 + first_active]) - 0.02
            if new_e - cand_s >= 0.06:
                new_s = max(w.start_sec, cand_s)

        # Trailing silence trim: find last sustained active run if suffix has >= 90ms of silence
        last_active = -1
        consec = 0
        for fi in range(len(active) - 1, -1, -1):
            if active[fi]:
                consec += 1
                if consec >= sustain_active_run:
                    last_active = fi + sustain_active_run - 1
                    break
            else:
                consec = 0
        if last_active >= 0 and (len(active) - 1 - last_active) >= min_sil_frames:
            cand_e = float(env_times[i0 + last_active]) + 0.03
            if cand_e - new_s >= 0.06:
                new_e = min(w.end_sec, cand_e)

        if new_s != w.start_sec or new_e != w.end_sec:
            w.start_sec = new_s
            w.end_sec = new_e
            w.token_spans = _clamp_token_spans(w.token_spans, new_s, new_e)

        # Pass B2: Relative onset & reverb-tail snapper.
        # Whisper DTW often starts a phrase-initial word during the previous phrase's reverb tail
        # or singer breath (rms ~0.015-0.045, just above global silence_thresh), 0.15-1.4s before
        # the true sung attack (rms ~0.15-0.28). Snap start forward to the real vocal attack while
        # protecting unstressed first syllables of multi-syllable words (e.g. "a-bout").
        b2_dur = w.end_sec - w.start_sec
        if b2_dur >= 0.24:
            bi0, bi1 = _slice_idx(w.start_sec, w.end_sec)
            bseg = env_rms[bi0:bi1]
            word_peak = float(np.max(bseg)) if len(bseg) > 0 else 0.0
            if len(bseg) >= 10 and word_peak >= silence_thresh * 3.5:
                n_syl = max(1, len(syllabify_word(w.text, language=language)))
                onset_thresh = max(silence_thresh * 1.25, min(0.048, word_peak * 0.18))
                rise_thresh = max(onset_thresh * 1.35, word_peak * (0.42 if n_syl == 1 else 0.32))
                low_run_req = max(3, int(round(0.04 / max(hop, 1e-4))))
                min_trim_frames = max(5, int(round(0.08 / max(hop, 1e-4))))

                # Locate first sustained strong rise (>= 2 frames) so multi-syllable words anchor
                # on their first real syllable instead of jumping to a louder later syllable.
                rise_idx = -1
                r_consec = 0
                for fi, rv in enumerate(bseg):
                    if float(rv) >= rise_thresh:
                        r_consec += 1
                        if r_consec >= 2:
                            rise_idx = fi - 1
                            break
                    else:
                        r_consec = 0
                if rise_idx < 0:
                    rise_idx = int(np.argmax(bseg))

                if rise_idx >= min_trim_frames:
                    low_run = 0
                    onset_frame = 0
                    for fi in range(rise_idx, -1, -1):
                        if float(bseg[fi]) < onset_thresh:
                            low_run += 1
                            if low_run >= low_run_req:
                                onset_frame = fi + low_run_req
                                break
                        else:
                            low_run = 0
                    if onset_frame >= min_trim_frames:
                        prefix = bseg[:onset_frame]
                        prefix_mean = float(np.mean(prefix))
                        prefix_peak = float(np.max(prefix))
                        lead_n = min(len(bseg), max(4, int(round(0.15 / max(hop, 1e-4)))))
                        lead_mean = float(np.mean(bseg[:lead_n]))
                        max_pref_peak = word_peak * (0.35 if n_syl >= 2 else 0.44)
                        is_reverb_or_breath = (
                            (prefix_peak < max_pref_peak and prefix_mean < word_peak * 0.25)
                            or (n_syl == 1 and lead_mean < word_peak * 0.25 and prefix_mean < word_peak * 0.28)
                        )
                        if is_reverb_or_breath:
                            cand_s = max(w.start_sec, float(env_times[bi0 + onset_frame]) - 0.03)
                            min_keep_dur = max(0.11, 0.075 * n_syl)
                            if (w.end_sec - cand_s) >= min_keep_dur and cand_s >= w.start_sec + 0.06:
                                w.start_sec = cand_s
                                w.token_spans = _clamp_token_spans(w.token_spans, w.start_sec, w.end_sec)

                # Trim long low-energy trailing reverb decay (>= 160ms below tail_thresh)
                if (w.end_sec - w.start_sec) >= 0.45:
                    ti0, ti1 = _slice_idx(w.start_sec, w.end_sec)
                    tseg = env_rms[ti0:ti1]
                    t_peak = float(np.max(tseg)) if len(tseg) > 0 else 0.0
                    tail_thresh = max(silence_thresh * 1.15, min(0.038, t_peak * 0.15))
                    min_tail_frames = max(8, int(round(0.16 / max(hop, 1e-4))))
                    last_strong = -1
                    t_consec = 0
                    for fi in range(len(tseg) - 1, -1, -1):
                        if float(tseg[fi]) >= tail_thresh:
                            t_consec += 1
                            if t_consec >= 2:
                                last_strong = fi + 1
                                break
                        else:
                            t_consec = 0
                    if last_strong >= 0 and (len(tseg) - 1 - last_strong) >= min_tail_frames:
                        cand_e = min(w.end_sec, float(env_times[ti0 + last_strong]) + 0.04)
                        if (cand_e - w.start_sec) >= max(0.20, 0.08 * n_syl):
                            w.end_sec = cand_e
                            w.token_spans = _clamp_token_spans(w.token_spans, w.start_sec, w.end_sec)

        # Guard against a single word spanning an entire instrumental gap (active at both edges, silent in middle!)
        if (w.end_sec - w.start_sec) > 3.5:
            si0, si1 = _slice_idx(w.start_sec, w.end_sec)
            g_seg = env_rms[si0:si1]
            g_peak = float(np.max(g_seg)) if len(g_seg) > 0 else 0.0
            gulf_thresh = max(silence_thresh, min(0.045, g_peak * 0.16)) if (w.end_sec - w.start_sec) > 4.0 else silence_thresh
            s_act = g_seg >= gulf_thresh
            gap_frames_req = max(10, int(round(0.65 / max(hop, 1e-4))))
            # Find contiguous active runs inside the word and keep the first meaningful active burst
            # (or the strongest burst if the leading edge was just a tiny tail)
            runs: List[Tuple[int, int, float]] = []
            in_r = False
            rs = 0
            for fi, flg in enumerate(s_act):
                if flg and not in_r:
                    rs = fi
                    in_r = True
                elif not flg and in_r:
                    if fi - rs >= sustain_active_run:
                        runs.append((rs, fi - 1, float(np.sum(env_rms[si0 + rs : si0 + fi]))))
                    in_r = False
            if in_r and len(s_act) - rs >= sustain_active_run:
                runs.append((rs, len(s_act) - 1, float(np.sum(env_rms[si0 + rs : si1]))))
            # Check if there is a big silent gulf (>= 0.65s) between runs
            has_gulf = any((runs[k + 1][0] - runs[k][1]) >= gap_frames_req for k in range(len(runs) - 1))
            if has_gulf and runs:
                # Pick first burst with substantial energy (>= 15% of max burst), else strongest burst
                max_e_run = max(r[2] for r in runs)
                chosen = next((r for r in runs if r[2] >= max_e_run * 0.15), max(runs, key=lambda r: r[2]))
                c_s = max(w.start_sec, float(env_times[si0 + chosen[0]]) - 0.02)
                c_e = min(w.end_sec, c_s + 2.5, float(env_times[si0 + chosen[1]]) + 0.04)
                if c_e > c_s + 0.05:
                    w.start_sec = c_s
                    w.end_sec = c_e
                    w.token_spans = _clamp_token_spans(w.token_spans, c_s, c_e)

    # Pass C: Extend elongated sung final syllables along continuous vocal RMS + voiced F0 sustain
    max_dip_frames = max(3, int(round(0.055 / max(hop, 1e-4))))
    for idx, w in enumerate(words):
        next_start = words[idx + 1].start_sec if idx + 1 < n else audio_end
        open_gap = next_start - w.end_sec
        if open_gap < 0.10:
            continue

        i0, i1 = _slice_idx(w.start_sec, w.end_sec)
        word_peak = float(np.max(env_rms[i0:i1])) if i1 > i0 else 0.0
        if word_peak < silence_thresh * 1.1:
            continue

        sustain_floor = max(silence_thresh * 1.15, word_peak * 0.20)
        end_idx = int(np.searchsorted(env_times, w.end_sec, side="left"))
        end_idx = max(0, min(len(env_rms) - 1, end_idx))
        # Must already be actively singing at w.end_sec (not starting after a silence gap)
        local_end_rms = float(np.max(env_rms[max(0, end_idx - 2) : min(len(env_rms), end_idx + 2)]))
        if local_end_rms < sustain_floor:
            continue

        limit_sec = min(next_start - 0.035, w.end_sec + 3.5, audio_end)
        limit_idx = int(np.searchsorted(env_times, limit_sec, side="right"))
        limit_idx = max(end_idx, min(len(env_rms), limit_idx))

        last_voiced_idx = end_idx
        dip_count = 0
        unvoiced_sec = 0.0
        has_pitch = pitch_times is not None and pitch_midi is not None and len(pitch_times) > 0

        for fi in range(end_idx + 1, limit_idx):
            t_cur = float(env_times[fi])
            is_loud = float(env_rms[fi]) >= sustain_floor
            pitch_ok = True
            if has_pitch:
                pi = int(np.searchsorted(pitch_times, t_cur))
                pi = max(0, min(len(pitch_midi) - 1, pi))
                if np.isnan(pitch_midi[pi]):
                    unvoiced_sec += hop
                    if unvoiced_sec > 0.14:
                        pitch_ok = False
                else:
                    unvoiced_sec = 0.0

            if is_loud and pitch_ok:
                last_voiced_idx = fi
                dip_count = 0
            else:
                dip_count += 1
                if dip_count >= max_dip_frames or not pitch_ok:
                    break

        extended_end = min(limit_sec, float(env_times[last_voiced_idx]) + 0.025)
        if extended_end >= w.end_sec + 0.05:
            w.end_sec = extended_end
            w.token_spans = _clamp_token_spans(w.token_spans, w.start_sec, extended_end, extend_last_to=extended_end)

    # Pass D: Calibrate QA confidence against real vocal energy so loud, locked words
    # (whose Whisper LM prior was low due to slang/poetic words) don't spam false alarms
    for w in words:
        dur = w.end_sec - w.start_sec
        i0, i1 = _slice_idx(w.start_sec, w.end_sec)
        mean_rms = float(np.mean(env_rms[i0:i1])) if i1 > i0 else 0.0
        if mean_rms < silence_thresh * 0.65 or dur < 0.04:
            w.confidence = min(w.confidence, 0.25)
        elif mean_rms >= silence_thresh * 1.5 and 0.06 <= dur <= 3.5 and w.confidence >= 0.20:
            w.confidence = max(w.confidence, min(0.85, 0.48 + 0.45 * w.confidence))

    return words


def assign_syllable_times(
    parts: List[str],
    w_start: float,
    w_end: float,
    token_spans: Optional[List[Tuple[str, float, float]]] = None,
) -> List[Tuple[float, float]]:
    """Map Hungarian syllables to exact [start, end] times using sub-word token spans when available.

    When a singer holds the last syllable (e.g. `le-é-püüüül`), Whisper's sub-word token spans
    (`le`, `ép`, `ül`) carry the true stretched timing of `ül`, which piecewise-linear character
    interpolation transfers directly to the final Hungarian syllable instead of crushing it via
    flat character-count ratios.
    """
    n_parts = len(parts)
    if n_parts == 0:
        return []
    total_dur = max(0.03 * n_parts, w_end - w_start)
    w_end_eff = w_start + total_dur
    if n_parts == 1:
        return [(w_start, w_end_eff)]

    # Use sub-word token spans if we have >= 2 spans with meaningful character coverage
    if token_spans and len(token_spans) >= 2:
        knots_c: List[float] = [0.0]
        knots_t: List[float] = [w_start]
        acc_c = 0.0
        for txt, ts, te in token_spans:
            clean_tok = re.sub(r"[^a-zA-ZáéíóöőõúüűûÁÉÍÓÖŐÕÚÜŰÛ0-9]", "", txt)
            clen = max(1, len(clean_tok))
            acc_c += float(clen)
            t_clamped = max(knots_t[-1], min(w_end_eff, float(te)))
            knots_c.append(acc_c)
            knots_t.append(t_clamped)
        knots_t[-1] = w_end_eff

        if acc_c > 0 and knots_t[-1] > knots_t[0]:
            syl_chars = [max(1, len(re.sub(r"[^a-zA-ZáéíóöőõúüűûÁÉÍÓÖŐÕÚÜŰÛ0-9]", "", p))) for p in parts]
            total_syl_c = float(sum(syl_chars))
            boundaries: List[float] = [w_start]
            c_acc = 0.0
            for sc in syl_chars[:-1]:
                c_acc += float(sc)
                u = (c_acc / total_syl_c) * acc_c
                t_interp = float(np.interp(u, knots_c, knots_t))
                boundaries.append(t_interp)
            boundaries.append(w_end_eff)

            # Enforce minimal syllable duration (~25ms) while keeping monotonic order inside [w_start, w_end_eff]
            min_syl = min(0.028, total_dur / float(n_parts * 2))
            for i in range(1, n_parts):
                lo = boundaries[i - 1] + min_syl
                hi = w_end_eff - min_syl * (n_parts - i)
                boundaries[i] = max(lo, min(hi, boundaries[i]))

            result: List[Tuple[float, float]] = []
            for i in range(n_parts):
                s0 = boundaries[i]
                s1_raw = boundaries[i + 1]
                # Only leave a tiny inter-syllable gap (<= 30ms) so held notes sustain fully!
                gap = min(0.03, (s1_raw - s0) * 0.08) if i < n_parts - 1 else 0.0
                result.append((s0, max(s0 + 0.025, s1_raw - gap)))
            return result

    # Fallback: character-length weighted distribution
    weights = [max(1, len(p)) for p in parts]
    w_sum = float(sum(weights))
    result = []
    cur_t = w_start
    for idx, w_val in enumerate(weights):
        syl_dur = total_dur * (w_val / w_sum)
        gap = min(0.03, syl_dur * 0.08) if idx < n_parts - 1 else 0.0
        s0 = cur_t
        s1 = cur_t + max(0.025, syl_dur - gap)
        result.append((s0, s1))
        cur_t += syl_dur
    return result


# Retain unloaded ctranslate2 Whisper shells on Windows to avoid a known ctranslate2==4.5.0
# CUDA C++ destructor abort (0xC0000409) after `unload_model(to_cpu=False)` frees all VRAM.
_RETAINED_CT2_MODELS: List[object] = []


def _load_faster_whisper_model(
    model_size: str,
    device: str,
    pref_ct: str,
    fb_ct: str,
) -> Tuple[object, str]:
    """Load faster-whisper model (preferring local cache first, enforcing Pascal GTX 1070 precision)."""
    from faster_whisper import WhisperModel

    compute_type = select_whisper_compute_type(pref_ct, fb_ct, device=device)
    for local_only in (True, False):
        try:
            wm = WhisperModel(model_size, device=device, compute_type=compute_type, local_files_only=local_only)
            return wm, compute_type
        except Exception:
            if local_only:
                continue
            wm = WhisperModel(model_size, device=device, compute_type=fb_ct, local_files_only=False)
            return wm, fb_ct
    raise RuntimeError(f"Failed to load WhisperModel '{model_size}'")


_WHISPER_BOILERPLATE_RE = re.compile(
    r"^\s*(?:thank(?:s|\s+you)(?:\s+so\s+much)?\s+for\s+watching|"
    r"(?:please\s+)?(?:like\s+and\s+)?subscribe(?:\s+to\s+.*)?|"
    r"subtitles?\s+by\s+.*|amara\.org|www\.[^\s]+|"
    r"k[öo]sz[öo]n[öo]m\s+a\s+figyelmet|feliratkoz[áa]s|"
    r"music|applause|laughter)\s*[\.\!\?]*\s*$",
    re.IGNORECASE,
)


def _is_whisper_hallucination_segment(text: str) -> bool:
    """Detect classic Whisper silence boilerplate & degenerate repetition loops."""
    stripped = (text or "").strip()
    if not stripped:
        return True
    if _WHISPER_BOILERPLATE_RE.match(stripped):
        return True
    toks = re.findall(r"[a-zA-ZáéíóöőúüűÁÉÍÓÖŐÚÜŰ']+", stripped.lower())
    if len(toks) >= 8:
        uniq_ratio = len(set(toks)) / float(len(toks))
        if uniq_ratio < 0.30:
            return True
    # Detect 4+ consecutive identical short n-grams (e.g. "so tonight, so tonight, so tonight, so tonight")
    if len(toks) >= 8:
        for ngram_n in (1, 2, 3):
            if len(toks) >= ngram_n * 4:
                grams = [tuple(toks[i : i + ngram_n]) for i in range(0, len(toks) - ngram_n + 1, ngram_n)]
                if grams:
                    most_common = max(grams.count(g) for g in set(grams))
                    if most_common >= 4 and (most_common / float(len(grams))) >= 0.65:
                        return True
    return False


def _detect_demucs_vocal_chunks(
    env_times: np.ndarray,
    env_rms: np.ndarray,
    silence_thresh: float,
    duration_sec: float,
    min_silence_gap_sec: float = 2.0,
    pad_sec: float = 0.35,
) -> List[Tuple[float, float]]:
    """Segment Demucs-isolated `vocals.wav` into active singing chunks using RMS energy.

    Unlike Silero spoken-speech VAD (which often deletes slow ballads, soft verses, and
    choir `La la la` outros), Demucs `vocals.wav` already suppresses instruments so a
    gentle RMS envelope reliably skips dead intros/solos while keeping 100% of real singing.
    """
    if len(env_times) < 2 or duration_sec <= 0.5:
        return [(0.0, max(0.5, duration_sec))]

    # Slightly softer threshold than silence_thresh so quiet ballad verses (~0.02 RMS) are never dropped!
    chunk_thresh = max(0.008, min(0.018, silence_thresh * 0.72))
    active = env_rms >= chunk_thresh
    if not np.any(active):
        return [(0.0, duration_sec)]

    raw_spans: List[Tuple[float, float]] = []
    in_span = False
    s_t = 0.0
    for idx, flag in enumerate(active):
        if flag and not in_span:
            s_t = float(env_times[idx])
            in_span = True
        elif not flag and in_span:
            e_t = float(env_times[idx])
            if e_t - s_t >= 0.25:
                raw_spans.append((s_t, e_t))
            in_span = False
    if in_span:
        e_t = duration_sec
        if e_t - s_t >= 0.25:
            raw_spans.append((s_t, e_t))

    if not raw_spans:
        return [(0.0, duration_sec)]

    merged: List[Tuple[float, float]] = [raw_spans[0]]
    for s, e in raw_spans[1:]:
        ps, pe = merged[-1]
        if s - pe < min_silence_gap_sec:
            merged[-1] = (ps, e)
        else:
            merged.append((s, e))

    # Apply comfortable padding around each active chunk without overlapping neighbors
    padded: List[Tuple[float, float]] = []
    for idx, (s, e) in enumerate(merged):
        ps = max(0.0, s - pad_sec)
        pe = min(duration_sec, e + pad_sec)
        if padded and ps < padded[-1][1]:
            mid = 0.5 * (padded[-1][1] + ps)
            padded[-1] = (padded[-1][0], mid)
            ps = mid
        padded.append((ps, pe))
    return padded


def filter_vocal_bleed_chunks(
    vocal_chunks: List[Tuple[float, float]],
    env_times: np.ndarray,
    env_rms: np.ndarray,
    silence_thresh: float,
    other_rms: Optional[np.ndarray] = None,
) -> List[Tuple[float, float]]:
    """Reject quiet Demucs instrumental/synth-bleed islands before Pass 1 Whisper ASR.

    On synth/orchestral tracks (e.g. Tame Impala string swells), Demucs leaves faint 0.015-0.025 RMS
    bleed in `vocals.wav` while `other.wav` is 5-12x louder (`voc/oth = 0.08..0.21`). Rejecting those
    bleed islands prevents Whisper hallucinations from hijacking lyrics in Needleman-Wunsch DP,
    while preserving genuine quiet verses (where `other.wav` is also quiet so `voc/oth` stays high).
    """
    if not vocal_chunks or len(env_times) < 2:
        return vocal_chunks
    nonzero_env = env_rms[env_rms > 1e-4]
    global_p95 = float(np.percentile(nonzero_env, 95)) if len(nonzero_env) else 0.05

    filtered: List[Tuple[float, float]] = []
    for ch_s, ch_e in vocal_chunks:
        ci0 = max(0, int(np.searchsorted(env_times, ch_s, side="left")))
        ci1 = min(len(env_rms), max(ci0 + 1, int(np.searchsorted(env_times, ch_e, side="right"))))
        seg_r = env_rms[ci0:ci1]
        c_peak = float(np.max(seg_r)) if len(seg_r) else 0.0
        c_mean = float(np.mean(seg_r)) if len(seg_r) else 0.0

        # 1. Pure low-energy bleed island check
        if c_peak < max(silence_thresh * 3.0, global_p95 * 0.40) and c_mean < silence_thresh * 1.65:
            continue

        # 2. Demucs vocal-to-other bleed ratio check (kills string/synth swell hallucinations!)
        if other_rms is not None and len(other_rms) > ci0:
            oth_seg = other_rms[ci0 : min(len(other_rms), ci1)]
            oth_mean = float(np.mean(oth_seg)) if len(oth_seg) else 0.0
            voc_to_oth = c_mean / max(oth_mean, 1e-4)
            if c_mean < max(silence_thresh * 2.4, global_p95 * 0.28) and voc_to_oth < 0.38:
                continue

        filtered.append((ch_s, ch_e))

    return filtered or vocal_chunks


def _split_vocal_chunk_at_valleys(
    ch_s: float,
    ch_e: float,
    env_times: np.ndarray,
    env_rms: np.ndarray,
    max_sub_sec: float = 24.0,
    min_sub_sec: float = 12.0,
) -> List[Tuple[float, float]]:
    """Split long vocal chunks (> 25s) at local RMS valleys so Whisper never hits 30s window dropout."""
    if (ch_e - ch_s) <= max_sub_sec + 1.5 or len(env_times) < 4:
        return [(ch_s, ch_e)]

    out: List[Tuple[float, float]] = []
    cur = ch_s
    while (ch_e - cur) > max_sub_sec + 1.5:
        lo_t = cur + min_sub_sec
        hi_t = min(ch_e - 4.0, cur + max_sub_sec)
        if hi_t <= lo_t + 0.5:
            break
        i0 = max(0, int(np.searchsorted(env_times, lo_t, side="left")))
        i1 = min(len(env_rms), max(i0 + 1, int(np.searchsorted(env_times, hi_t, side="right"))))
        seg = env_rms[i0:i1]
        if len(seg) >= 5:
            # Smooth over ~250ms to find true breath/inter-line valley rather than a 10ms dip
            k = min(len(seg), 25)
            sm = np.convolve(seg, np.ones(k, dtype=np.float64) / float(k), mode="same")
            split_idx = i0 + int(np.argmin(sm))
            split_t = float(env_times[min(len(env_times) - 1, split_idx)])
        else:
            split_t = 0.5 * (lo_t + hi_t)
        out.append((cur, split_t))
        cur = split_t
    if ch_e - cur >= 0.4:
        out.append((cur, ch_e))
    return out


def _score_aligned_words_quality(
    words: Sequence[TimedWord],
    env_times: np.ndarray,
    env_rms: np.ndarray,
    silence_thresh: float,
    language: str = "en",
) -> Tuple[float, Dict[str, float]]:
    """Compute rigorous quality score for a Whisper DTW aligned word sequence.

    Combines Whisper cross-attention token probabilities, crushed-word penalty,
    acoustic vocal RMS coverage, and edge-stretch penalty.
    """
    if not words:
        return -1.0, {"mean_prob": 0.0, "med_prob": 0.0, "crushed_ratio": 1.0, "rms_cov": 0.0, "stretch_ratio": 0.0}

    probs = [float(w.confidence) for w in words]
    mean_p = float(np.mean(probs))
    med_p = float(np.median(probs))
    crushed = 0
    stretched = 0
    act_sec = 0.0
    tot_sec = 0.0
    for w in words:
        d = max(0.0, w.end_sec - w.start_sec)
        n_syl = max(1, len(syllabify_word(w.text, language=language)))
        if d < max(0.035, 0.024 * n_syl):
            crushed += 1
        i0 = max(0, int(np.searchsorted(env_times, w.start_sec, side="left")))
        i1 = min(len(env_rms), max(i0 + 1, int(np.searchsorted(env_times, max(w.start_sec + 0.02, w.end_sec), side="right"))))
        seg = env_rms[i0:i1]
        af = float(np.mean(seg >= silence_thresh)) if len(seg) else 0.0
        tot_sec += max(0.02, d)
        act_sec += max(0.02, d) * af
        if d > 2.0 and af < 0.65:
            stretched += 1

    n_w = float(len(words))
    crushed_ratio = crushed / n_w
    stretch_ratio = stretched / n_w
    rms_cov = act_sec / max(tot_sec, 1e-4)

    score = mean_p + 0.35 * med_p - 0.65 * crushed_ratio + 0.20 * rms_cov - 0.35 * stretch_ratio
    return score, {
        "mean_prob": round(mean_p, 3),
        "med_prob": round(med_p, 3),
        "crushed_ratio": round(crushed_ratio, 3),
        "rms_cov": round(rms_cov, 3),
        "stretch_ratio": round(stretch_ratio, 3),
    }


def _group_words_into_stanzas_for_healing(
    block_words: List[Dict[str, object]],
    max_words_per_group: int = 36,
    max_lines_per_group: int = 7,
) -> List[List[Dict[str, object]]]:
    """Partition a drifted run of lyric words into clean stanza/chorus groups at line & repeat boundaries."""
    if not block_words:
        return []
    # 1. Group into original lyric lines
    lines: List[List[Dict[str, object]]] = []
    for w in block_words:
        li = int(w.get("line_index", 0))
        if not lines or int(lines[-1][0].get("line_index", -999)) != li:
            lines.append([w])
        else:
            lines[-1].append(w)

    # 2. Group lines into stanza/chorus units: ALWAYS start a new group when a line text repeats
    #    an earlier line in the current group (cleanly splits repeating choruses/vocoder stanzas!)
    #    or when section changes or max_words/max_lines is reached.
    groups: List[List[Dict[str, object]]] = []
    cur_grp: List[Dict[str, object]] = []
    cur_line_norms: set[str] = set()
    cur_line_cnt = 0
    cur_sec = ""

    for ln_words in lines:
        ln_norm = " ".join(_norm_char_stream(str(x.get("text", ""))) for x in ln_words).strip()
        ln_sec = str(ln_words[0].get("section", ""))
        is_repeat_start = bool(ln_norm and len(ln_norm) >= 8 and ln_norm in cur_line_norms and cur_line_cnt >= 2)
        would_overflow = (len(cur_grp) + len(ln_words) > max_words_per_group) or (cur_line_cnt >= max_lines_per_group)
        sec_changed = bool(cur_grp and cur_sec and ln_sec != cur_sec)
        if cur_grp and (is_repeat_start or would_overflow or sec_changed):
            groups.append(cur_grp)
            cur_grp = []
            cur_line_norms = set()
            cur_line_cnt = 0
        cur_grp.extend(ln_words)
        if ln_norm:
            cur_line_norms.add(ln_norm)
        cur_line_cnt += 1
        cur_sec = ln_sec
    if cur_grp:
        groups.append(cur_grp)
    return groups


def _heal_misaligned_vocal_blocks(
    wm: object,
    tokenizer: object,
    audio_16k: np.ndarray,
    coarse_blocks: List[Dict[str, object]],
    aligned_per_block: List[List[TimedWord]],
    vocal_chunks: List[Tuple[float, float]],
    env_times: np.ndarray,
    env_rms: np.ndarray,
    silence_thresh: float,
    language: str = "en",
) -> Tuple[List[List[TimedWord]], List[Dict[str, object]]]:
    """Self-healing Whisper Cross-Attention Sliding-Window Re-Aligner for drifted/low-confidence runs.

    Whenever a block or contiguous tail of blocks shows low Whisper alignment probability,
    crushed words (<38ms), low ASR match ratio, or silent placement, re-localizes its stanza
    groups sequentially inside the enclosing vocal chunk using Whisper cross-attention likelihood
    scoring. Monotonic guarantee: only replaces original alignment when quality strictly improves.
    """
    n_blk = len(coarse_blocks)
    if n_blk == 0 or len(aligned_per_block) != n_blk:
        return aligned_per_block, []

    qa_notes: List[Dict[str, object]] = []
    healed = [list(b) for b in aligned_per_block]

    # 1. Score every block and identify suspect blocks
    block_scores: List[float] = []
    block_suspect: List[bool] = []
    for bi in range(n_blk):
        tw = healed[bi]
        blk = coarse_blocks[bi]
        bw = blk.get("words") or []
        sc, metrics = _score_aligned_words_quality(tw, env_times, env_rms, silence_thresh, language=language)
        block_scores.append(sc)
        match_ratio = float(blk.get("matched_count", 0)) / float(max(1, len(bw)))
        is_bad = (
            metrics["mean_prob"] < 0.22
            or metrics["crushed_ratio"] > 0.14
            or metrics["rms_cov"] < 0.55
            or (match_ratio < 0.30 and metrics["mean_prob"] < 0.40)
        )
        block_suspect.append(is_bad)

    if not any(block_suspect):
        return healed, qa_notes

    def _enclosing_chunk(t_mid: float) -> Tuple[float, float]:
        for cs, ce in vocal_chunks:
            if cs - 1.5 <= t_mid <= ce + 1.5:
                return cs, ce
        if vocal_chunks:
            return min(vocal_chunks, key=lambda c: min(abs(t_mid - c[0]), abs(t_mid - c[1])))
        return 0.0, len(audio_16k) / 16000.0

    # 2. Group contiguous suspect blocks inside the same vocal chunk into repair runs
    bi = 0
    while bi < n_blk:
        if not block_suspect[bi]:
            bi += 1
            continue
        run_start = bi
        mid0 = 0.5 * (float(coarse_blocks[bi]["start"]) + float(coarse_blocks[bi]["end"]))
        ch_s, ch_e = _enclosing_chunk(mid0)
        bi += 1
        while bi < n_blk and block_suspect[bi]:
            mid_i = 0.5 * (float(coarse_blocks[bi]["start"]) + float(coarse_blocks[bi]["end"]))
            cs_i, ce_i = _enclosing_chunk(mid_i)
            if abs(cs_i - ch_s) > 1.0 or abs(ce_i - ch_e) > 1.0:
                break
            bi += 1
        run_end = bi  # exclusive

        # Compute strict non-overlapping bounds inside [ch_s, ch_e]
        bound_s = ch_s
        if run_start > 0 and healed[run_start - 1]:
            prev_e = healed[run_start - 1][-1].end_sec
            if prev_e > ch_s - 0.5 and prev_e < ch_e - 2.0:
                bound_s = max(ch_s, prev_e - 0.15)
        bound_e = ch_e
        if run_end < n_blk and healed[run_end]:
            next_s = healed[run_end][0].start_sec
            if next_s > bound_s + 2.0 and next_s < ch_e + 0.5:
                bound_e = min(ch_e, next_s + 0.15)

        if (bound_e - bound_s) < 2.0:
            continue

        orig_words: List[TimedWord] = [w for k in range(run_start, run_end) for w in healed[k]]
        orig_score, orig_m = _score_aligned_words_quality(orig_words, env_times, env_rms, silence_thresh, language=language)

        run_word_specs: List[Dict[str, object]] = []
        for k in range(run_start, run_end):
            run_word_specs.extend(list(coarse_blocks[k].get("words") or []))
        if not run_word_specs:
            continue

        stanza_groups = _group_words_into_stanzas_for_healing(run_word_specs)
        group_syls = [
            sum(max(1, len(syllabify_word(str(w.get("text", "")), language=language))) for w in grp)
            for grp in stanza_groups
        ]

        # 3. Progressive sequential sliding-window DTW search across [bound_s, bound_e]
        repaired_words: List[TimedWord] = []
        cursor = bound_s
        for gi, grp in enumerate(stanza_groups):
            rem_syls = max(1, sum(group_syls[gi:]))
            rem_span = max(1.5, bound_e - cursor)
            exp_dur = max(2.0, min(26.5, rem_span * (group_syls[gi] / float(rem_syls))))
            min_tail_reserve = 0.0 if gi == len(stanza_groups) - 1 else max(2.0, (rem_span - exp_dur) * 0.55)

            # Candidate start offsets: search +/- 2.5s around cursor (wider on first group)
            offsets = [-1.5, -0.5, 0.0, 0.8, 1.6, 2.5, 3.5] if gi == 0 else [-1.2, -0.4, 0.0, 0.6, 1.4, 2.2]
            best_tw: Optional[List[TimedWord]] = None
            best_sc = -99.0

            for off in offsets:
                cand_s = max(bound_s, cursor + off)
                if gi > 0 and repaired_words:
                    cand_s = max(repaired_words[-1].end_sec - 0.15, cand_s)
                max_cand_e = min(bound_e - min_tail_reserve + 2.5, bound_e)
                cand_e = min(max_cand_e, cand_s + min(27.5, exp_dur + 2.8))
                if gi == len(stanza_groups) - 1:
                    cand_e = min(bound_e, max(cand_e, bound_e))
                if (cand_e - cand_s) < max(1.2, 0.08 * len(grp)):
                    continue
                if (cand_e - cand_s) > 29.0:
                    cand_e = cand_s + 28.8

                tw_cand = _force_align_block_with_whisper(wm, tokenizer, audio_16k, cand_s, cand_e, grp)
                if not tw_cand:
                    continue
                sc_cand, _ = _score_aligned_words_quality(tw_cand, env_times, env_rms, silence_thresh, language=language)
                # Tiny tie-breaker favoring tighter progression near cursor
                sc_eff = sc_cand - 0.008 * abs(off)
                if sc_eff > best_sc:
                    best_sc = sc_eff
                    best_tw = tw_cand

            if best_tw:
                repaired_words.extend(best_tw)
                # Advance cursor cleanly to the last word's actual end (capped safely below bound_e)
                last_end = best_tw[-1].end_sec
                # If last word got stretched artificially to window end in silence, trim back to active RMS
                li0 = max(0, int(np.searchsorted(env_times, best_tw[-1].start_sec, side="left")))
                li1 = min(len(env_rms), max(li0 + 1, int(np.searchsorted(env_times, last_end, side="right"))))
                lseg = env_rms[li0:li1]
                act_idx = np.where(lseg >= silence_thresh)[0]
                if len(act_idx) >= 2:
                    last_end = min(last_end, float(env_times[li0 + int(act_idx[-1])]) + 0.05)
                cursor = max(cursor + 0.5, min(bound_e - 1.0, last_end))

        if len(repaired_words) == len(orig_words):
            rep_score, rep_m = _score_aligned_words_quality(repaired_words, env_times, env_rms, silence_thresh, language=language)
            if rep_score > orig_score + 0.03:
                # Write repaired words back into block slots cleanly
                pos = 0
                for k in range(run_start, run_end):
                    cnt = len(healed[k])
                    healed[k] = repaired_words[pos : pos + cnt]
                    pos += cnt
                qa_notes.append(
                    {
                        "severity": "info",
                        "code": "vocal_self_healed",
                        "timestamp_sec": round(repaired_words[0].start_sec, 2),
                        "timestamp_mmss": format_mmss(repaired_words[0].start_sec),
                        "track": "PART VOCALS",
                        "message": (
                            f"Self-healing DTW re-aligned {len(repaired_words)} words "
                            f"({format_mmss(repaired_words[0].start_sec)}–{format_mmss(repaired_words[-1].end_sec)}): "
                            f"prob {orig_m['mean_prob']:.2f}->{rep_m['mean_prob']:.2f}, "
                            f"crushed {orig_m['crushed_ratio']:.0%}->{rep_m['crushed_ratio']:.0%}."
                        ),
                    }
                )

    return healed, qa_notes


# Below this average probability the language heard in the recording is called uncertain
MIN_LANGUAGE_PROBABILITY = 0.4


def detect_sung_language(wm: object, audio_16k: np.ndarray, vocal_chunks: List[Tuple[float, float]]) -> Tuple[str, float]:
    """Language of the singing and its probability, averaged over up to six 30 s stretches of the song.

    One stretch is not enough: an intro shout or a borrowed chorus can be in another language.
    """
    window = 30 * 16000
    parts = [audio_16k[max(0, int(s * 16000)) : int(e * 16000)] for s, e in vocal_chunks]
    parts = [p for p in parts if len(p) >= 4000]
    sung = np.concatenate(parts) if parts else audio_16k
    if len(sung) < 1600:
        return "en", 0.0
    # A short remainder says little, unless it is all there is
    starts = [i for i in range(0, len(sung), window) if i == 0 or len(sung) - i >= window // 3]
    if len(starts) > 6:
        starts = [starts[k] for k in np.linspace(0, len(starts) - 1, 6).round().astype(int)]
    total: Dict[str, float] = {}
    for i in starts:
        _, _, ranked = wm.detect_language(sung[i : i + window], vad_filter=False)
        for code, prob in ranked:
            total[code] = total.get(code, 0.0) + float(prob) / len(starts)
    best = max(total, key=lambda code: total[code])
    return best, total[best]


def _align_with_whisperx(
    vocals_wav: Path,
    blueprint: SongBlueprint,
    y: np.ndarray,
    sr: int,
    cfg: Dict[str, object],
) -> Tuple[List[TimedWord], str, List[Dict[str, object]], str, List[Tuple[str, float, float]]]:
    """Run Singing-Voice Whisper Cross-Attention Alignment (`faster-whisper` + `ctranslate2.Whisper.align`).

    Architecture:
    1. Language resolution: respects per-song `meta.yaml` language -> `config.yaml` -> lyrics language
       detection -> Whisper vocal-audio auto-detection (`auto`).
    2. Pass 1: `faster-whisper` (`int8`, Demucs Vocal-RMS active chunks, `word_timestamps=True`) discovers
       true singing timestamps across intros, verses, choruses, and solos.
    3. Pass 2 (when `lyrics.txt` is present): Global Needleman-Wunsch Word DP locks official lyrics 1-to-1
       to ASR timestamps, forming natural pause-separated blocks (<= 27.5s).
    4. Pass 3: Whisper's native Cross-Attention DTW Forced Aligner (`ctranslate2.models.Whisper.align`)
       aligns every official word AND its sub-word BPE tokens directly onto the singing spectrogram.

    Enforces Pascal GTX 1070 safe compute_type (`int8` / `float32`, never `float16`)
    and releases GPU VRAM immediately after alignment.
    """
    import torch
    from faster_whisper.tokenizer import Tokenizer

    voc_cfg = cfg.get("vocals", {})
    req_lang = resolve_song_vocal_language(blueprint, cfg, allow_auto=True)
    model_size = str(voc_cfg.get("whisperx_model", "medium"))
    pref_ct = str(voc_cfg.get("compute_type", "int8"))
    fb_ct = str(voc_cfg.get("compute_type_fallback", "float32"))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    audio_16k = _resample_to_16k(y, sr)
    duration_sec = float(len(y)) / float(sr) if sr else 0.0
    env_times, env_rms, silence_thresh = compute_vocal_envelope(y, sr, hop_sec=0.01)
    qa_warnings: List[Dict[str, object]] = []

    def _word_peak_rms(t0: float, t1: float) -> float:
        if len(env_times) < 2:
            return 0.1
        i0 = max(0, int(np.searchsorted(env_times, t0, side="left")))
        i1 = min(len(env_rms), max(i0 + 1, int(np.searchsorted(env_times, t1, side="right"))))
        return float(np.max(env_rms[i0:i1])) if i1 > i0 else 0.0

    wm = None
    try:
        # A fixed seed makes a pass repeatable; other passes listen with another seed and beam width
        align_pass = int(voc_cfg.get("align_pass", 0))
        import ctranslate2

        ctranslate2.set_random_seed(1000 + align_pass)
        beam_size = (2, 5, 3)[align_pass % 3]
        wm, compute_type = _load_faster_whisper_model(model_size, device, pref_ct, fb_ct)

        vocal_chunks = _detect_demucs_vocal_chunks(env_times, env_rms, silence_thresh, duration_sec)

        # Load companion `other.wav` RMS (when present) to reject Demucs synth/string-swell bleed islands!
        other_rms: Optional[np.ndarray] = None
        other_wav = vocals_wav.parent / "other.wav"
        if other_wav.is_file():
            try:
                y_o2d, sr_o = sf.read(str(other_wav), dtype="float32", always_2d=True)
                y_om = np.mean(y_o2d, axis=1).astype(np.float32)
                _, other_rms, _ = compute_vocal_envelope(y_om, sr_o, hop_sec=0.01)
            except Exception:
                other_rms = None

        nonzero_env = env_rms[env_rms > 1e-4]
        global_p95 = float(np.percentile(nonzero_env, 95)) if len(nonzero_env) else 0.05
        vocal_chunks = filter_vocal_bleed_chunks(
            vocal_chunks, env_times, env_rms, silence_thresh, other_rms=other_rms
        )

        active_vocal_bounds = (vocal_chunks[0][0], vocal_chunks[-1][1]) if vocal_chunks else (0.0, duration_sec)

        if req_lang == "auto":
            lang, lang_prob = detect_sung_language(wm, audio_16k, vocal_chunks)
            print(f"[03_chart_vocals] Auto-detected vocal language from audio: '{lang}' ({lang_prob:.0%})")
            if lang_prob < MIN_LANGUAGE_PROBABILITY:
                qa_warnings.append(
                    {
                        "severity": "warning",
                        "code": "vocal_language_uncertain",
                        "timestamp_sec": 0.0,
                        "timestamp_mmss": "00:00",
                        "track": "PART VOCALS",
                        "message": (
                            f"The language of the singing is unknown; {LANGUAGES.get(lang, lang)} was only the best guess "
                            f"({lang_prob:.0%}). Choose the language in the song editor."
                        ),
                    }
                )
        else:
            lang = req_lang

        tokenizer = Tokenizer(wm.hf_tokenizer, wm.model.is_multilingual, task="transcribe", language=lang)

        # Pass 1: Demucs Vocal-RMS active-chunk transcription (split into <=24s valley-aligned sub-chunks
        # so Whisper NEVER hits its 30s window dropout/repetition bug on 60s continuous vocal sections!)
        asr_segments: List[Dict[str, object]] = []
        asr_words: List[Tuple[str, float, float]] = []
        asr_timed_words: List[TimedWord] = []

        seg_counter = 0
        for raw_ch_s, raw_ch_e in vocal_chunks:
            sub_chunks = _split_vocal_chunk_at_valleys(raw_ch_s, raw_ch_e, env_times, env_rms, max_sub_sec=24.0)
            for ch_s, ch_e in sub_chunks:
                i0 = max(0, int(round(ch_s * 16000)))
                i1 = min(len(audio_16k), int(round(ch_e * 16000)))
                if i1 - i0 < 4000:
                    continue
                ci0 = max(0, int(np.searchsorted(env_times, ch_s, side="left")))
                ci1 = min(len(env_rms), max(ci0 + 1, int(np.searchsorted(env_times, ch_e, side="right"))))
                chunk_mean_rms = float(np.mean(env_rms[ci0:ci1])) if ci1 > ci0 else 0.0
                # On clearly loud singing chunks (including vocoded/reverbed choruses), relax no_speech_threshold
                # so Whisper never silently skips a 20s vocoded verse!
                nsp_thresh = 0.92 if chunk_mean_rms >= max(silence_thresh * 2.5, global_p95 * 0.30) else 0.75
                chunk_audio = audio_16k[i0:i1]
                seg_iter, _ = wm.transcribe(
                    chunk_audio,
                    language=lang,
                    beam_size=beam_size,
                    temperature=(0.0, 0.2, 0.4),
                    word_timestamps=True,
                    vad_filter=False,
                    condition_on_previous_text=False,
                    compression_ratio_threshold=2.4,
                    no_speech_threshold=nsp_thresh,
                )
                for seg in seg_iter:
                    stxt = str(seg.text or "").strip()
                    if not stxt or _is_whisper_hallucination_segment(stxt):
                        continue
                    abs_s = ch_s + float(seg.start)
                    abs_e = min(duration_sec, ch_s + float(seg.end))
                    asr_segments.append({"text": stxt, "start": abs_s, "end": abs_e})
                    if seg.words:
                        for w in seg.words:
                            raw_w = str(w.word or "").strip()
                            clean_w = raw_w.strip("#").strip(",.;:!?\"„“”()–—…")
                            if not clean_w:
                                continue
                            ws = ch_s + float(w.start)
                            we = min(duration_sec, max(ws + 0.05, ch_s + float(w.end)))
                            if (we - ws) > 4.0:
                                ws = max(ws, we - 2.0)
                            # Filter out silent intro/solo Whisper hallucinations before NW anchoring!
                            if _word_peak_rms(ws, we) < silence_thresh * 0.65:
                                continue
                            prob = float(getattr(w, "probability", 0.7))
                            asr_words.append((clean_w, ws, we))
                            asr_timed_words.append(
                                TimedWord(
                                    text=clean_w,
                                    start_sec=ws,
                                    end_sec=we,
                                    is_talkie=False,
                                    confidence=prob,
                                    line_index=seg_counter,
                                    section="verse_1",
                                )
                            )
                    seg_counter += 1

        # Case A: No lyrics.txt -> use Whisper cross-attention ASR words directly!
        if not blueprint.lyric_lines:
            if not asr_timed_words:
                raise RuntimeError("Whisper ASR produced no speech words.")
            mode_tag = f"whisper_dtw_asr:{model_size}:{lang}:{compute_type}:{device}"
            return asr_timed_words, mode_tag, qa_warnings, lang, asr_words

        # Case B: Official lyrics.txt present -> NW anchoring + Audio-First Reconciliation + Whisper DTW!
        coarse_blocks: List[Dict[str, object]] = []
        if asr_words:
            coarse_blocks, _ = anchor_lyrics_to_asr_words(
                blueprint.lyric_lines,
                asr_words,
                duration_sec=duration_sec,
                asr_segments=asr_segments,
                active_vocal_bounds=active_vocal_bounds,
                env_times=env_times,
                env_rms=env_rms,
                silence_thresh=silence_thresh,
                vocal_chunks=vocal_chunks,
            )
            if coarse_blocks:
                coarse_blocks, recon_notes = reconcile_uncovered_audio_with_lyrics(
                    coarse_blocks,
                    blueprint.lyric_lines,
                    asr_timed_words,
                    env_times,
                    env_rms,
                    silence_thresh,
                    duration_sec=duration_sec,
                )
                qa_warnings.extend(recon_notes)

        if coarse_blocks:
            mode_tag = f"whisper_dtw_forced_align:{model_size}:{lang}:{compute_type}:{device}"
        else:
            # Energy-window seeding fallback (e.g. synthetic sine wave where ASR finds no words)
            fallback_words = _build_energy_fallback_words(blueprint, y, sr, language=lang)
            by_line: Dict[int, List[TimedWord]] = {}
            for tw in fallback_words:
                by_line.setdefault(tw.line_index, []).append(tw)
            for ln in blueprint.lyric_lines:
                lwords = by_line.get(ln.index)
                if not lwords:
                    continue
                seg_start = lwords[0].start_sec
                seg_end = max(seg_start + 0.4, lwords[-1].end_sec)
                coarse_blocks.append(
                    {
                        "text": " ".join(w.text for w in lwords),
                        "start": seg_start,
                        "end": seg_end,
                        "words": [
                            {
                                "text": w.text,
                                "is_talkie": w.is_talkie,
                                "line_index": w.line_index,
                                "section": w.section,
                                "anchor_start": w.start_sec,
                                "anchor_end": w.end_sec,
                            }
                            for w in lwords
                        ],
                    }
                )
            mode_tag = f"whisper_dtw_energy_seeded:{model_size}:{lang}:{compute_type}:{device}"

        if not coarse_blocks:
            raise RuntimeError("No lyric blocks available for Whisper DTW forced alignment.")

        aligned_per_block: List[List[TimedWord]] = []
        valid_blocks: List[Dict[str, object]] = []
        for bi, blk in enumerate(coarse_blocks):
            bs = float(blk["start"])
            be = float(blk["end"])
            bwords = blk.get("words") or []
            if not bwords:
                continue
            # Snap window outward to enclosing vocal burst so opening/closing syllables are never clipped!
            prev_end = float(coarse_blocks[bi - 1]["end"]) if bi > 0 else 0.0
            next_start = float(coarse_blocks[bi + 1]["start"]) if bi + 1 < len(coarse_blocks) else duration_sec
            win_s = max(prev_end, bs - 0.15)
            win_e = min(next_start, be + 0.20, duration_sec)
            win_s, win_e = _snap_window_to_vocal_burst(
                win_s,
                win_e,
                prev_end=prev_end,
                next_start=next_start,
                env_times=env_times,
                env_rms=env_rms,
                silence_thresh=silence_thresh,
            )
            aligned_blk = _force_align_block_with_whisper(wm, tokenizer, audio_16k, win_s, win_e, bwords)
            valid_blocks.append(blk)
            aligned_per_block.append(aligned_blk)

        # Pass 4: Self-Healing Whisper Cross-Attention Sliding-Window Re-Aligner!
        # Automatically catches & fixes drifted, crushed, or low-confidence stanzas/endings.
        if valid_blocks and aligned_per_block:
            aligned_per_block, heal_notes = _heal_misaligned_vocal_blocks(
                wm=wm,
                tokenizer=tokenizer,
                audio_16k=audio_16k,
                coarse_blocks=valid_blocks,
                aligned_per_block=aligned_per_block,
                vocal_chunks=vocal_chunks,
                env_times=env_times,
                env_rms=env_rms,
                silence_thresh=silence_thresh,
                language=lang,
            )
            qa_warnings.extend(heal_notes)

        timed_words: List[TimedWord] = [w for blk_tw in aligned_per_block for w in blk_tw]
        if not timed_words:
            raise RuntimeError("Whisper cross-attention DTW alignment produced 0 words.")

        # Pass 5: repeated lines must sit where the recording itself repeats. Catches wrong placements
        # on vocoded/buried vocals, where Whisper probabilities are too low to tell right from wrong.
        def _align_window(line: List[TimedWord], t0: float, t1: float) -> List[TimedWord]:
            specs = [{"text": w.text, "line_index": w.line_index, "section": w.section} for w in line]
            return _force_align_block_with_whisper(wm, tokenizer, audio_16k, t0, t1, specs, depth=3)

        timed_words, repeat_changes = repair_repeated_lines(timed_words, RepeatFeatures(y, sr), align=_align_window)
        for ch in repeat_changes:
            if ch["kind"] == "moved":
                msg = f"Moved '{ch['text']}' by {ch['shift_sec']:+.2f}s to match its repeat in the recording"
            else:
                msg = f"Added '{ch['text']}': sung here but missing from lyrics.txt"
            qa_warnings.append(
                {
                    "severity": "info",
                    "code": f"vocal_repeat_{ch['kind']}",
                    "timestamp_sec": round(ch["time_sec"], 2),
                    "timestamp_mmss": format_mmss(ch["time_sec"]),
                    "track": "PART VOCALS",
                    "message": f"{msg} (audio similarity {ch['similarity']:.2f}).",
                }
            )

        return timed_words, mode_tag, qa_warnings, lang, asr_words
    finally:
        if wm is not None:
            try:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                if hasattr(wm, "model") and hasattr(wm.model, "unload_model"):
                    wm.model.unload_model(to_cpu=False)
            except Exception:
                pass
            if os.name == "nt":
                _RETAINED_CT2_MODELS.append(wm)
            del wm
        cleanup_gpu()


def extract_pitch_contour(
    y: np.ndarray,
    sr: int,
    hop_length: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract drum-bleed-resistant vocal MIDI pitch contour (NaN where unvoiced) via HPSS + bandpass + pYIN.

    1. Harmonic-percussive separation (`librosa.effects.harmonic`) strips snare/kick/cymbal bleed.
    2. Vocal bandpass (`95..950 Hz`) removes kick thumps and cymbal hiss before pitch tracking.
    3. `voiced_probs >= 0.25` confidence gating + 5-frame median smoothing eliminates ambient spikes.
    """
    from scipy import signal

    y_clean = np.asarray(y, dtype=np.float32)
    if len(y_clean) >= 4096:
        try:
            y_clean = librosa.effects.harmonic(y_clean, margin=2.0).astype(np.float32)
        except Exception:
            pass
        try:
            nyq = 0.5 * float(sr)
            sos = signal.butter(4, [95.0 / nyq, min(0.95, 950.0 / nyq)], btype="band", output="sos")
            y_clean = signal.sosfiltfilt(sos, y_clean).astype(np.float32)
        except Exception:
            pass

    f0, voiced_flag, voiced_probs = librosa.pyin(
        y_clean,
        fmin=95.0,
        fmax=950.0,
        sr=sr,
        frame_length=2048,
        hop_length=hop_length,
    )
    times = librosa.times_like(f0, sr=sr, hop_length=hop_length)
    midi_contour = np.full_like(f0, np.nan, dtype=np.float64)
    prob_ok = (voiced_probs >= 0.25) if voiced_probs is not None else np.ones_like(f0, dtype=bool)
    valid = (~np.isnan(f0)) & (f0 > 0) & prob_ok
    if np.any(valid):
        midi_contour[valid] = librosa.hz_to_midi(f0[valid])
        # 5-frame median smooth over valid voiced frames to crush 1-2 frame drum/ambience spikes
        smoothed = midi_contour.copy()
        n_f = len(midi_contour)
        for fi in range(n_f):
            if np.isnan(midi_contour[fi]):
                continue
            win = midi_contour[max(0, fi - 2) : min(n_f, fi + 3)]
            win_v = win[~np.isnan(win)]
            if len(win_v) >= 2:
                smoothed[fi] = float(np.median(win_v))
        midi_contour = smoothed
    return times, midi_contour


def build_part_vocals_track(
    timed_words: List[TimedWord],
    pitch_times: np.ndarray,
    pitch_midi: np.ndarray,
    grid: TempoGrid,
    cfg: Dict[str, object],
    language: str = "hu",
    env_times: Optional[np.ndarray] = None,
    env_rms: Optional[np.ndarray] = None,
) -> Tuple[mido.MidiTrack, Dict[str, object]]:
    """Build GHWT/RB-compliant `PART VOCALS` MIDI track with lyrics, `+` slides, and Note 105 phrases."""
    voc_cfg = cfg.get("vocals", {})
    sanitize = bool(voc_cfg.get("sanitize_hungarian_fonts", True))
    min_pitch = int(voc_cfg.get("midi_min_pitch", 36))
    max_pitch = int(voc_cfg.get("midi_max_pitch", 84))
    phrase_gap = float(voc_cfg.get("phrase_gap_seconds", 1.5))
    max_phrase_sec = float(voc_cfg.get("max_phrase_seconds", 5.5))
    slide_thresh = float(voc_cfg.get("pitch_slide_semitones", 3.0))
    min_slide_dur = float(voc_cfg.get("min_slide_duration_seconds", 0.36))
    low_conf_thresh = float(voc_cfg.get("low_confidence_threshold", 0.55))

    qa_findings: List[Dict[str, object]] = []
    vocal_notes: List[VocalNoteEvent] = []
    last_valid_pitch = 60.0

    # Preserve exact lexical order of words (never re-sort syllables across words!)
    # and ensure every word ends cleanly before the next word begins so fast vocals never scramble.
    ordered_words = list(timed_words)

    for w_idx, w in enumerate(ordered_words):
        if w.confidence < low_conf_thresh:
            qa_findings.append(
                {
                    "severity": "warning",
                    "code": "low_confidence_vocal",
                    "timestamp_sec": round(w.start_sec, 2),
                    "timestamp_mmss": format_mmss(w.start_sec),
                    "track": "PART VOCALS",
                    "message": f"Low alignment confidence ({w.confidence:.2f}) near word '{sanitize_ghwt_text(w.text, sanitize)}'.",
                }
            )

        parts = syllabify_word(w.text, language=language)
        if not parts:
            continue

        # Enforce strictly non-overlapping word boundary against the next word
        w_start = w.start_sec
        if vocal_notes and w_start < vocal_notes[-1].end_sec:
            w_start = vocal_notes[-1].end_sec + 0.005

        next_start = ordered_words[w_idx + 1].start_sec if (w_idx + 1) < len(ordered_words) else None
        raw_end = max(w_start + 0.04 * len(parts), w.end_sec)
        if next_start is not None and next_start > w_start + 0.03 * len(parts):
            raw_end = min(raw_end, next_start - 0.008)

        syl_spans = assign_syllable_times(parts, w_start, raw_end, token_spans=w.token_spans)

        for idx, (part, (s_start, s_end)) in enumerate(zip(parts, syl_spans)):

            syl = LyricSyllable(
                text=part,
                word_index=0,
                syllable_index=idx,
                is_continuation=(idx < len(parts) - 1),
                is_talkie=w.is_talkie,
            )
            lyric_str = syl.format_midi_lyric(sanitize_fonts=sanitize)

            if w.is_talkie:
                st_tick = grid.sec_to_tick(s_start)
                en_tick = max(st_tick + 60, grid.sec_to_tick(s_end))
                vocal_notes.append(
                    VocalNoteEvent(
                        start_tick=st_tick,
                        end_tick=en_tick,
                        pitch=60,
                        lyric=lyric_str,
                        start_sec=s_start,
                        end_sec=s_end,
                        line_index=w.line_index,
                        section=w.section,
                    )
                )
                continue

            # Sample pitch contour within [s_start, s_end], gating to core-vowel frames (>= 45% of
            # syllable peak vocal RMS) so quiet drum-bleed decay tails never pull pitch off-melody!
            mask = (pitch_times >= s_start) & (pitch_times <= s_end)
            if np.any(mask):
                cand_t = pitch_times[mask]
                cand_p = pitch_midi[mask]
                ok = ~np.isnan(cand_p)
                if env_times is not None and env_rms is not None and len(env_times) > 1 and np.any(ok):
                    frame_rms = np.interp(cand_t, env_times, env_rms)
                    syl_peak = float(np.max(frame_rms[ok]))
                    core_ok = ok & (frame_rms >= syl_peak * 0.45)
                    if int(np.sum(core_ok)) >= 3:
                        ok = core_ok
                valid_pitches = cand_p[ok]
            else:
                valid_pitches = np.array([], dtype=np.float64)

            if len(valid_pitches) == 0:
                p_clamped, _ = clamp_vocal_midi_pitch(last_valid_pitch, min_pitch, max_pitch)
                st_tick = grid.sec_to_tick(s_start)
                en_tick = max(st_tick + 60, grid.sec_to_tick(s_end))
                vocal_notes.append(
                    VocalNoteEvent(
                        start_tick=st_tick,
                        end_tick=en_tick,
                        pitch=p_clamped,
                        lyric=lyric_str,
                        start_sec=s_start,
                        end_sec=s_end,
                        line_index=w.line_index,
                        section=w.section,
                    )
                )
                continue

            has_slide, p1, p2 = detect_pitch_slide(
                valid_pitches.tolist(),
                duration_seconds=(s_end - s_start),
                threshold_semitones=slide_thresh,
                min_duration_seconds=min_slide_dur,
            )
            # Guard against pYIN octave-flip glitches (> 6 semitone jump inside one syllable is
            # almost never a human slide; treat as a single median note instead!)
            if has_slide and abs(p2 - p1) > 6.5:
                has_slide = False
                p1 = float(np.median(valid_pitches))

            if has_slide:
                c1, adj1 = clamp_vocal_midi_pitch(p1, min_pitch, max_pitch)
                c2, adj2 = clamp_vocal_midi_pitch(p2, min_pitch, max_pitch)
                last_valid_pitch = float(c2)
                if adj1 or adj2:
                    qa_findings.append(
                        {
                            "severity": "warning",
                            "code": "vocal_pitch_outlier",
                            "timestamp_sec": round(s_start, 2),
                            "timestamp_mmss": format_mmss(s_start),
                            "track": "PART VOCALS",
                            "message": f"Vocal pitch slide ({p1:.1f}->{p2:.1f}) clamped into [{min_pitch}, {max_pitch}] on '{lyric_str}'.",
                        }
                    )
                mid_sec = 0.5 * (s_start + s_end)
                t1 = grid.sec_to_tick(s_start)
                tm = max(t1 + 45, grid.sec_to_tick(mid_sec))
                t2 = max(tm + 45, grid.sec_to_tick(s_end))
                vocal_notes.append(
                    VocalNoteEvent(t1, tm - 5, c1, lyric_str, s_start, mid_sec, w.line_index, w.section)
                )
                vocal_notes.append(
                    VocalNoteEvent(tm, t2, c2, "+", mid_sec, s_end, w.line_index, w.section)
                )
            else:
                c_med, adjusted = clamp_vocal_midi_pitch(p1, min_pitch, max_pitch)
                last_valid_pitch = float(c_med)
                if adjusted:
                    qa_findings.append(
                        {
                            "severity": "warning",
                            "code": "vocal_pitch_outlier",
                            "timestamp_sec": round(s_start, 2),
                            "timestamp_mmss": format_mmss(s_start),
                            "track": "PART VOCALS",
                            "message": f"Vocal pitch {p1:.1f} outside [{min_pitch}, {max_pitch}] clamped to {c_med} on '{lyric_str}'.",
                        }
                    )
                st_tick = grid.sec_to_tick(s_start)
                en_tick = max(st_tick + 60, grid.sec_to_tick(s_end))
                vocal_notes.append(
                    VocalNoteEvent(st_tick, en_tick, c_med, lyric_str, s_start, s_end, w.line_index, w.section)
                )

    # Smooth pYIN octave-flip errors & isolated single-syllable glitch spikes so GHWT:DE vocal
    # pitch-pie grading stays fair, melodic, and singable (never penalizing tracker glitches!)
    sung_pitches = [vn.pitch for vn in vocal_notes if not vn.lyric.endswith("#")]
    if len(sung_pitches) >= 5:
        median_song_pitch = float(np.median(sung_pitches))
        # Pass 1: Fold obvious octave-tracking errors (>= 9 semitones from song median & neighbors)
        for i, vn in enumerate(vocal_notes):
            if vn.lyric.endswith("#"):
                continue
            if abs(vn.pitch - median_song_pitch) >= 9.0:
                ref_neighbors = [
                    vocal_notes[j].pitch
                    for j in (i - 1, i + 1)
                    if 0 <= j < len(vocal_notes)
                    and not vocal_notes[j].lyric.endswith("#")
                    and abs(vocal_notes[j].start_sec - vn.start_sec) < 1.2
                ]
                ref_p = float(np.mean(ref_neighbors)) if ref_neighbors else median_song_pitch
                if abs(vn.pitch - ref_p) >= 8.0:
                    cand = vn.pitch - 12 if vn.pitch > ref_p else vn.pitch + 12
                    if min_pitch <= cand <= max_pitch and abs(cand - ref_p) < abs(vn.pitch - ref_p):
                        vn.pitch = cand

        # Pass 2: Smooth isolated short glitch spikes (< 0.30s jumping >= 6 semitones away from BOTH
        # adjacent in-phrase syllables that are close to each other)
        for i in range(1, len(vocal_notes) - 1):
            vn = vocal_notes[i]
            if vn.lyric.endswith("#") or vn.lyric == "+" or (vn.end_sec - vn.start_sec) >= 0.30:
                continue
            prev_n, next_n = vocal_notes[i - 1], vocal_notes[i + 1]
            if prev_n.lyric.endswith("#") or next_n.lyric.endswith("#"):
                continue
            if (vn.start_sec - prev_n.end_sec) < 0.65 and (next_n.start_sec - vn.end_sec) < 0.65:
                if abs(prev_n.pitch - next_n.pitch) <= 4:
                    avg_nb = int(round(0.5 * (prev_n.pitch + next_n.pitch)))
                    if abs(vn.pitch - prev_n.pitch) >= 6 and abs(vn.pitch - next_n.pitch) >= 6:
                        vn.pitch = max(min_pitch, min(max_pitch, avg_nb))

    # Enforce strict monophony on PART VOCALS while preserving exact lexical order,
    # leaving a natural ~20ms consonant/breath release between separate words so GHWT's pitch
    # tracker locks onto vowels cleanly instead of grading hard consonants!
    monophonic: List[VocalNoteEvent] = []
    min_gap = 4
    min_len = 15
    for idx_v, vn in enumerate(vocal_notes):
        if monophonic:
            prev = monophonic[-1]
            # Give a gentle ~20ms articulation gap on longer non-slide notes before a new word
            if vn.lyric != "+" and not prev.lyric.rstrip("#").endswith("-") and (prev.end_sec - prev.start_sec) >= 0.14:
                art_gap = max(min_gap, int(round(0.020 * (grid.anchors[0][2] / 60.0) * grid.tpb))) if grid.anchors else 16
                if prev.end_tick > vn.start_tick - art_gap and (vn.start_tick - art_gap) >= prev.start_tick + 30:
                    prev.end_tick = vn.start_tick - art_gap
            if vn.start_tick < prev.end_tick + min_gap:
                if vn.start_tick < prev.start_tick + min_len + min_gap:
                    vn.start_tick = prev.start_tick + min_len + min_gap
                prev.end_tick = max(prev.start_tick + min_len, vn.start_tick - min_gap)
        vn.end_tick = max(vn.start_tick + min_len, vn.end_tick)
        monophonic.append(vn)

    # Group into singable Note 105 phrases (~1-2 lines, 2.5-5.5s, like official GHWT charts!)
    # instead of cramming 4 lines into an 8.8s marathon phrase.
    phrase_spans: List[Tuple[int, int]] = []
    if monophonic:
        p_start_note = monophonic[0]
        p_last_note = monophonic[0]
        for vn in monophonic[1:]:
            silence = vn.start_sec - p_last_note.end_sec
            phrase_dur = vn.end_sec - p_start_note.start_sec
            cur_dur = p_last_note.end_sec - p_start_note.start_sec
            section_changed = vn.section != p_last_note.section
            line_changed = vn.line_index != p_last_note.line_index
            prev_continues_word = p_last_note.lyric.rstrip("#").endswith("-") or vn.lyric == "+"
            natural_line_break = line_changed and (cur_dur >= 2.6 or (silence >= 0.40 and cur_dur >= 1.8))
            if (silence > phrase_gap or phrase_dur > max_phrase_sec or section_changed or natural_line_break) and not prev_continues_word:
                phrase_spans.append((p_start_note.start_tick, p_last_note.end_tick))
                p_start_note = vn
            p_last_note = vn
        phrase_spans.append((p_start_note.start_tick, p_last_note.end_tick))

    # Build strictly non-overlapping Note 105 phrases that ALWAYS enclose [note_start, note_end]
    clean_phrases: List[Tuple[int, int]] = []
    for idx, (n_start, n_end) in enumerate(phrase_spans):
        prev_end = phrase_spans[idx - 1][1] if idx > 0 else -1000
        next_start = phrase_spans[idx + 1][0] if idx + 1 < len(phrase_spans) else n_end + 1000

        gap_before = max(0, n_start - prev_end)
        gap_after = max(0, next_start - n_end)

        pad_before = min(16, max(0, (gap_before - 2) // 2))
        pad_after = min(16, max(0, (gap_after - 2) // 2))

        ps = max(0, n_start - pad_before)
        pe = max(n_end, n_end + pad_after)
        if clean_phrases and ps <= clean_phrases[-1][1]:
            # Tighten previous phrase end down to its actual last note end (never below it)
            prev_ps = clean_phrases[-1][0]
            clean_phrases[-1] = (prev_ps, min(clean_phrases[-1][1], max(prev_end, ps - 1)))
            if ps <= clean_phrases[-1][1]:
                # Virtually zero tick gap between phrases -> merge into one continuous phrase
                clean_phrases[-1] = (prev_ps, max(clean_phrases[-1][1], pe))
                continue
        clean_phrases.append((ps, max(ps + 20, pe)))

    # Emit MIDI events sorted by (abs_tick, priority)
    # priority: 0 = note_off, 1 = phrase 105 note_on, 2 = lyrics meta, 3 = vocal note_on
    events: List[Tuple[int, int, mido.Message | mido.MetaMessage]] = []
    for ps, pe in clean_phrases:
        events.append((ps, 1, mido.Message("note_on", note=105, velocity=100, time=0)))
        events.append((pe, 0, mido.Message("note_off", note=105, velocity=0, time=0)))

    for vn in monophonic:
        events.append((vn.start_tick, 2, mido.MetaMessage("lyrics", text=vn.lyric, time=0)))
        events.append((vn.start_tick, 3, mido.Message("note_on", note=vn.pitch, velocity=100, time=0)))
        events.append((vn.end_tick, 0, mido.Message("note_off", note=vn.pitch, velocity=0, time=0)))

    events.sort(key=lambda item: (item[0], item[1]))

    track = mido.MidiTrack()
    track.append(mido.MetaMessage("track_name", name="PART VOCALS", time=0))
    last_tick = 0
    for abs_tick, _, msg in events:
        delta = max(0, abs_tick - last_tick)
        track.append(msg.copy(time=delta))
        last_tick = abs_tick
    track.append(mido.MetaMessage("end_of_track", time=0))

    # Build human-readable timestamped phrase lines for GUI karaoke display & lyric editor
    transcribed_phrases: List[Dict[str, object]] = []
    if monophonic and clean_phrases:
        for ps, pe in clean_phrases:
            in_phrase = [vn for vn in monophonic if ps <= vn.start_tick and vn.end_tick <= pe + 20]
            if not in_phrase:
                continue
            # Rejoin hyphenated syllables cleanly into readable words (skip '+' pitch slides)
            tokens: List[str] = []
            buf = ""
            for vn in in_phrase:
                if vn.lyric == "+":
                    continue
                is_talk = vn.lyric.endswith("#")
                core = vn.lyric[:-1] if is_talk else vn.lyric
                if core.endswith("-"):
                    buf += core[:-1]
                else:
                    word_txt = (buf + core) + ("#" if is_talk else "")
                    tokens.append(word_txt)
                    buf = ""
            if buf:
                tokens.append(buf)
            phrase_text = " ".join(tokens).strip()
            if phrase_text:
                transcribed_phrases.append(
                    {
                        "start_sec": round(in_phrase[0].start_sec, 2),
                        "end_sec": round(in_phrase[-1].end_sec, 2),
                        "timestamp_mmss": format_mmss(in_phrase[0].start_sec),
                        "text": phrase_text,
                    }
                )

    stats = {
        "vocal_note_count": len(monophonic),
        "phrase_count": len(clean_phrases),
        "talkie_count": sum(1 for n in monophonic if n.lyric.endswith("#")),
        "pitch_slide_count": sum(1 for n in monophonic if n.lyric == "+"),
        "phrases": transcribed_phrases,
        "findings": qa_findings,
    }
    return track, stats


def run_chart_vocals(
    slug: str,
    skip_gpu_models: bool = False,
    config_path: Optional[Path] = None,
) -> Tuple[Path, Path]:
    """Execute Stage 03 vocal alignment, pitch extraction, and PART VOCALS MIDI generation."""
    bootstrap_env()
    cfg = load_config(config_path)
    paths = resolve_paths(cfg)
    work_dir = paths["work"]
    song_work = work_dir / slug
    vocals_wav = paths["ready_to_edit"] / slug / "stems" / "vocals.wav"

    bp_path = song_work / "blueprint.json"
    tmeta_path = song_work / "tempo_meta.json"
    if not bp_path.exists() or not tmeta_path.exists() or not vocals_wav.exists():
        raise FileNotFoundError("Missing blueprint, tempo_meta, or stems/vocals.wav. Run Stages 00-01 first.")

    blueprint = SongBlueprint.model_validate_json(bp_path.read_text(encoding="utf-8"))
    tempo_meta = json.loads(tmeta_path.read_text(encoding="utf-8"))

    manifest = load_manifest(work_dir, slug)
    mark_stage_running(work_dir, manifest, "03_chart_vocals")

    try:
        y_2d, sr = sf.read(str(vocals_wav), dtype="float32", always_2d=True)
        y_mono = np.mean(y_2d, axis=1).astype(np.float32)

        notes: List[str] = []
        align_warnings: List[Dict[str, object]] = []
        asr_words_pass1: List[Tuple[str, float, float]] = []
        resolved_lang = resolve_song_vocal_language(blueprint, cfg, allow_auto=False)
        if skip_gpu_models:
            timed_words = _build_energy_fallback_words(blueprint, y_mono, sr, language=resolved_lang)
            align_backend = f"energy_fallback:{resolved_lang} (--skip-gpu-models)"
            notes.append(f"Used energy-based syllable timing (--skip-gpu-models, lang={resolved_lang}).")
        else:
            try:
                timed_words, align_backend, align_warnings, resolved_lang, asr_words_pass1 = _align_with_whisperx(
                    vocals_wav, blueprint, y_mono, sr, cfg
                )
                notes.append(f"Whisper alignment completed ({align_backend}, lang={resolved_lang}).")
            except Exception as wx_exc:
                timed_words = _build_energy_fallback_words(blueprint, y_mono, sr, language=resolved_lang)
                align_backend = f"energy_fallback:{resolved_lang}"
                notes.append(f"Whisper unavailable/fallback ({wx_exc}); used energy-based timing (lang={resolved_lang}).")
                align_warnings.append(
                    {
                        "severity": "warning",
                        "code": "vocal_alignment_fallback",
                        "timestamp_sec": 0.0,
                        "timestamp_mmss": "00:00",
                        "track": "PART VOCALS",
                        "message": f"Whisper alignment fell back to energy-based timing: {wx_exc}",
                    }
                )

        cleanup_gpu()

        # Pitch contour on 22.05 kHz mono for fast, clean pYIN tracking
        y_pitch = librosa.resample(y_mono, orig_sr=sr, target_sr=22050) if sr != 22050 else y_mono
        # Repeated passes over the same recording share one pitch analysis
        cache = Path(str(cfg["vocals"]["pitch_cache"])) if cfg.get("vocals", {}).get("pitch_cache") else None
        if cache is not None and cache.is_file():
            with np.load(cache) as saved:
                pitch_times, pitch_midi = saved["times"], saved["midi"]
        else:
            pitch_times, pitch_midi = extract_pitch_contour(y_pitch, 22050)
            if cache is not None:
                np.savez(cache, times=pitch_times, midi=pitch_midi)

        # Acoustic vocal envelope refinement: trim inter-line silence, repair collapsed runs,
        # and extend elongated sung final syllables along continuous vocal RMS + voiced F0!
        env_times, env_rms, silence_thresh = compute_vocal_envelope(y_mono, sr, hop_sec=0.01)
        if not skip_gpu_models and align_backend.startswith("whisper"):
            timed_words = refine_words_acoustically(
                timed_words,
                env_times,
                env_rms,
                silence_thresh,
                pitch_times=pitch_times,
                pitch_midi=pitch_midi,
                language=resolved_lang,
            )

        tpb = int(cfg.get("instruments", {}).get("ticks_per_beat", 480))
        grid = TempoGrid(tempo_meta, tpb=tpb)
        voc_track, voc_stats = build_part_vocals_track(
            timed_words,
            pitch_times,
            pitch_midi,
            grid,
            cfg,
            language=resolved_lang,
            env_times=env_times,
            env_rms=env_rms,
        )

        out_mid = song_work / "vocals.mid"
        mid = mido.MidiFile(type=1, ticks_per_beat=tpb, charset="utf-8")
        tempo_mid_path = song_work / "tempo.mid"
        if tempo_mid_path.exists():
            tmid = mido.MidiFile(str(tempo_mid_path))
            mid.tracks.append(tmid.tracks[0])
        mid.tracks.append(voc_track)
        mid.save(str(out_mid))

        # Run rigorous vocal alignment audit against stems/vocals.wav (+ other.wav & Pass 1 ASR)
        other_wav = vocals_wav.parent / "other.wav"
        word_confs = [(w.start_sec, w.confidence) for w in timed_words]
        audit_report = audit_vocal_alignment(
            out_mid,
            vocals_wav,
            other_wav_path=other_wav if other_wav.is_file() else None,
            asr_words=asr_words_pass1 if asr_words_pass1 else None,
            word_confidences=word_confs if not skip_gpu_models else None,
        )

        qa_payload = {
            "chart_version": CHART_VERSION,
            "align_pass": int(cfg.get("vocals", {}).get("align_pass", 0)),
            "language": resolved_lang,
            "align_backend": align_backend,
            "vocal_note_count": voc_stats["vocal_note_count"],
            "phrase_count": voc_stats["phrase_count"],
            "talkie_count": voc_stats["talkie_count"],
            "pitch_slide_count": voc_stats["pitch_slide_count"],
            "sync_score": audit_report["overall_sync_score"],
            "sync_verdict": audit_report["verdict"],
            "audit": audit_report,
            "phrases": voc_stats.get("phrases", []),
            "findings": align_warnings + audit_report.get("findings", []) + voc_stats["findings"],
        }
        qa_path = song_work / "vocals_qa.json"
        qa_path.write_text(json.dumps(qa_payload, indent=2, ensure_ascii=False), encoding="utf-8")

        # Also save plain-text transcribed lyrics for easy viewing/editing
        transcribed_txt_path = song_work / "transcribed_lyrics.txt"
        plain_lines = [str(p["text"]) for p in voc_stats.get("phrases", []) if p.get("text")]
        transcribed_txt_path.write_text("\n".join(plain_lines) + ("\n" if plain_lines else ""), encoding="utf-8")

        notes.append(
            f"Vocals ({resolved_lang}): {voc_stats['vocal_note_count']} notes, {voc_stats['phrase_count']} phrases, "
            f"{voc_stats['talkie_count']} talkies, {voc_stats['pitch_slide_count']} slides | "
            f"Sync Audit: {audit_report['overall_sync_score']}/100 ({audit_report['verdict']})."
        )
        mark_stage_done(
            work_dir,
            manifest,
            "03_chart_vocals",
            artifacts={
                "vocals_midi": str(out_mid.resolve()),
                "vocals_qa": str(qa_path.resolve()),
                "transcribed_lyrics": str(transcribed_txt_path.resolve()),
            },
            notes=notes,
        )
        return out_mid, qa_path
    except Exception as exc:
        cleanup_gpu()
        mark_stage_failed(work_dir, manifest, "03_chart_vocals", str(exc))
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 03: Multi-Language Vocal Charting")
    parser.add_argument("--song", required=True, help="Song slug")
    parser.add_argument("--skip-gpu-models", action="store_true", help="Skip WhisperX GPU inference")
    parser.add_argument("--config", type=Path, default=None, help="Optional config.yaml path")
    args = parser.parse_args()

    vmid, vqa = run_chart_vocals(args.song, skip_gpu_models=args.skip_gpu_models, config_path=args.config)
    print(f"[03_chart_vocals] Vocals MIDI: {vmid} | QA: {vqa}")
    return 0


if __name__ == "__main__":
    rc = main()
    if os.name == "nt" and _RETAINED_CT2_MODELS:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(rc)
    raise SystemExit(rc)
