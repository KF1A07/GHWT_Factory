"""Rigorous Vocal Alignment Auditor for GHWT_Factory (`PART VOCALS`).

Inspects every charted vocal phrase and syllable in `notes.mid` (or `vocals.mid`) against the
separated `stems/vocals.wav` (+ optional `stems/other.wav` for Demucs bleed discrimination) and
optional Whisper ASR transcript, producing:
- Per-phrase sync score (0..100), acoustic vocal coverage, vocal-to-other ratio, onset lag (ms),
  crushed/stretched syllable counts, pacing anomalies, and "Charted vs Heard" ASR mismatches.
- Repeat check: repeated lyrics must be charted exactly as far apart as the audio repeats.
- Song-wide Early / Mid / Late progressive drift detection.
- Uncovered real singing span detection (catches dropped verses/choruses/endings).
- Phantom silence/bleed phrase detection.

Usage:
    python scripts/vocal_audit.py --song <slug>
    python scripts/vocal_audit.py --song <slug> --json-out audit.json
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import librosa
import mido
import numpy as np
import soundfile as sf

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.common import bootstrap_env, format_mmss, load_config, resolve_paths
from scripts.validate_midi import _build_tick_to_sec_converter
from scripts.vocal_repeats import RepeatFeatures, find_repeat_mismatches

_NORM_TRANS = str.maketrans("áéíóöőúüűÁÉÍÓÖŐÚÜŰ", "aeiooouuuAEIOOOUUU")


def _norm_text(s: str) -> str:
    return re.sub(r"[^a-z0-9\s]", "", (s or "").translate(_NORM_TRANS).lower()).strip()


def _text_similarity(a: str, b: str) -> float:
    na = _norm_text(a)
    nb = _norm_text(b)
    if not na or not nb:
        return 0.0
    ca = na.replace(" ", "")
    cb = nb.replace(" ", "")
    char_sim = difflib.SequenceMatcher(None, ca, cb, autojunk=False).ratio()
    wa = set(na.split())
    wb = set(nb.split())
    tok_sim = len(wa & wb) / float(max(1, len(wa | wb)))
    return 0.65 * char_sim + 0.35 * tok_sim


def compute_rms_envelope(
    y_mono: np.ndarray,
    sr: int,
    hop_sec: float = 0.01,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute 10ms-resolution RMS envelope and adaptive vocal silence threshold."""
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


def extract_vocal_midi_events(
    midi_path: Path,
) -> Tuple[List[Dict[str, Any]], List[Tuple[float, float]]]:
    """Extract timestamped vocal notes (with lyrics) and Note 105 phrase spans from MIDI."""
    try:
        mid = mido.MidiFile(str(midi_path), charset="utf-8")
    except UnicodeDecodeError:
        mid = mido.MidiFile(str(midi_path), charset="latin-1")

    tick_to_sec = _build_tick_to_sec_converter(mid)
    vtr = None
    for tr in mid.tracks:
        for msg in tr:
            if msg.type == "track_name" and msg.name.strip().upper() == "PART VOCALS":
                vtr = tr
                break
        if vtr is not None:
            break
    if vtr is None:
        return [], []

    abs_t = 0
    active: Dict[int, Tuple[int, str]] = {}
    pending_lyric: Dict[int, str] = {}
    notes: List[Dict[str, Any]] = []
    phrases: List[Tuple[float, float]] = []

    for msg in vtr:
        abs_t += msg.time
        if msg.type == "lyrics":
            pending_lyric[abs_t] = msg.text
        elif msg.type == "note_on" and msg.velocity > 0:
            if msg.note == 105:
                active[105] = (abs_t, "")
            elif 36 <= msg.note <= 84:
                lyr = pending_lyric.pop(abs_t, "")
                active[msg.note] = (abs_t, lyr)
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            if msg.note not in active:
                continue
            st, lyr = active.pop(msg.note)
            s_sec = float(tick_to_sec(st))
            e_sec = float(tick_to_sec(abs_t))
            if msg.note == 105:
                phrases.append((s_sec, e_sec))
            else:
                notes.append(
                    {
                        "start_sec": s_sec,
                        "end_sec": e_sec,
                        "pitch": int(msg.note),
                        "lyric": lyr,
                        "is_slide": lyr == "+",
                        "is_talkie": lyr.endswith("#"),
                    }
                )

    notes.sort(key=lambda x: x["start_sec"])
    phrases.sort(key=lambda x: x[0])
    return notes, phrases


def _rejoin_phrase_text(notes: Sequence[Dict[str, Any]]) -> str:
    tokens: List[str] = []
    buf = ""
    for n in notes:
        lyr = str(n.get("lyric") or "")
        if lyr == "+":
            continue
        core = lyr[:-1] if lyr.endswith("#") else lyr
        if core.endswith("-"):
            buf += core[:-1]
        else:
            tokens.append(buf + core)
            buf = ""
    if buf:
        tokens.append(buf)
    return " ".join(t for t in tokens if t).strip()


def _notes_to_words(notes: Sequence[Dict[str, Any]]) -> List[Tuple[str, float, float]]:
    """Rejoin hyphenated syllable notes into `(word, start_sec, end_sec)`."""
    words: List[Tuple[str, float, float]] = []
    buf = ""
    start = 0.0
    for n in notes:
        lyr = str(n.get("lyric") or "")
        if lyr == "+":
            if words and not buf:
                words[-1] = (words[-1][0], words[-1][1], n["end_sec"])
            continue
        core = lyr[:-1] if lyr.endswith("#") else lyr
        if not buf:
            start = n["start_sec"]
        if core.endswith("-"):
            buf += core[:-1]
        else:
            words.append((buf + core, start, n["end_sec"]))
            buf = ""
    return words


def _detect_real_singing_spans(
    env_times: np.ndarray,
    env_rms: np.ndarray,
    silence_thresh: float,
    other_rms: Optional[np.ndarray] = None,
    min_span_sec: float = 1.6,
) -> List[Tuple[float, float, float, float]]:
    """Detect contiguous non-bleed active singing spans: `(start, end, mean_rms, voc_to_other)`."""
    if len(env_times) < 4:
        return []
    nz = env_rms[env_rms > 1e-4]
    p95 = float(np.percentile(nz, 95)) if len(nz) else silence_thresh * 3.0
    active = env_rms >= silence_thresh * 1.15
    raw: List[Tuple[float, float]] = []
    in_s = False
    s0 = 0.0
    for i, flg in enumerate(active):
        if flg and not in_s:
            s0 = float(env_times[i])
            in_s = True
        elif not flg and in_s:
            e0 = float(env_times[i])
            if e0 - s0 >= 0.25:
                raw.append((s0, e0))
            in_s = False
    if in_s and float(env_times[-1]) - s0 >= 0.25:
        raw.append((s0, float(env_times[-1])))

    merged: List[Tuple[float, float]] = []
    for s, e in raw:
        if merged and s - merged[-1][1] < 1.8:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))

    real_spans: List[Tuple[float, float, float, float]] = []
    for s, e in merged:
        if e - s < min_span_sec:
            continue
        i0 = max(0, int(np.searchsorted(env_times, s, side="left")))
        i1 = min(len(env_rms), max(i0 + 1, int(np.searchsorted(env_times, e, side="right"))))
        seg = env_rms[i0:i1]
        v_mean = float(np.mean(seg))
        v_peak = float(np.max(seg))
        v_to_o = 9.9
        if other_rms is not None and len(other_rms) > i0:
            o_mean = float(np.mean(other_rms[i0 : min(len(other_rms), i1)]))
            v_to_o = v_mean / max(o_mean, 1e-4)
            # Filter out Demucs instrumental/synth bleed islands!
            if v_mean < max(silence_thresh * 2.2, p95 * 0.28) and v_to_o < 0.38:
                continue
        if v_peak < max(silence_thresh * 2.6, p95 * 0.35) and v_mean < silence_thresh * 1.6:
            continue
        real_spans.append((s, e, v_mean, v_to_o))
    return real_spans


def _estimate_phrase_onset_lag_ms(
    p_start: float,
    p_end: float,
    env_times: np.ndarray,
    env_rms: np.ndarray,
    silence_thresh: float,
) -> float:
    """Estimate signed onset offset in ms (+ = chart starts late after vocal attack; - = chart starts early)."""
    if len(env_times) < 4:
        return 0.0
    w0 = max(0.0, p_start - 1.0)
    w1 = min(float(env_times[-1]), min(p_end, p_start + 1.0))
    i0 = int(np.searchsorted(env_times, w0, side="left"))
    i1 = int(np.searchsorted(env_times, w1, side="right"))
    if i1 - i0 < 6:
        return 0.0
    seg = env_rms[i0:i1]
    t_seg = env_times[i0:i1]
    peak = float(np.max(seg))
    if peak < silence_thresh * 1.6:
        return 0.0

    # Only measure onset lag if there is a clear preceding dip/breath right before p_start
    cur_idx = int(np.searchsorted(t_seg, p_start))
    cur_idx = max(0, min(len(seg) - 1, cur_idx))
    pre_win = seg[max(0, cur_idx - 25) : max(1, cur_idx)]
    # If vocals were continuously loud right before p_start (phrase split mid-continuous singing), onset lag is 0
    if len(pre_win) >= 5 and float(np.min(pre_win)) >= max(silence_thresh * 1.6, peak * 0.30):
        return 0.0

    # Find sharp attack crossing above onset_lvl near p_start
    onset_lvl = max(silence_thresh * 1.35, peak * 0.26)
    best_t: Optional[float] = None
    best_dist = 99.0
    for k in range(2, len(seg) - 2):
        if seg[k] >= onset_lvl and seg[k + 1] >= onset_lvl and float(np.min(seg[max(0, k - 4) : k])) < onset_lvl * 0.85:
            cand_t = float(t_seg[k])
            dist = abs(cand_t - p_start)
            if dist < best_dist:
                best_dist = dist
                best_t = cand_t
    if best_t is None:
        return 0.0
    return round((p_start - best_t) * 1000.0, 1)


def _phrase_silence_threshold(
    env_times: np.ndarray, env_rms: np.ndarray, start: float, end: float, song_threshold: float
) -> float:
    """Lower the song's silence threshold for a line in a fade-out, where all singing around it is quiet.

    The echo after a loud line is not a fade-out: there the surroundings are much louder than the line.
    """

    def loudness(a: float, b: float) -> float:
        seg = env_rms[np.searchsorted(env_times, a) : np.searchsorted(env_times, b)]
        return float(np.percentile(seg, 90)) if len(seg) else 0.0

    own = loudness(start, end)
    if own < 0.004 or own < 0.4 * loudness(start - 3.0, end + 3.0):
        return song_threshold
    return min(song_threshold, max(0.002, 0.25 * own))


def audit_vocal_alignment(
    midi_path: Path,
    vocals_wav_path: Path,
    *,
    other_wav_path: Optional[Path] = None,
    asr_words: Optional[Sequence[Tuple[str, float, float]]] = None,
    word_confidences: Optional[Sequence[Tuple[float, float]]] = None,
) -> Dict[str, Any]:
    """Rigorously audit `PART VOCALS` alignment against actual vocal audio and optional ASR transcript.

    Args:
        midi_path: Path to `notes.mid` or `vocals.mid`.
        vocals_wav_path: Path to separated `stems/vocals.wav`.
        other_wav_path: Optional path to `stems/other.wav` for Demucs bleed discrimination.
        asr_words: Optional list of `(word_text, start_sec, end_sec)` from independent Whisper ASR.
        word_confidences: Optional list of `(word_start_sec, prob)` from forced alignment.

    Returns:
        Structured dictionary with `overall_sync_score`, `verdict`, `early_mid_late`,
        `phrases`, `uncovered_spans`, and `findings` (QAFinding-compatible dicts).
    """
    notes, phrases = extract_vocal_midi_events(midi_path)
    y_v, sr = sf.read(str(vocals_wav_path), dtype="float32", always_2d=True)
    y_vm = np.mean(y_v, axis=1).astype(np.float32)
    env_times, env_rms, silence_thresh = compute_rms_envelope(y_vm, sr, hop_sec=0.01)

    other_rms: Optional[np.ndarray] = None
    if other_wav_path is not None and other_wav_path.is_file():
        try:
            y_o, sr_o = sf.read(str(other_wav_path), dtype="float32", always_2d=True)
            y_om = np.mean(y_o, axis=1).astype(np.float32)
            _, other_rms, _ = compute_rms_envelope(y_om, sr_o, hop_sec=0.01)
        except Exception:
            other_rms = None

    if not notes:
        return {
            "overall_sync_score": 0,
            "verdict": "NEEDS RESYNC",
            "phrase_count": 0,
            "locked_phrases": 0,
            "drift_phrases": 0,
            "off_phrases": 0,
            "early_mid_late": {},
            "uncovered_spans": [],
            "phrases": [],
            "findings": [
                {
                    "severity": "warning",
                    "code": "vocal_audit_empty",
                    "timestamp_sec": 0.0,
                    "timestamp_mmss": "00:00",
                    "track": "PART VOCALS",
                    "message": "Vocal alignment audit found 0 vocal notes in PART VOCALS.",
                }
            ],
        }

    # If no Note 105 phrases were present, group notes by 1.5s gaps
    if not phrases:
        p0 = notes[0]["start_sec"]
        p1 = notes[0]["end_sec"]
        for n in notes[1:]:
            if n["start_sec"] - p1 > 1.5:
                phrases.append((p0, p1))
                p0 = n["start_sec"]
            p1 = n["end_sec"]
        phrases.append((p0, p1))

    # Compute song-wide median syllable pacing (syllables/sec) for anomaly checks
    all_phrase_notes: List[List[Dict[str, Any]]] = []
    phrase_sps: List[float] = []
    for ps, pe in phrases:
        in_p = [n for n in notes if ps - 0.05 <= n["start_sec"] <= pe + 0.05]
        all_phrase_notes.append(in_p)
        syl_n = sum(1 for n in in_p if not n["is_slide"])
        dur = max(0.25, pe - ps)
        if syl_n >= 3:
            phrase_sps.append(syl_n / dur)
    median_sps = float(np.median(phrase_sps)) if phrase_sps else 3.0

    # Repeated lyrics must sit where the recording itself repeats. This is the only check here that
    # notices the right amount of singing carrying the wrong words.
    repeat_issues = find_repeat_mismatches(_notes_to_words(notes), RepeatFeatures(y_vm, sr))

    # Per-phrase rigorous audit
    audited_phrases: List[Dict[str, Any]] = []
    findings: List[Dict[str, Any]] = []

    for idx, ((ps, pe), p_notes) in enumerate(zip(phrases, all_phrase_notes)):
        if not p_notes:
            continue
        n_start = p_notes[0]["start_sec"]
        n_end = p_notes[-1]["end_sec"]
        dur = max(0.10, n_end - n_start)
        phrase_text = _rejoin_phrase_text(p_notes)

        # 1. Vocal-to-Other bleed ratio across the phrase
        pi0 = max(0, int(np.searchsorted(env_times, n_start, side="left")))
        pi1 = min(len(env_rms), max(pi0 + 1, int(np.searchsorted(env_times, n_end, side="right"))))
        v_mean = float(np.mean(env_rms[pi0:pi1])) if pi1 > pi0 else 0.0
        voc_to_other: Optional[float] = None
        if other_rms is not None and len(other_rms) > pi0:
            o_mean = float(np.mean(other_rms[pi0 : min(len(other_rms), pi1)]))
            voc_to_other = round(v_mean / max(o_mean, 1e-4), 2)
        line_thresh = silence_thresh
        if voc_to_other is None or voc_to_other >= 0.35:
            line_thresh = _phrase_silence_threshold(env_times, env_rms, n_start, n_end, silence_thresh)

        # 2. Acoustic RMS coverage across actual syllable intervals
        active_syl_sec = 0.0
        total_syl_sec = 0.0
        crushed_count = 0
        stretched_count = 0
        non_slide = [n for n in p_notes if not n["is_slide"]]
        for n in non_slide:
            ndur = max(0.005, n["end_sec"] - n["start_sec"])
            total_syl_sec += ndur
            if ndur < 0.038:
                crushed_count += 1
            i0 = max(0, int(np.searchsorted(env_times, n["start_sec"], side="left")))
            i1 = min(len(env_rms), max(i0 + 1, int(np.searchsorted(env_times, n["end_sec"], side="right"))))
            seg = env_rms[i0:i1]
            act_frac = float(np.mean(seg >= line_thresh)) if len(seg) else 0.0
            active_syl_sec += ndur * act_frac
            if ndur >= 2.0 and act_frac < 0.55:
                stretched_count += 1

        acoustic_cov = active_syl_sec / max(total_syl_sec, 1e-4)
        crushed_ratio = crushed_count / float(max(1, len(non_slide)))

        # 3. Onset lag (ms)
        onset_lag_ms = _estimate_phrase_onset_lag_ms(n_start, n_end, env_times, env_rms, silence_thresh)

        # 4. Pacing ratio vs song median
        sps = len(non_slide) / dur
        pacing_ratio = sps / max(median_sps, 0.5)
        pacing_bad = (len(non_slide) >= 5) and (pacing_ratio > 2.35 or pacing_ratio < 0.35)

        # 5. Whisper alignment confidence (if supplied from Stage 03)
        mean_conf: Optional[float] = None
        if word_confidences:
            in_c = [p for t, p in word_confidences if n_start - 0.10 <= t <= n_end + 0.10]
            if in_c:
                mean_conf = round(float(np.mean(in_c)), 3)

        # 6. Independent ASR text cross-check (if supplied)
        asr_heard = ""
        asr_match: Optional[float] = None
        if asr_words:
            heard_toks = [
                w for w, ws, we in asr_words
                if (0.5 * (ws + we) >= n_start - 0.45) and (0.5 * (ws + we) <= n_end + 0.45)
            ]
            if heard_toks:
                asr_heard = " ".join(heard_toks)
                asr_match = round(_text_similarity(phrase_text, asr_heard), 3)

        # Composite Sync Score (0..100)
        score = 100.0
        # Penalize silent/unvoiced placement heavily
        if acoustic_cov < 0.75:
            score -= (0.75 - acoustic_cov) * 85.0
        # Penalize instrumental bleed placement
        if voc_to_other is not None and voc_to_other < 0.35 and v_mean < silence_thresh * 2.2:
            score -= 35.0
        # Penalize crushed syllables (DTW collapse)
        score -= min(35.0, crushed_ratio * 130.0)
        # Penalize stretched silence-spanning notes
        score -= min(20.0, stretched_count * 12.0)
        # Penalize large onset lag
        abs_lag = abs(onset_lag_ms)
        if abs_lag > 180.0:
            score -= min(22.0, (abs_lag - 180.0) * 0.045)
        # Penalize pacing anomalies
        if pacing_bad:
            score -= 12.0
        # Penalize low Whisper alignment confidence (when available)
        if mean_conf is not None and mean_conf < 0.25:
            score -= min(25.0, (0.25 - mean_conf) * 90.0)
        # Penalize independent ASR mismatch when ASR heard substantial different words
        if asr_match is not None and len(asr_heard.split()) >= 4 and asr_match < 0.42:
            score -= min(24.0, (0.42 - asr_match) * 55.0)

        # Penalize words that sit off from where their own repeat is sung
        p_repeat = [r for r in repeat_issues if min(n_end, r["end_sec"]) - max(n_start, r["start_sec"]) > 0.3 * min(dur, r["end_sec"] - r["start_sec"])]
        repeat_err = max((r["error_sec"] for r in p_repeat), default=0.0)
        if repeat_err:
            score -= min(60.0, 28.0 + 16.0 * repeat_err)

        sync_score = int(round(max(0.0, min(100.0, score))))
        status = "LOCKED" if sync_score >= 76 else ("DRIFT" if sync_score >= 54 else "OFF")

        issues: List[str] = []
        if acoustic_cov < 0.50:
            issues.append(f"low vocal energy ({acoustic_cov:.0%})")
        if voc_to_other is not None and voc_to_other < 0.35 and v_mean < silence_thresh * 2.2:
            issues.append(f"instrumental bleed (voc/oth={voc_to_other:.2f})")
        if crushed_count >= 2 or crushed_ratio >= 0.15:
            issues.append(f"{crushed_count} crushed syllables (<38ms)")
        if stretched_count >= 1:
            issues.append(f"{stretched_count} stretched silent note(s)")
        if abs_lag >= 250.0:
            direction = "late" if onset_lag_ms > 0 else "early"
            issues.append(f"onset {abs_lag:.0f}ms {direction}")
        if repeat_err:
            unsure = " (this copy or its repeat)" if all(r["ambiguous"] for r in p_repeat) else ""
            issues.append(f"words {repeat_err:.1f}s off vs repeated audio{unsure}")
        if pacing_bad:
            issues.append(f"pacing {pacing_ratio:.1f}x median")
        if mean_conf is not None and mean_conf < 0.18:
            issues.append(f"low align conf ({mean_conf:.2f})")
        if asr_match is not None and len(asr_heard.split()) >= 4 and asr_match < 0.38:
            issues.append(f"ASR mismatch ({asr_match:.0%}): heard '{asr_heard[:45]}'")

        entry = {
            "phrase_index": idx + 1,
            "start_sec": round(n_start, 2),
            "end_sec": round(n_end, 2),
            "timestamp_mmss": format_mmss(n_start),
            "text": phrase_text,
            "sync_score": sync_score,
            "status": status,
            "acoustic_coverage": round(acoustic_cov, 3),
            "vocal_rms": round(v_mean, 4),
            "vocal_to_other": voc_to_other,
            "onset_lag_ms": onset_lag_ms,
            "crushed_syllables": crushed_count,
            "stretched_notes": stretched_count,
            "whisper_conf": mean_conf,
            "repeat_error_sec": repeat_err,
            "asr_match": asr_match,
            "asr_heard": asr_heard[:100] if asr_heard else "",
            "issues": issues,
        }
        audited_phrases.append(entry)

        if status == "OFF" or (status == "DRIFT" and issues):
            findings.append(
                {
                    "severity": "warning",
                    "code": "vocal_sync_off" if status == "OFF" else "vocal_sync_drift",
                    "timestamp_sec": round(n_start, 2),
                    "timestamp_mmss": format_mmss(n_start),
                    "track": "PART VOCALS",
                    "message": (
                        f"Vocal sync {status} (score {sync_score}/100 — {', '.join(issues) or 'alignment drift'}) "
                        f"on '{phrase_text[:65]}'."
                    ),
                }
            )

    # Song-wide Early / Mid / Late progressive drift check
    n_p = len(audited_phrases)
    early_mid_late: Dict[str, Dict[str, Any]] = {}
    if n_p >= 3:
        t1 = max(1, n_p // 3)
        t2 = max(t1 + 1, (2 * n_p) // 3)
        thirds = [("early", audited_phrases[:t1]), ("mid", audited_phrases[t1:t2]), ("late", audited_phrases[t2:])]
        for label, grp in thirds:
            if grp:
                early_mid_late[label] = {
                    "phrase_count": len(grp),
                    "mean_sync_score": round(float(np.mean([p["sync_score"] for p in grp])), 1),
                    "mean_onset_lag_ms": round(float(np.mean([p["onset_lag_ms"] for p in grp])), 1),
                    "crushed_total": sum(int(p["crushed_syllables"]) for p in grp),
                    "off_count": sum(1 for p in grp if p["status"] == "OFF"),
                }
        if "early" in early_mid_late and "late" in early_mid_late:
            drop = early_mid_late["early"]["mean_sync_score"] - early_mid_late["late"]["mean_sync_score"]
            lag_shift = abs(early_mid_late["late"]["mean_onset_lag_ms"] - early_mid_late["early"]["mean_onset_lag_ms"])
            if drop >= 16.0 or lag_shift >= 240.0:
                late_first = audited_phrases[t2]
                findings.append(
                    {
                        "severity": "warning",
                        "code": "progressive_vocal_drift",
                        "timestamp_sec": late_first["start_sec"],
                        "timestamp_mmss": late_first["timestamp_mmss"],
                        "track": "PART VOCALS",
                        "message": (
                            f"Progressive vocal drift toward ending: Early sync={early_mid_late['early']['mean_sync_score']:.0f}/100 "
                            f"vs Late sync={early_mid_late['late']['mean_sync_score']:.0f}/100 "
                            f"(lag shift {lag_shift:.0f}ms)."
                        ),
                    }
                )

    # Scan for uncovered active singing spans (missing verses/choruses/endings!)
    real_spans = _detect_real_singing_spans(env_times, env_rms, silence_thresh, other_rms=other_rms, min_span_sec=1.8)
    uncovered_spans: List[Dict[str, Any]] = []
    for sp_s, sp_e, sp_rms, sp_ratio in real_spans:
        sp_dur = max(0.1, sp_e - sp_s)
        covered = 0.0
        for p in audited_phrases:
            ov = min(sp_e, p["end_sec"]) - max(sp_s, p["start_sec"])
            if ov > 0:
                covered += ov
        cov_frac = min(1.0, covered / sp_dur)
        if cov_frac < 0.25 and sp_dur >= 2.2:
            uncovered_spans.append(
                {
                    "start_sec": round(sp_s, 2),
                    "end_sec": round(sp_e, 2),
                    "timestamp_mmss": format_mmss(sp_s),
                    "duration_sec": round(sp_dur, 1),
                    "vocal_rms": round(sp_rms, 4),
                    "coverage": round(cov_frac, 3),
                }
            )
            findings.append(
                {
                    "severity": "warning",
                    "code": "uncovered_singing_span",
                    "timestamp_sec": round(sp_s, 2),
                    "timestamp_mmss": format_mmss(sp_s),
                    "track": "PART VOCALS",
                    "message": (
                        f"Active singing detected ({format_mmss(sp_s)}–{format_mmss(sp_e)}, {sp_dur:.1f}s, "
                        f"rms={sp_rms:.3f}) with only {cov_frac:.0%} charted vocal coverage."
                    ),
                }
            )

    overall_score = int(round(float(np.mean([p["sync_score"] for p in audited_phrases])))) if audited_phrases else 0
    if uncovered_spans:
        overall_score = max(0, overall_score - min(20, 8 * len(uncovered_spans)))
    locked_n = sum(1 for p in audited_phrases if p["status"] == "LOCKED")
    drift_n = sum(1 for p in audited_phrases if p["status"] == "DRIFT")
    off_n = sum(1 for p in audited_phrases if p["status"] == "OFF")

    if overall_score >= 82 and off_n == 0 and not uncovered_spans:
        verdict = "LOCKED"
    elif overall_score >= 66 and off_n <= max(1, n_p // 10):
        verdict = "MINOR DRIFT"
    else:
        verdict = "NEEDS RESYNC"

    return {
        "overall_sync_score": overall_score,
        "verdict": verdict,
        "phrase_count": n_p,
        "locked_phrases": locked_n,
        "drift_phrases": drift_n,
        "off_phrases": off_n,
        "early_mid_late": early_mid_late,
        "uncovered_spans": uncovered_spans,
        "repeat_issues": repeat_issues,
        "phrases": audited_phrases,
        "findings": findings,
    }


def _print_audit_report(slug: str, audit: Dict[str, Any]) -> None:
    print(
        f"\n=== VOCAL ALIGNMENT AUDIT [{slug}] ===\n"
        f"Overall Sync Score: {audit['overall_sync_score']}/100 | Verdict: {audit['verdict']}\n"
        f"Phrases: {audit['phrase_count']} total | {audit['locked_phrases']} LOCKED | "
        f"{audit['drift_phrases']} DRIFT | {audit['off_phrases']} OFF"
    )
    eml = audit.get("early_mid_late") or {}
    if eml:
        parts = [
            f"{k.upper()}={v['mean_sync_score']:.0f}/100 (lag {v['mean_onset_lag_ms']:+.0f}ms, crushed={v['crushed_total']})"
            for k, v in eml.items()
        ]
        print("Progression: " + " | ".join(parts))
    if audit.get("uncovered_spans"):
        print("Uncovered Active Singing:")
        for sp in audit["uncovered_spans"]:
            print(f"  [{sp['timestamp_mmss']}] {sp['start_sec']:.1f}-{sp['end_sec']:.1f}s ({sp['duration_sec']:.1f}s, cov={sp['coverage']:.0%})")
    print("\nPer-Phrase Breakdown:")
    for p in audit.get("phrases", []):
        flag = "OK " if p["status"] == "LOCKED" else ("DRF" if p["status"] == "DRIFT" else "OFF")
        iss = f"  <-- {'; '.join(p['issues'])}" if p.get("issues") else ""
        print(
            f"  [{flag}] P{p['phrase_index']:02d} [{p['timestamp_mmss']}] "
            f"{p['start_sec']:6.2f}-{p['end_sec']:6.2f} score={p['sync_score']:3d} "
            f"cov={p['acoustic_coverage']:4.0%} lag={p['onset_lag_ms']:+5.0f}ms "
            f"| {p['text'][:60]}{iss}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Rigorous Vocal Alignment Auditor for GHWT_Factory")
    parser.add_argument("--song", required=True, help="Song slug in ready_to_edit/")
    parser.add_argument("--config", type=Path, default=None, help="Optional config.yaml path")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to save audit JSON")
    args = parser.parse_args()

    bootstrap_env()
    cfg = load_config(args.config)
    paths = resolve_paths(cfg)
    ready_dir = paths["ready_to_edit"] / args.song
    work_dir = paths["work"] / args.song

    midi_path = ready_dir / "notes.mid"
    if not midi_path.is_file():
        midi_path = work_dir / "vocals.mid"
    vocals_wav = ready_dir / "stems" / "vocals.wav"
    other_wav = ready_dir / "stems" / "other.wav"
    if not midi_path.is_file() or not vocals_wav.is_file():
        print(f"[vocal_audit] Missing MIDI or stems/vocals.wav for '{args.song}'.", file=sys.stderr)
        return 1

    audit = audit_vocal_alignment(
        midi_path,
        vocals_wav,
        other_wav_path=other_wav if other_wav.is_file() else None,
    )
    _print_audit_report(args.song, audit)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
