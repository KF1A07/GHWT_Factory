"""Repeat-structure evidence for vocal alignment.

When a song repeats a lyric line, the vocal recording usually repeats too. Correlating the two
passages gives their true time offset without needing to understand a single word, which works on
vocoded, doubled or buried vocals where Whisper mishears everything.

Used by `03_chart_vocals.py` (repair lines whose repeats disagree) and `vocal_audit.py` (flag them).
"""

from __future__ import annotations

import math
import re
from dataclasses import replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import librosa
import numpy as np
from scipy import signal

FEATURE_SR = 22050
FEATURE_HOP = 512
# Similarity needed before a repeat counts as the same recorded/sung passage
MIN_REPEAT_SIM = 0.50
# Moving a line outside the normal search radius
MIN_FAR_SIM = 0.60
# Inserting a line that lyrics.txt lacks needs stronger proof than moving an existing one
MIN_INSERT_SIM = 0.65
SEARCH_RADIUS_SEC = 4.5
MIN_SLICE_SEC = 3.0

# (words, window start, window end) -> the same words, re-timed
AlignFn = Callable[[List[Any], float, float], List[Any]]


class RepeatFeatures:
    """Timbre + pitch-class frames of a vocal stem, searchable for a repeated passage."""

    def __init__(self, y_mono: np.ndarray, sr: int) -> None:
        y = np.asarray(y_mono, dtype=np.float32)
        if sr != FEATURE_SR:
            g = math.gcd(FEATURE_SR, int(sr))
            y = signal.resample_poly(y, FEATURE_SR // g, int(sr) // g).astype(np.float32)
        self.fps = FEATURE_SR / FEATURE_HOP
        self.duration_sec = len(y) / FEATURE_SR
        if len(y) < FEATURE_SR:
            self.frames = np.zeros((1, 0))
            return
        mel = librosa.feature.melspectrogram(
            y=y, sr=FEATURE_SR, n_fft=2048, hop_length=FEATURE_HOP, n_mels=64, fmin=100, fmax=7000
        )
        mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel, ref=np.max, top_db=60), n_mfcc=20)[1:]
        chroma = librosa.feature.chroma_cqt(y=y, sr=FEATURE_SR, hop_length=FEATURE_HOP)
        n = min(mfcc.shape[1], chroma.shape[1])
        self.frames = np.vstack(
            [self._zscore(mfcc[:, :n]) / math.sqrt(19.0), self._zscore(chroma[:, :n]) / math.sqrt(12.0)]
        )

    @staticmethod
    def _zscore(x: np.ndarray) -> np.ndarray:
        return (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-6)

    def find_lag(
        self, start: float, end: float, expected_lag: float, window: Optional[Tuple[float, float]] = None
    ) -> Tuple[float, float]:
        """Return `(lag_sec, similarity)` of the best copy of [start, end] near `start + expected_lag`.

        `window` replaces the default search radius with an explicit `(earliest, latest)` start time.
        """
        pad = max(0.0, 0.5 * (MIN_SLICE_SEC - (end - start)))
        i0 = max(0, int(round((start - pad) * self.fps)))
        i1 = min(self.frames.shape[1], int(round((end + pad) * self.fps)))
        length = i1 - i0
        if length < int(1.5 * self.fps):
            return expected_lag, 0.0
        query = self.frames[:, i0:i1]
        query = query - query.mean(axis=1, keepdims=True)
        q_norm = float(np.sqrt((query ** 2).sum())) + 1e-9
        centre = i0 + int(round(expected_lag * self.fps))
        radius = int(SEARCH_RADIUS_SEC * self.fps)
        best_lag, best_sim = expected_lag, 0.0
        lo, hi = centre - radius, centre + radius
        if window is not None:
            lo, hi = (i0 + int(round((t - start) * self.fps)) for t in window)
        for j in range(max(0, lo), min(self.frames.shape[1] - length, hi) + 1):
            if abs(j - i0) < length // 2:
                continue  # never match a passage with itself
            cand = self.frames[:, j : j + length]
            cand = cand - cand.mean(axis=1, keepdims=True)
            sim = float((query * cand).sum() / (q_norm * (np.sqrt((cand ** 2).sum()) + 1e-9)))
            if sim > best_sim:
                best_lag, best_sim = (j - i0) / self.fps, sim
        return best_lag, best_sim


def norm_word(text: str) -> str:
    return re.sub(r"[\W_]+", "", (text or "").lower())


def _line_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Typical word offset between two placements, also catching a line with only its first words astray."""
    diff = np.abs(a - b)
    return float(max(np.median(diff), 0.5 * np.max(diff)))


def _group_votes(
    starts: Sequence[np.ndarray],
    ends: Sequence[float],
    features: RepeatFeatures,
    *,
    tolerance_sec: float,
    windows: Optional[Sequence[Tuple[float, float]]] = None,
) -> Tuple[int, List[Optional[float]], List[float]]:
    """Pick the reference copy and return its audio lag to every other copy (None = no audio match).

    `starts[k]` holds the word start times of copy k. The reference is the copy most others agree with,
    then the best audio match, so one misplaced copy cannot drag the correct ones to it. `windows[k]`
    bounds where copy k could be if its charted position turns out to hold different audio.
    """
    best: Optional[Tuple[Tuple[int, float], int, List[Optional[float]], List[float]]] = None
    for r in range(len(starts)):
        t0, t1 = float(starts[r][0]), float(ends[r])
        dur_r = max(0.5, t1 - t0)
        lags: List[Optional[float]] = []
        sims: List[float] = []
        for k in range(len(starts)):
            if k == r:
                lags.append(0.0)
                sims.append(1.0)
                continue
            # Keep copy k's search away from neighbouring copies in the same repeat group
            # so back-to-back repeated lines (A, A, A) never collapse onto a sibling's audio.
            sib_lo = 0.0
            if k > 0:
                prev_s = float(starts[k - 1][0])
                prev_dur = max(1.0, float(ends[k - 1]) - prev_s)
                sib_lo = prev_s + max(0.6, 0.5 * min(dur_r, prev_dur))
            sib_hi = features.duration_sec
            if k + 1 < len(starts):
                next_s = float(starts[k + 1][0])
                next_dur = max(1.0, float(ends[k + 1]) - next_s)
                sib_hi = next_s - max(0.6, 0.5 * min(dur_r, next_dur))

            expected_lag = float(np.median(starts[k] - starts[r]))
            expected_start = t0 + expected_lag
            local_lo = max(expected_start - SEARCH_RADIUS_SEC, sib_lo)
            local_hi = min(expected_start + SEARCH_RADIUS_SEC, sib_hi)
            if local_lo <= local_hi:
                lag, sim = features.find_lag(t0, t1, expected_lag, window=(local_lo, local_hi))
            else:
                lag, sim = expected_lag, 0.0
            needed = MIN_REPEAT_SIM
            if sim < needed and windows is not None:
                wide_lo = max(windows[k][0], sib_lo)
                wide_hi = min(windows[k][1], sib_hi)
                if wide_lo <= wide_hi:
                    lag, sim = features.find_lag(t0, t1, lag, window=(wide_lo, wide_hi))
                    needed = MIN_FAR_SIM
            lags.append(lag if sim >= needed else None)
            sims.append(sim)
        agree = sum(
            1
            for k, lag in enumerate(lags)
            if lag is not None and _line_distance(starts[k] - lag, starts[r]) <= tolerance_sec
        )
        rank = (agree, sum(sim for sim, lag in zip(sims, lags) if lag is not None))
        if best is None or rank > best[0]:
            best = (rank, r, lags, sims)
    assert best is not None
    return best[1], best[2], best[3]


def _starts(line: Sequence[Any]) -> np.ndarray:
    return np.array([w.start_sec for w in line])


def _shift(line: Sequence[Any], delta: float) -> List[Any]:
    return [
        replace(
            w,
            start_sec=w.start_sec + delta,
            end_sec=w.end_sec + delta,
            token_spans=[(t, s + delta, e + delta) for t, s, e in w.token_spans] if w.token_spans else None,
        )
        for w in line
    ]


def _retime(line: Sequence[Any], source: Sequence[Any]) -> List[Any]:
    return [replace(o, start_sec=n.start_sec, end_sec=n.end_sec, token_spans=n.token_spans) for o, n in zip(line, source)]


def _pooled_alignment(
    lines: List[List[Any]],
    keys: Sequence[Tuple[str, ...]],
    copies: Sequence[Tuple[int, float]],
    align: AlignFn,
    duration_sec: float,
) -> Optional[List[Any]]:
    """Locate a disputed line by aligning its whole stanza in many shifted windows over every copy.

    `copies` is `(line index, audio lag)`. One window can lock onto the wrong bar; the median over
    windows and copies does not. Returns the line timed on the clock of lag 0, or None.
    """
    first = [m for m, _ in copies]
    before = after = 0
    while before < 3 and all(m - before - 1 >= 0 for m in first) and len({keys[m - before - 1] for m in first}) == 1:
        before += 1
    while after < 3 and all(m + after + 1 < len(lines) for m in first) and len({keys[m + after + 1] for m in first}) == 1:
        after += 1
    pooled: List[np.ndarray] = []
    for m, lag in copies:
        lo, hi = m - before, m + after
        stanza = [w for ln in lines[lo : hi + 1] for w in ln]
        offset = sum(len(ln) for ln in lines[lo:m])
        t0 = lines[lo - 1][-1].end_sec if lo > 0 else stanza[0].start_sec
        t0 = max(t0, stanza[0].start_sec - 3.0)
        t1 = lines[hi + 1][0].start_sec if hi + 1 < len(lines) else stanza[-1].end_sec + 2.0
        t1 = min(max(t1, stanza[-1].end_sec), stanza[-1].end_sec + 3.0, duration_sec)
        for d0 in (-2.0, -1.0, 0.0, 1.0):
            for d1 in (-0.5, 0.5):
                a, b = max(0.0, t0 + d0), min(duration_sec, t1 + d1)
                if not 2.0 < b - a < 29.0:
                    continue
                got = align(stanza, a, b)
                if len(got) == len(stanza):
                    part = got[offset : offset + len(lines[m])]
                    pooled.append(np.array([[w.start_sec - lag, w.end_sec - lag] for w in part]))
    if len(pooled) < 4:
        return None
    med = np.median(np.stack(pooled), axis=0)
    st = np.maximum.accumulate(med[:, 0])
    return [
        replace(w, start_sec=float(s), end_sec=float(max(e, s + 0.05)), token_spans=None)
        for w, s, e in zip(lines[copies[0][0]], st, med[:, 1])
    ]


def _repair_pass(
    lines: List[List[Any]],
    keys: Sequence[Tuple[str, ...]],
    features: RepeatFeatures,
    align: Optional[AlignFn],
    tolerance_sec: float,
) -> Tuple[List[List[Any]], Dict[Tuple[int, int], float], Dict[int, float]]:
    """One round of voting. Returns `(lines, audio lag between line pairs, similarity of moved lines)`."""
    groups: Dict[Tuple[str, ...], List[int]] = {}
    for i, key in enumerate(keys):
        if len(key) >= 3:
            groups.setdefault(key, []).append(i)
    links: Dict[Tuple[int, int], float] = {}
    moved: Dict[int, float] = {}
    out = list(lines)
    for members in groups.values():
        if len(members) < 2:
            continue
        # A line can only have slipped inside the open gap between its neighbours in sung order
        windows: List[Tuple[float, float]] = []
        for m in members:
            cur_dur = max(0.5, lines[m][-1].end_sec - lines[m][0].start_sec)
            if m > 0:
                prev_s = lines[m - 1][0].start_sec
                prev_e = lines[m - 1][-1].end_sec
                w_lo = max(prev_s + 0.5, prev_e - 0.5)
            else:
                w_lo = 0.0
            if m + 1 < len(lines):
                next_s = lines[m + 1][0].start_sec
                w_hi = next_s - max(0.5, 0.5 * cur_dur)
            else:
                w_hi = features.duration_sec
            windows.append((w_lo, w_hi))
        ref, lags, sims = _group_votes(
            [_starts(lines[m]) for m in members],
            [lines[m][-1].end_sec for m in members],
            features,
            tolerance_sec=tolerance_sec,
            windows=windows,
        )
        usable = [(k, float(lag)) for k, lag in enumerate(lags) if lag is not None]
        for k, lag_k in usable:
            for o, lag_o in usable:
                if o != k:
                    links[(members[o], members[k])] = lag_k - lag_o
        # Every copy votes for where the line sits, expressed on the reference copy's clock
        votes = {k: _starts(lines[members[k]]) - lag for k, lag in usable}
        agree = sum(1 for v in votes.values() if _line_distance(v, votes[ref]) <= tolerance_sec)
        if len(usable) < 2 or agree == len(usable):
            continue
        truth: Optional[List[Any]] = lines[members[ref]]
        if agree < 2:
            truth = None
            if align is not None:
                truth = _pooled_alignment(
                    lines, keys, [(members[k], lag) for k, lag in usable], align, features.duration_sec
                )
            if truth is None:
                best = max(usable, key=lambda kl: float(np.mean([w.confidence for w in lines[members[kl[0]]]])))
                truth = _shift(lines[members[best[0]]], -best[1])
        proposed: Dict[int, List[Any]] = {}
        for k, lag in usable:
            if agree >= 2 and _line_distance(votes[k], _starts(truth)) <= tolerance_sec:
                continue
            target = _shift(truth, lag)
            if target[0].start_sec >= 0 and target[-1].end_sec <= features.duration_sec:
                proposed[k] = _retime(lines[members[k]], target)

        if not proposed:
            continue

        def _planned_span(line_idx: int, group_pos: Optional[int] = None) -> Tuple[float, float]:
            ln = proposed[group_pos] if group_pos is not None and group_pos in proposed else out[line_idx]
            return float(ln[0].start_sec), float(ln[-1].end_sec)

        # Reject moves that would collide with, overtake, or sandwich a sibling copy in this group.
        resolving = True
        while resolving:
            resolving = False
            for k in list(proposed.keys()):
                ks, ke = _planned_span(members[k], k)
                k_dur = max(0.1, ke - ks)
                for o in range(len(members)):
                    if o == k:
                        continue
                    os_, oe = _planned_span(members[o], o)
                    o_dur = max(0.1, oe - os_)
                    overlap = min(ke, oe) - max(ks, os_)
                    wrong_order = (k < o and ks >= os_ - 0.35) or (k > o and ks <= os_ + 0.35)
                    heavy_overlap = overlap > 0.35 * min(k_dur, o_dur)
                    if wrong_order or heavy_overlap:
                        if o not in proposed:
                            proposed.pop(k, None)
                        else:
                            dist_k = _line_distance(_starts(proposed[k]), _starts(lines[members[k]]))
                            dist_o = _line_distance(_starts(proposed[o]), _starts(lines[members[o]]))
                            drop = k if (dist_k, -sims[k]) >= (dist_o, -sims[o]) else o
                            proposed.pop(drop, None)
                        resolving = True
                        break
                if resolving:
                    break

        # Never jump across or crush an immediate neighbouring line in sung order.
        member_pos = {m: idx for idx, m in enumerate(members)}
        for k in list(proposed.keys()):
            m = members[k]
            ks, ke = _planned_span(m, k)
            if m > 0:
                ps, pe = _planned_span(m - 1, member_pos.get(m - 1))
                p_dur = max(0.1, pe - ps)
                if ks < ps + 0.25 or (pe - ks) > 0.45 * p_dur:
                    proposed.pop(k, None)
                    continue
            if m + 1 < len(out):
                ns, ne = _planned_span(m + 1, member_pos.get(m + 1))
                n_dur = max(0.1, ne - ns)
                if ke > ne - 0.25 or (ke - ns) > 0.45 * n_dur:
                    proposed.pop(k, None)
                    continue

        for k, target_line in proposed.items():
            out[members[k]] = target_line
            moved[members[k]] = sims[k]
    return out, links, moved


def repair_repeated_lines(
    words: List[Any],
    features: RepeatFeatures,
    *,
    align: Optional[AlignFn] = None,
    tolerance_sec: float = 0.5,
) -> Tuple[List[Any], List[Dict[str, Any]]]:
    """Move lines whose timing contradicts their own repeats, and restore repeats missing from lyrics.txt.

    `words` are `TimedWord`s in sung order. `align(words, start_sec, end_sec)` force-aligns words inside
    a window and settles cases where no two copies agree; without it word confidence decides.
    Returns `(words, changes)`, each change being `{kind, time_sec, shift_sec, text, similarity}`.
    """
    lines: List[List[Any]] = []
    for w in words:
        if lines and lines[-1][0].line_index == w.line_index:
            lines[-1].append(w)
        else:
            lines.append([w])
    keys = [tuple(norm_word(w.text) for w in ln) for ln in lines]

    # Repeat: a line can be blocked from its true place until a misplaced neighbour has moved
    fixed, links, similarity = list(lines), {}, {}
    for _ in range(4):
        fixed, links, moved = _repair_pass(fixed, keys, features, align, tolerance_sec)
        similarity.update(moved)
        if not moved:
            break

    changes: List[Dict[str, Any]] = [
        {
            "kind": "moved",
            "time_sec": fixed[i][0].start_sec,
            "shift_sec": float(np.median(_starts(fixed[i]) - _starts(lines[i]))),
            "text": " ".join(w.text for w in fixed[i]),
            "similarity": sim,
        }
        for i, sim in similarity.items()
        if _line_distance(_starts(fixed[i]), _starts(lines[i])) > 0.1
    ]

    # A copy of a line may be sung but absent from lyrics.txt: its successor repeats elsewhere, and the
    # gap before the successor holds the same audio as the line that precedes it elsewhere.
    next_index = 1 + max((int(w.line_index) for w in words), default=0)
    out: List[List[Any]] = []
    for i, ln in enumerate(fixed):
        for (a, b), lag in links.items():
            if b != i or a == 0 or i == 0 or keys[a - 1] == keys[i - 1] or len(keys[a - 1]) < 3:
                continue
            source = fixed[a - 1]
            if fixed[a][0].start_sec - source[-1].end_sec > 1.0:
                continue
            copy = _shift(source, lag)
            if copy[0].start_sec < fixed[i - 1][-1].end_sec - 0.05 or copy[-1].end_sec > ln[0].start_sec + 0.35:
                continue
            found, sim = features.find_lag(source[0].start_sec, source[-1].end_sec, lag)
            if sim < MIN_INSERT_SIM or abs(found - lag) > 0.15:
                continue
            copy = [replace(w, line_index=next_index, section=ln[0].section) for w in copy]
            next_index += 1
            out.append(copy)
            changes.append(
                {
                    "kind": "inserted",
                    "time_sec": copy[0].start_sec,
                    "shift_sec": 0.0,
                    "text": " ".join(w.text for w in copy),
                    "similarity": sim,
                }
            )
            break
        out.append(ln)

    # Vocals are monophonic: where moved lines now overlap, the earlier line yields its tail.
    flat = [w for ln in out for w in ln]
    for prev, cur in zip(flat, flat[1:]):
        if prev.end_sec > cur.start_sec:
            prev.end_sec = max(prev.start_sec, cur.start_sec)
    for idx in range(1, len(flat)):
        if flat[idx].start_sec < flat[idx - 1].start_sec + 0.05:
            floor = flat[idx - 1].start_sec + 0.05
            flat[idx] = replace(flat[idx], start_sec=floor, end_sec=max(flat[idx].end_sec, floor + 0.05), token_spans=None)
    return flat, sorted(changes, key=lambda c: c["time_sec"])


def find_repeat_mismatches(
    words: Sequence[Tuple[str, float, float]],
    features: RepeatFeatures,
    *,
    window: int = 6,
    min_error_sec: float = 0.6,
) -> List[Dict[str, Any]]:
    """Find charted passages whose repeats sit at a different offset than the audio itself repeats.

    `words` is `(text, start_sec, end_sec)` read back from the chart. With three or more copies the
    outlier is blamed; with two, both are reported because the audio cannot say which one is wrong.
    """
    toks = [norm_word(w[0]) for w in words]
    grams: Dict[Tuple[str, ...], List[int]] = {}
    for i in range(len(toks) - window + 1):
        grams.setdefault(tuple(toks[i : i + window]), []).append(i)

    covered: set[int] = set()
    issues: List[Dict[str, Any]] = []
    for i in range(len(toks) - window + 1):
        starts: List[int] = []
        for s in grams[tuple(toks[i : i + window])]:
            if not starts or s >= starts[-1] + window:
                starts.append(s)
        if len(starts) < 2 or any(x in covered for s in starts for x in range(s, s + window)):
            continue
        covered.update(x for s in starts for x in range(s, s + window))
        spans = [(words[s][1], words[s + window - 1][2]) for s in starts]
        if any(e - s0 > 15.0 for s0, e in spans):
            continue
        _, lags, sims = _group_votes(
            [np.array([words[s + d][1] for d in range(window)]) for s in starts],
            [e for _, e in spans],
            features,
            tolerance_sec=min_error_sec,
        )
        usable = [k for k, lag in enumerate(lags) if lag is not None]
        if len(usable) < 2:
            continue
        clocks = {k: np.array([words[starts[k] + d][1] for d in range(window)]) - float(lags[k] or 0.0) for k in usable}

        def _err(a: int, b: int) -> float:
            return float(np.median(np.abs(clocks[a] - clocks[b])))

        centre = min(usable, key=lambda k: sum(min(_err(k, o), 1.0) for o in usable))
        for k in usable:
            error = _err(k, centre)
            if error < min_error_sec:
                continue
            for blamed in ([k] if len(usable) > 2 else [centre, k]):
                issues.append(
                    {
                        "start_sec": spans[blamed][0],
                        "end_sec": spans[blamed][1],
                        "error_sec": round(error, 2),
                        "similarity": round(sims[k], 2),
                        "ambiguous": len(usable) == 2,
                        "text": " ".join(words[starts[blamed] + d][0] for d in range(window)),
                    }
                )
    return sorted(issues, key=lambda x: x["start_sec"])
