"""Measure how well a finished chart matches the recording, part by part.

The charter (stage 02) and the beat tracker (stage 01) must not grade their own work, so nothing here
calls them or `librosa.onset` / `librosa.beat` / a CQT. Attacks come from a separate fine-grained
(~6 ms) spectral-rise curve, and every result is compared with what random placement would score on
the same audio. Where the audio gives no evidence the part is reported as "could not verify"
instead of getting a made-up number.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mido
import numpy as np
import soundfile as sf
from scipy import ndimage, signal

from scripts.common import TempoGrid, format_mmss
from scripts.validate_midi import _build_tick_to_sec_converter
from scripts.vocal_audit import audit_vocal_alignment

SR = 22050
HOP = 128
FPS = SR / HOP
# Half-width of the slot a note may take around an attack
NOTE_WINDOW_SEC = 0.03
# Largest steady "ahead of / behind the beat" offset accepted as playing feel
FEEL_SEC = 0.045


# ---------------------------------------------------------------------------
# Audio evidence
# ---------------------------------------------------------------------------


def load_mono(path: Path) -> np.ndarray:
    """Stem as mono float32 at 22050 Hz (empty array if the file is missing)."""
    if not path.is_file():
        return np.zeros(0, dtype=np.float32)
    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = y.mean(axis=1)
    if sr != SR:
        g = math.gcd(SR, int(sr))
        mono = signal.resample_poly(mono, SR // g, int(sr) // g)
    return np.asarray(mono, dtype=np.float32)


class AttackEvidence:
    """Where a recording has note attacks: a rise curve, its local rank, and distinct peaks."""

    def __init__(self, y: np.ndarray, *, fmin: float = 60.0, fmax: float = 9000.0, n_fft: int = 1024) -> None:
        self.duration_sec = len(y) / SR
        n = 1 + len(y) // HOP
        self.rise = np.zeros(n)
        self.rank = np.full(n, 0.5)
        self.peak_times = np.zeros(0)
        self.peak_weights = np.zeros(0)
        self.active = np.zeros(n, dtype=bool)
        if len(y) < SR or float(np.max(np.abs(y))) < 1e-3:
            return
        _, _, z = signal.stft(y, SR, nperseg=n_fft, noverlap=n_fft - HOP, boundary="zeros", padded=True)
        mag = np.abs(z)[:, :n]
        freqs = np.fft.rfftfreq(n_fft, 1 / SR)
        edges = np.unique(np.searchsorted(freqs, np.geomspace(fmin, min(fmax, SR / 2 - 200), 37)))
        bands = np.stack([mag[a:b].mean(axis=0) for a, b in zip(edges[:-1], edges[1:]) if b > a])
        level = np.sqrt((bands**2).mean(axis=0))
        loud = float(np.percentile(level, 95))
        self.active = ndimage.uniform_filter1d(level, int(0.4 * FPS)) > 0.06 * loud
        logb = np.log1p(bands / (0.02 * loud + 1e-9))
        # Compare with ~20 ms earlier, widened by one band so vibrato is not mistaken for an attack
        lag = 4
        earlier = ndimage.maximum_filter1d(logb, 3, axis=0)
        rise = np.zeros(logb.shape[1])
        rise[lag:] = np.maximum(logb[:, lag:] - earlier[:, :-lag], 0.0).mean(axis=0)
        # The rise peaks as the attack enters the window; put it back on the attack (checked with clicks)
        rise = np.roll(rise, int(round((0.57 * n_fft / 2 / SR) * FPS)) - lag // 2)
        self.rise = np.zeros(n)
        self.rise[: min(n, len(rise))] = rise[:n]
        self.rise = ndimage.gaussian_filter1d(self.rise, 1.0)
        wide = ndimage.maximum_filter1d(self.rise, 2 * int(NOTE_WINDOW_SEC * FPS) + 1)
        self.rank = _local_rank(wide)
        idx, _ = signal.find_peaks(self.rise, distance=int(0.06 * FPS))
        if len(idx):
            floor = ndimage.median_filter(self.rise[::4], int(3.0 * FPS / 4) | 1)
            floor = np.interp(np.arange(n), np.arange(len(floor)) * 4, floor)
            top = float(np.percentile(self.rise[idx], 95))
            keep = (self.rise[idx] > 3.0 * floor[idx] + 0.10 * top) & self.active[idx]
            self.peak_times = idx[keep] / FPS
            self.peak_weights = self.rise[idx[keep]]

    def at(self, times: np.ndarray, shift: float = 0.0) -> np.ndarray:
        i = np.clip(np.round((np.asarray(times) + shift) * FPS).astype(int), 0, len(self.rank) - 1)
        return self.rank[i]

    def best_times(self, count: int) -> np.ndarray:
        """The `count` most attack-like moments, at least 60 ms apart."""
        idx, _ = signal.find_peaks(self.rise, distance=int(0.06 * FPS))
        idx = idx[self.active[idx]] if self.active[idx].any() else idx
        return np.sort(idx[np.argsort(-self.rank[idx])[:count]]) / FPS

    @property
    def clarity(self) -> float:
        """Share of the active time explained by distinct attacks: near 0 for pads, higher for plucks."""
        act = self.rise[self.active]
        if len(act) < 10:
            return 0.0
        s = np.sort(act)
        k = max(1, len(s) // 10)
        return float(s[-k:].sum() / (s.sum() + 1e-9))


def _local_rank(x: np.ndarray, span_sec: float = 8.0) -> np.ndarray:
    """Percentile (0..1) of every value among its neighbours, so 0.5 is chance in loud and quiet parts alike."""
    half = int(span_sec / 2 * FPS)
    step = max(1, half // 4)
    out = np.zeros(len(x))
    for a in range(0, len(x), step):
        b = min(len(x), a + step)
        ref = np.sort(x[max(0, a - half) : min(len(x), b + half)])
        lo = np.searchsorted(ref, x[a:b], side="left")
        hi = np.searchsorted(ref, x[a:b], side="right")
        out[a:b] = 0.5 * (lo + hi) / len(ref)
    return out


# ---------------------------------------------------------------------------
# Chart reading
# ---------------------------------------------------------------------------


def read_part_notes(midi_path: Path, part: str) -> List[Tuple[float, float, Tuple[int, ...]]]:
    """Expert notes of a part as `(start_sec, end_sec, lanes)`; a chord is one entry."""
    mid = mido.MidiFile(str(midi_path), charset="latin-1")
    to_sec = _build_tick_to_sec_converter(mid)
    for track in mid.tracks:
        if (track.name or "").strip().upper() != part:
            continue
        tick, open_at, found = 0, {}, {}
        for msg in track:
            tick += msg.time
            if msg.type not in ("note_on", "note_off") or not 96 <= msg.note <= 100:
                continue
            if msg.type == "note_on" and msg.velocity > 0:
                open_at[msg.note] = tick
            elif msg.note in open_at:
                start = open_at.pop(msg.note)
                end, lanes = found.get(start, (0, ()))
                found[start] = (max(end, tick), lanes + (msg.note - 96,))
        return [(float(to_sec(s)), float(to_sec(e)), tuple(sorted(l))) for s, (e, l) in sorted(found.items())]
    return []


# ---------------------------------------------------------------------------
# Raw measurements
# ---------------------------------------------------------------------------


def measure_grid(grid: TempoGrid, drums: AttackEvidence, window_sec: float = 10.0) -> Dict[str, Any]:
    """How well the chart's beat lines carry the real drum hits, window by window.

    `lock` is 1.0 when the chart's grid is as tight and as centred as the best steady grid that could
    be laid over the same ten seconds, so loose drumming is not blamed on the chart.
    """
    t, w = drums.peak_times, np.sqrt(drums.peak_weights)
    windows: List[Dict[str, Any]] = []
    for a in np.arange(0.0, max(0.0, drums.duration_sec - window_sec / 2), window_sec):
        sel = (t >= a) & (t < a + window_sec)
        if sel.sum() < 10:
            continue
        beats = np.array([_sec_to_tick_float(grid, x) for x in t[sel]]) / grid.tpb
        beat_sec = 60.0 / _bpm_at(grid, a + window_sec / 2)
        focus, off, triple = _grid_focus(beats, w[sel])
        possible = _possible_focus(t[sel], w[sel], beat_sec)
        off_ms = off * beat_sec * 1000.0
        centred = float(np.clip(1.0 - (abs(off_ms) - 12.0) / 30.0, 0.0, 1.0))
        windows.append(
            {
                "t": float(a),
                "possible": possible,
                "lock": float(min(1.0, focus * centred / max(possible, 1e-6))),
                "off_ms": float(off_ms),
                "triple": triple,
            }
        )
    usable = [x for x in windows if x["possible"] >= 0.30]
    out: Dict[str, Any] = {"windows": windows, "verifiable": len(usable) / len(windows) if windows else 0.0}
    if usable:
        out["lock"] = float(np.mean([x["lock"] for x in usable]))
        out["offset_ms"] = float(np.median([x["off_ms"] for x in usable]))
        out["triple_share"] = float(np.mean([x["triple"] for x in usable]))
        out["bad_spots"] = [x["t"] for x in usable if x["lock"] < 0.5]
    return out


def _phase(beats: np.ndarray, w: np.ndarray, division: float) -> complex:
    return complex(np.sum(w * np.exp(2j * np.pi * division * beats)) / w.sum())


def _grid_focus(beats: np.ndarray, w: np.ndarray) -> Tuple[float, float, bool]:
    """`(focus 0..1, offset in beats, hits fit only a 3-way split of the beat)` for a given beat clock."""
    chance = 1.0 / math.sqrt(len(beats))
    adj = lambda z: max(0.0, (abs(z) - chance) / (1.0 - chance))  # noqa: E731
    one, four, three = (_phase(beats, w, d) for d in (1, 4, 3))
    straight = adj(four)
    # A real shuffle still has hits on the beat itself; without them the beat clock runs at 2/3 speed
    shuffle = min(adj(three), 1.5 * adj(one))
    if shuffle > straight:
        return shuffle, float(np.angle(three) / (2 * np.pi * 3)), False
    return straight, float(np.angle(four) / (2 * np.pi * 4)), adj(three) > max(0.25, 1.5 * straight) and adj(one) < 0.2


def _possible_focus(t: np.ndarray, w: np.ndarray, beat_sec: float) -> float:
    """Focus of the best steady grid near this tempo (also at 2/3 and 3/2 of it)."""
    chance = 1.0 / math.sqrt(len(t))
    rel = t - t[0]
    best = 0.0
    for ratio in (1.0, 1.5, 2.0 / 3.0):
        rates = np.linspace(0.97, 1.03, 61) * ratio / beat_sec
        z = np.abs(np.exp(2j * np.pi * 4 * np.outer(rates, rel)) @ w) / w.sum()
        best = max(best, float(z.max()))
    # Sixty tries always find something; 1.6x chance is what random hits reach
    floor = min(0.9, 1.6 * chance)
    return max(0.0, (best - floor) / (1.0 - floor))


def _sec_to_tick_float(grid: TempoGrid, sec: float) -> float:
    t0, tick0, bpm = grid.anchors[0]
    for a_t, a_tick, a_bpm in grid.anchors:
        if sec < a_t:
            break
        t0, tick0, bpm = a_t, a_tick, a_bpm
    return tick0 + (sec - t0) * bpm / 60.0 * grid.tpb


def _bpm_at(grid: TempoGrid, sec: float) -> float:
    bpm = grid.anchors[0][2]
    for a_t, _, a_bpm in grid.anchors:
        if sec < a_t:
            break
        bpm = a_bpm
    return float(bpm)


def measure_notes(notes: Sequence[Tuple[float, float, Tuple[int, ...]]], ev: AttackEvidence) -> Dict[str, Any]:
    """Compare note starts with the recording's attacks; 0 = random placement, 1 = as good as this audio allows.

    `on_attack`: do notes sit where something is struck?  `found`: do the clear attacks have a note?
    """
    starts = np.array([n[0] for n in notes])
    out: Dict[str, Any] = {"notes": len(starts), "attacks": len(ev.peak_times), "clarity": round(ev.clarity, 3)}
    if len(starts) < 8 or len(ev.peak_times) < 8:
        return out
    # A player may sit steadily ahead of or behind the drums the grid follows. That one constant offset
    # is feel, not a charting error; drifting notes gain nothing from it.
    feel = np.arange(-FEEL_SEC, FEEL_SEC + 1e-6, 0.015)
    hits = [float(ev.at(starts, d).mean()) for d in feel]
    offset = float(feel[int(np.argmax(hits))])
    out["feel_ms"] = int(round(1000 * offset))
    starts = starts + offset
    # The best this many notes could do on this audio; more notes than attacks is no excuse for a lower bar
    best = float(ev.at(ev.best_times(min(len(starts), len(ev.peak_times)))).mean())
    out["on_attack"] = float(np.clip((max(hits) - 0.51) / max(0.05, best - 0.51), 0.0, 1.0))
    shifted = [0.31, 0.77, 1.13, -0.59, -1.37, 1.91]
    found = _weighted_near(ev.peak_times, ev.peak_weights, starts)
    chance = float(np.mean([_weighted_near(ev.peak_times, ev.peak_weights, starts + d) for d in shifted]))
    out["found"] = float(np.clip((found - chance) / max(0.05, 1.0 - chance), 0.0, 1.0))
    a, b = out["on_attack"], out["found"]
    out["match"] = 2 * a * b / (a + b) if a + b > 0 else 0.0
    return out


def _nearest_gap(times: np.ndarray, ref: np.ndarray) -> np.ndarray:
    i = np.searchsorted(ref, times)
    last = len(ref) - 1
    return np.minimum(np.abs(times - ref[np.clip(i - 1, 0, last)]), np.abs(times - ref[np.clip(i, 0, last)]))


def _weighted_near(times: np.ndarray, weights: np.ndarray, ref: np.ndarray, tol: float = 0.05) -> float:
    return float(((_nearest_gap(times, ref) <= tol) * weights).sum() / weights.sum())


def measure_sustains(notes: Sequence[Tuple[float, float, Tuple[int, ...]]], y: np.ndarray) -> Dict[str, Any]:
    """Share of held notes whose own struck pitches really ring that long (linear-frequency STFT).

    The charter measures sustains with a similar idea on a constant-Q spectrum, so this is an
    independent measurement but not an independent definition of "ringing".
    """
    out = {"held": 0, "held_ok": 0, "too_long": 0, "too_short": 0, "nothing_struck": 0, "missed": 0, "gaps": 0}
    if len(notes) < 8 or len(y) < SR:
        return out
    hop, n_fft = 512, 4096
    _, _, z = signal.stft(y, SR, nperseg=n_fft, noverlap=n_fft - hop, boundary="zeros", padded=True)
    freqs = np.fft.rfftfreq(n_fft, 1 / SR)
    spec = np.abs(z)[(freqs > 40) & (freqs < 3000)]
    fps = SR / hop
    ends = [n[0] for n in notes[1:]] + [len(y) / SR]
    for (start, end, _), nxt in zip(notes, ends):
        held = end - start
        if held < 0.45 and nxt - start <= 0.7:
            continue
        a, b = int(round(start * fps)), int(round(nxt * fps)) + 1
        before = spec[:, max(0, a - 10) : max(1, a - 3)].mean(axis=1)
        after = spec[:, a + 2 : a + 9]
        if after.shape[1] == 0:
            continue
        after = after.mean(axis=1)
        gain = np.maximum(after - before, 0.0)
        top = np.argsort(-gain)[:12]
        w = gain[top]
        if w[0] <= 1e-9:
            continue
        fresh = float(gain.sum() / (after.sum() + 1e-9))
        level = w @ np.maximum(spec[top, a:b] - before[top, None], 0.0) / float(w @ w)
        level = np.convolve(level, np.ones(5) / 5, mode="same")
        low = np.flatnonzero(level[8:] < 0.25)
        ring = (low[0] + 8) / fps if len(low) else nxt - start
        if held < 0.45:
            out["gaps"] += 1
            out["missed"] += int(fresh >= 0.35 and ring >= 0.6)
            continue
        out["held"] += 1
        if fresh < 0.25:
            out["nothing_struck"] += 1
        elif held > ring + 0.2:
            out["too_long"] += 1
        elif held < ring - 0.35 and nxt - start > held + 0.35:
            out["too_short"] += 1
        else:
            out["held_ok"] += 1
    return out


def weak_spots(notes: Sequence[Tuple[float, float, Tuple[int, ...]]], ev: AttackEvidence, span: float = 20.0) -> List[float]:
    """Start times of ~20 s stretches whose notes sit on attacks no better than chance would."""
    starts = np.array([n[0] for n in notes])
    spots = []
    for a in np.arange(0.0, ev.duration_sec, span):
        here = starts[(starts >= a) & (starts < a + span)]
        peaks = int(((ev.peak_times >= a) & (ev.peak_times < a + span)).sum())
        if len(here) >= 10 and peaks >= 10:
            hit = max(float(ev.at(here, d).mean()) for d in np.arange(-FEEL_SEC, FEEL_SEC + 1e-6, 0.015))
            if hit < 0.58:
                spots.append(float(a))
    return spots


# ---------------------------------------------------------------------------
# Verdicts
# ---------------------------------------------------------------------------

INSTRUMENTS = {"guitar": "PART GUITAR", "bass": "PART BASS", "drums": "PART DRUMS"}
# Below this, attacks do not stand out from the background (pads and hiss measure 0.19-0.25)
MIN_CLARITY = 0.27
MIN_ATTACKS_PER_SEC = 0.3
MIN_STEM_RMS = 0.004


class SongEvidence:
    """Everything measured from a song's stems, computed once and shared by all chart versions."""

    def __init__(self, stems_dir: Path) -> None:
        self.stems_dir = stems_dir
        self._audio: Dict[str, np.ndarray] = {}
        self._attacks: Dict[str, AttackEvidence] = {}

        # Load stems and construct AttackEvidence in parallel (STFT & scipy filters release the GIL)
        raw_stems = ("drums", "guitar", "other", "bass", "song")
        with ThreadPoolExecutor(max_workers=4) as pool:
            load_futs = {name: pool.submit(load_mono, stems_dir / f"{name}.wav") for name in raw_stems}
            raw = {name: fut.result() for name, fut in load_futs.items()}

            self._audio["drums"] = raw["drums"]
            self._audio["bass"] = raw["bass"]
            self._audio["other"] = raw["other"]
            self._audio["song"] = raw["song"]
            gtr_loaded = [y for y in (raw["guitar"], raw["other"]) if len(y)]
            n_gtr = min((len(y) for y in gtr_loaded), default=0)
            self._audio["guitar"] = np.sum([y[:n_gtr] for y in gtr_loaded], axis=0) if gtr_loaded else np.zeros(0, np.float32)

            attack_specs = [
                ("drums", 60.0, 9000.0),
                ("guitar", 60.0, 9000.0),
                ("bass", 80.0, 5000.0),
                ("song", 60.0, 9000.0),
            ]
            att_futs = {
                part: pool.submit(AttackEvidence, self._audio[part], fmin=fmin, fmax=fmax)
                for part, fmin, fmax in attack_specs
            }
            for part, fut in att_futs.items():
                self._attacks[part] = fut.result()

    def audio(self, part: str) -> np.ndarray:
        """Signal a part is judged against; guitar is judged on guitar + keys, whichever source it plays."""
        if part not in self._audio:
            if part == "guitar":
                loaded = [load_mono(self.stems_dir / f"{n}.wav") for n in ("guitar", "other")]
                loaded = [y for y in loaded if len(y)]
                n = min((len(y) for y in loaded), default=0)
                self._audio[part] = np.sum([y[:n] for y in loaded], axis=0) if loaded else np.zeros(0, np.float32)
            else:
                self._audio[part] = load_mono(self.stems_dir / f"{part}.wav")
        return self._audio[part]

    def attacks(self, part: str) -> AttackEvidence:
        if part not in self._attacks:
            band = {"bass": (80.0, 5000.0)}.get(part, (60.0, 9000.0))
            self._attacks[part] = AttackEvidence(self.audio(part), fmin=band[0], fmax=band[1])
        return self._attacks[part]

    def can_judge(self, part: str) -> bool:
        y, ev = self.audio(part), self.attacks(part)
        if not len(y) or float(np.sqrt(np.mean(y**2))) < MIN_STEM_RMS:
            return False
        return ev.clarity >= MIN_CLARITY and len(ev.peak_times) >= MIN_ATTACKS_PER_SEC * ev.duration_sec


def _verdict(score: Optional[float], good: float, fair: float) -> str:
    if score is None:
        return "unverified"
    return "good" if score >= good else ("fair" if score >= fair else "poor")


def assess_timing(tempo_meta: Dict[str, Any], evidence: SongEvidence) -> Dict[str, Any]:
    """Score the beat grid 0-100 on whichever recording (drums, else full mix) allows the firmest answer."""
    grid = TempoGrid(tempo_meta)
    best: Dict[str, Any] = {"verifiable": 0.0}
    for source, window in (("drums", 10.0), ("drums", 20.0), ("song", 10.0)):
        got = measure_grid(grid, evidence.attacks(source), window)
        if got.get("lock") is not None and got["verifiable"] > best["verifiable"] + 0.1:
            best = {**got, "source": source}
        if best["verifiable"] >= 0.7:
            break
    if "lock" not in best:
        return {"score": None, "confidence": "none", "verdict": "unverified", "spots": [], "triple_share": 0.0}
    score = round(100 * best["lock"])
    return {
        "score": score,
        "confidence": "high" if best["verifiable"] >= 0.6 else "low",
        "verdict": _verdict(score, 80, 60),
        "spots": best["bad_spots"],
        "triple_share": round(best["triple_share"], 2),
        "offset_ms": round(best["offset_ms"], 1),
        "measured_on": best["source"],
    }


def assess_instrument(part: str, midi_path: Path, evidence: SongEvidence) -> Dict[str, Any]:
    """Score one instrument 0-100: notes on real attacks, attacks with notes, and honest sustains."""
    notes = read_part_notes(midi_path, INSTRUMENTS[part])
    ev = evidence.attacks(part)
    out: Dict[str, Any] = {"notes": len(notes), "spots": []}
    if not evidence.can_judge(part):
        return {**out, "score": None, "confidence": "none", "verdict": "unverified"}
    if len(notes) < 8:
        return {**out, "score": 0, "confidence": "high", "verdict": "poor", "match": 0.0}
    got = measure_notes(notes, ev)
    score = 100.0 * got["match"]
    out.update({k: round(got[k], 3) for k in ("match", "on_attack", "found")}, feel_ms=got["feel_ms"])
    if part != "drums":
        held = measure_sustains(notes, evidence.audio(part))
        out["sustains"] = held
        judged = held["held"] + held["missed"]
        if judged >= 8:
            out["sustain_ok"] = round(held["held_ok"] / judged, 3)
            score = 0.8 * score + 20.0 * out["sustain_ok"]
    out["spots"] = weak_spots(notes, ev)
    out["score"] = round(score)
    out["confidence"] = "high" if ev.clarity >= 0.35 and len(ev.peak_times) >= 80 else "low"
    out["verdict"] = _verdict(out["score"], 80 if part == "drums" else 50, 60 if part == "drums" else 30)
    return out


def assess_vocals(midi_path: Path, stems_dir: Path, word_check: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Score vocals 0-100 from the audit, lowered by lines whose words fit another moment better."""
    wav, other = stems_dir / "vocals.wav", stems_dir / "other.wav"
    if not wav.is_file() or not midi_path.is_file():
        return {"score": None, "confidence": "none", "verdict": "unverified", "spots": []}
    audit = audit_vocal_alignment(midi_path, wav, other_wav_path=other if other.is_file() else None)
    score = float(audit["overall_sync_score"])
    spots = [p["start_sec"] for p in audit["phrases"] if p["status"] == "OFF"]
    spots += [s["start_sec"] for s in audit["uncovered_spans"]]
    out: Dict[str, Any] = {
        "audit_score": audit["overall_sync_score"],
        "off_lines": audit["off_phrases"],
        "uncovered": len(audit["uncovered_spans"]),
        "confidence": "low",
    }
    if word_check:
        judged = [w for w in word_check if w["verdict"] != "unsure"]
        wrong = [w for w in judged if w["verdict"] == "wrong"]
        out.update(lines_checked=len(word_check), lines_right=len(judged) - len(wrong), lines_wrong=len(wrong))
        score *= 1.0 - len(wrong) / len(word_check)
        spots += [w["start_sec"] for w in wrong]
        out["confidence"] = "high" if len(judged) >= 0.6 * len(word_check) else "low"
    out["spots"] = sorted(set(round(float(x), 1) for x in spots))
    out["score"] = round(score)
    verdict = _verdict(out["score"], 85, 65)
    if verdict == "good" and (
        audit["verdict"] == "NEEDS RESYNC"
        or int(audit["off_phrases"]) >= 2
        or len(audit["uncovered_spans"]) >= 1
    ):
        verdict = "fair"
    out["verdict"] = verdict
    out["evidence"] = {"words": word_check or [], "audit": audit}
    return out


def mmss_list(spots: Sequence[float], limit: int = 4) -> str:
    shown = ", ".join(format_mmss(x) for x in spots[:limit])
    return shown + (f" and {len(spots) - limit} more" if len(spots) > limit else "")
