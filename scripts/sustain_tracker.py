"""Sustain lengths from the note that was struck, not from how loud the stem is.

A stem's overall level says little about one note: under a synth pad it never drops, so every gap
would look like a long hold. This follows only the pitches that appear at a note's start and ends
the sustain when those pitches fade back towards what was already sounding before it.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# A note is new if this share of everything sounding is new (a chord change under a pad) ...
MIN_NEW_OVERALL = 0.30
# ... or if its own pitches are mostly new and stand out (one note under a louder pad)
MIN_NEW_IN_PITCHES = 0.60
MIN_PROMINENCE = 0.20
# The struck pitches count as ringing while above this share of their level at the start
RING_FLOOR = 0.30
MIN_RING_SEC = 0.42
TAP_TICKS = 110


@dataclass(frozen=True)
class StrikeProfile:
    """Matched-filter fingerprint of the newly struck CQT pitches at a candidate onset."""

    f0: int
    bins: np.ndarray
    weight: np.ndarray
    before: np.ndarray
    denom: float
    is_new: bool
    novelty: float


@dataclass
class SegmentedNote:
    """Flow 1 output: one segmented note with grid-snapped timing and dot-vs-sustain length."""

    start_sec: float
    end_sec: float
    start_tick: int
    end_tick: int
    kind: str  # "dot" | "sustain"
    ring_sec: float = 0.0
    attack_strength: float = 0.0
    rms: float = 0.0

    @property
    def is_sustain(self) -> bool:
        return self.kind == "sustain"


class SustainTracker:
    """Answers "how long does the note struck at time t keep ringing?" from a stem's CQT magnitude.

    Frame constants assume about 43 frames per second (22050 Hz, hop 512).
    """

    def __init__(self, cqt_mag: np.ndarray, fps: float) -> None:
        self.fps = fps
        self.mag = cqt_mag

    def strike_profile(self, t_sec: float) -> Optional[StrikeProfile]:
        """Extract the matched-filter profile of pitches newly appearing at `t_sec`."""
        n_frames = self.mag.shape[1]
        f0 = int(round(t_sec * self.fps))
        if f0 < 0 or f0 + 3 > n_frames:
            return None
        if f0 < 3:
            before = np.zeros(self.mag.shape[0], dtype=self.mag.dtype)
        else:
            before = self.mag[:, max(0, f0 - 9) : f0 - 2].mean(axis=1)
        after_hi = min(n_frames, f0 + 9)
        after_lo = min(after_hi - 1, f0 + 2)
        after = self.mag[:, after_lo:after_hi].mean(axis=1)
        gained = np.maximum(after - before, 0.0)
        gmax = float(gained.max())
        if gmax <= 1e-9:
            return StrikeProfile(
                f0=f0,
                bins=np.zeros(0, dtype=np.int64),
                weight=np.zeros(0, dtype=np.float64),
                before=np.zeros(0, dtype=np.float64),
                denom=0.0,
                is_new=False,
                novelty=0.0,
            )
        bins = np.flatnonzero(gained >= 0.30 * gmax)
        after_sum = float(after.sum())
        after_max = float(after.max())
        new_overall = float(gained.sum()) >= MIN_NEW_OVERALL * after_sum
        new_pitches = (
            gmax >= MIN_PROMINENCE * after_max
            and float(gained[bins].sum()) >= MIN_NEW_IN_PITCHES * float(after[bins].sum())
        )
        is_new = bool(new_overall or new_pitches)
        weight = gained[bins].astype(np.float64)
        denom = float(weight @ weight)
        novelty = float(gained.sum() / (after_sum + 1e-9))
        return StrikeProfile(
            f0=f0,
            bins=bins,
            weight=weight,
            before=before[bins].astype(np.float64),
            denom=denom,
            is_new=is_new,
            novelty=novelty,
        )

    def ring_level_at(self, profile: Optional[StrikeProfile], t_sec: float) -> float:
        """Evaluate how strongly `profile`'s struck pitches are still ringing around `t_sec` (0..1+)."""
        if profile is None or not profile.is_new or profile.denom <= 1e-12 or len(profile.bins) == 0:
            return 0.0
        n_frames = self.mag.shape[1]
        fc = int(round(t_sec * self.fps))
        lo = max(profile.f0, fc - 2)
        hi = min(n_frames, fc + 3)
        if hi <= lo:
            return 0.0
        frame_mag = self.mag[profile.bins, lo:hi].mean(axis=1).astype(np.float64)
        return float(profile.weight @ np.maximum(frame_mag - profile.before, 0.0) / profile.denom)

    def ring_seconds(self, t_sec: float, limit_sec: float) -> float:
        """Seconds the pitches struck at `t_sec` ring, up to `limit_sec`; 0 if nothing new is struck."""
        f0 = int(round(t_sec * self.fps))
        f1 = min(self.mag.shape[1], int(limit_sec * self.fps) + 1)
        if f1 - f0 < 10:
            return 0.0
        profile = self.strike_profile(t_sec)
        if profile is None or not profile.is_new or profile.denom <= 1e-12:
            return 0.0
        # Matched filter: 1.0 = struck pitches at their starting level, 0.0 = back to the background
        level = (
            profile.weight
            @ np.maximum(self.mag[profile.bins, f0:f1].astype(np.float64) - profile.before[:, None], 0.0)
            / profile.denom
        )
        level = np.convolve(level, np.ones(5) / 5.0, mode="same")
        faded = level[8:-2] < RING_FLOOR
        # Three frames in a row (~70 ms), so vibrato or a phaser dip does not cut the note
        run = np.flatnonzero(faded[:-2] & faded[1:-1] & faded[2:]) if len(faded) > 2 else np.array([])
        return float(run[0] + 8) / self.fps if len(run) else (f1 - f0) / self.fps


def _chroma_cosine_across(chroma_cqt: np.ndarray, fi: int) -> float:
    """Cosine similarity of harmonic chroma immediately before vs after frame `fi`."""
    n_frames = chroma_cqt.shape[1]
    if n_frames < 4 or fi < 2 or fi >= n_frames - 1:
        return 0.0
    prev_ch = chroma_cqt[:, max(0, fi - 5) : max(1, fi - 1)]
    next_ch = chroma_cqt[:, min(n_frames - 1, fi + 1) : min(n_frames, fi + 5)]
    if prev_ch.size == 0 or next_ch.size == 0:
        return 0.0
    v0 = np.mean(prev_ch, axis=1).astype(np.float64)
    v1 = np.mean(next_ch, axis=1).astype(np.float64)
    n0 = float(np.linalg.norm(v0))
    n1 = float(np.linalg.norm(v1))
    if n0 <= 1e-6 or n1 <= 1e-6:
        return 0.0
    return float(np.dot(v0, v1) / (n0 * n1))


def classify_segmented_durations(
    candidates: Sequence[Tuple[int, float, float, float]],
    tracker: SustainTracker,
    grid,
    *,
    sustain_scale: float = 1.0,
    max_beats: int = 16,
) -> List[SegmentedNote]:
    """Classify ordered `(start_tick, start_sec, rms, attack_strength)` notes into dots vs sustains.

    Ends of sustains snap cleanly to 16ths with a playable 16th-note release gap before the next note.
    Also records each note's true acoustic `end_sec` so Flow 2 measures pitch strictly inside the note body.
    """
    if not candidates:
        return []
    ordered = sorted(candidates, key=lambda item: (item[0], item[1]))
    sixteenth = max(30, grid.tpb // 4)
    min_sustain_ticks = 3 * sixteenth
    end_of_song = grid.sec_to_tick(grid.duration_sec)
    scale = max(0.65, min(1.5, float(sustain_scale)))
    out: List[SegmentedNote] = []

    for i, (tick, start_sec, loc_rms, loc_att) in enumerate(ordered):
        nxt_tick = ordered[i + 1][0] if i + 1 < len(ordered) else max(tick + sixteenth, end_of_song)
        nxt_sec = ordered[i + 1][1] if i + 1 < len(ordered) else max(start_sec + 0.12, float(grid.duration_sec))
        if nxt_sec <= start_sec + 0.02:
            nxt_sec = max(start_sec + 0.08, grid.tick_to_sec(nxt_tick))

        tap_len = min(TAP_TICKS, max(55, nxt_tick - tick - 20))
        room = min(nxt_tick - sixteenth, tick + max_beats * grid.tpb)
        ring = tracker.ring_seconds(start_sec, nxt_sec)

        kind = "dot"
        end_tick = tick + tap_len
        if room - tick >= min_sustain_ticks and ring > 0.0 and (ring * scale) >= MIN_RING_SEC:
            tick_sec = grid.tick_to_sec(tick)
            scaled_end = tick + int(round((grid.sec_to_tick(tick_sec + ring * scale) - tick) / sixteenth)) * sixteenth
            clamped_end = min(scaled_end, room)
            if clamped_end - tick >= min_sustain_ticks:
                kind = "sustain"
                end_tick = clamped_end

        if kind == "sustain":
            audio_end_sec = min(nxt_sec, start_sec + max(ring, 0.25))
        else:
            default_dot_sec = min(0.18, max(0.08, nxt_sec - start_sec))
            audio_end_sec = min(nxt_sec, start_sec + (max(0.08, ring) if ring > 0.0 else default_dot_sec))

        out.append(
            SegmentedNote(
                start_sec=float(start_sec),
                end_sec=float(max(start_sec + 0.05, audio_end_sec)),
                start_tick=int(tick),
                end_tick=int(end_tick),
                kind=kind,
                ring_sec=float(ring),
                attack_strength=float(loc_att),
                rms=float(loc_rms),
            )
        )
    return out


def segment_note_durations(
    onset_times: Sequence[float],
    quantized_ticks: Sequence[int],
    tracker: SustainTracker,
    chroma_cqt: np.ndarray,
    rms_env: np.ndarray,
    attack_env: np.ndarray,
    grid,
    *,
    min_step_ticks: int = 120,
    sustain_scale: float = 1.0,
    max_beats: int = 16,
    suppress_mid_sustain: bool = True,
    is_bass: bool = False,
) -> List[SegmentedNote]:
    """Flow 1 (Length First): prune false mid-sustain re-triggers and classify every note as dot vs sustain.

    1. Deduplicates quantized onset candidates within `min_step_ticks` (preferring stronger attacks on ties).
    2. Suppresses false mid-sustain re-triggers whenever the previous note's struck CQT pitches are still
       actively ringing AND the candidate brings neither genuinely new pitch energy nor a crisp re-attack.
    3. Measures every surviving note's true acoustic ring duration via CQT matched filtering (immune to
       constant synth pads/reverb) and emits clean, 16th-aligned `SegmentedNote` intervals.
    """
    if len(onset_times) == 0 or len(quantized_ticks) == 0:
        return []

    n_rms = len(rms_env)
    n_att = len(attack_env)
    n_frames = tracker.mag.shape[1]
    pos_att = attack_env[attack_env > 0.05] if n_att else np.zeros(0)
    med_attack = float(np.median(pos_att)) if len(pos_att) else 1.0

    # 1. Deduplicate quantized onset slots (keep stronger attack if two detections hit the exact same tick)
    deduped: List[Tuple[int, float, int, float, float]] = []
    for t_raw, q_raw in zip(onset_times, quantized_ticks):
        t_sec = float(t_raw)
        q_tick = int(q_raw)
        fi = min(max(0, n_frames - 1), max(0, int(round(t_sec * tracker.fps))))
        loc_rms = float(np.max(rms_env[fi : min(n_rms, fi + 3)])) if fi < n_rms else 0.05
        loc_att = (
            float(np.max(attack_env[max(0, fi - 1) : min(n_att, fi + 2)]))
            if n_att
            else med_attack
        )
        if deduped:
            prev_tick, _, _, _, prev_att = deduped[-1]
            if q_tick == prev_tick:
                if loc_att > prev_att:
                    deduped[-1] = (q_tick, t_sec, fi, loc_rms, loc_att)
                continue
            if q_tick - prev_tick < min_step_ticks:
                continue
        deduped.append((q_tick, t_sec, fi, loc_rms, loc_att))

    if not deduped:
        return []

    # 2. Suppress false mid-sustain re-triggers while keeping genuine re-plucks & legato pitch changes
    kept: List[Tuple[int, float, float, float]] = []
    act_tick = -999999
    act_sec = -99.0
    act_rms = 0.0
    act_att = 0.0
    act_profile: Optional[StrikeProfile] = None

    rms_jump_ratio = 1.24 if is_bass else 1.20
    chroma_hold_cos = 0.88 if is_bass else 0.90

    for q_tick, t_sec, fi, loc_rms, loc_att in deduped:
        cand_prof = tracker.strike_profile(t_sec)
        if suppress_mid_sustain and kept:
            dt_sec = t_sec - act_sec
            dt_ticks = q_tick - act_tick
            if 0.06 <= dt_sec <= 3.5:
                has_new_pitches = bool(cand_prof is not None and cand_prof.is_new)
                pre_rms = (
                    float(np.mean(rms_env[max(0, fi - 5) : max(1, fi - 1)]))
                    if (fi >= 2 and n_rms > 0)
                    else 0.0
                )
                pre_att = (
                    float(np.mean(attack_env[max(0, fi - 6) : max(1, fi - 1)]))
                    if (fi >= 2 and n_att > 0)
                    else 0.0
                )
                chroma_cos = _chroma_cosine_across(chroma_cqt, fi)
                # Local transient crest check: preserves genuine repeated plucks/chugs even in compressed rock
                # mixes, while pruning flat/weak mid-sustain vibrato & decay ripples!
                has_reattack = (
                    (pre_rms > 1e-6 and loc_rms >= pre_rms * rms_jump_ratio)
                    or (loc_att >= med_attack * 0.82 and (pre_att <= 1e-6 or loc_att >= pre_att * 1.30))
                    or (pre_att > 1e-6 and loc_att >= pre_att * 1.85 and loc_att >= med_attack * 0.42)
                )
                ring_lvl = tracker.ring_level_at(act_profile, t_sec)

                # Case 0: Low-frequency CQT ramp echo (~60-185 ms after true STFT attack on the SAME pitch)
                # Happens on bass / low guitar when CQT flux peaks right after the initial attack with no new pluck.
                is_cqt_ramp_echo = False
                if dt_sec <= 0.185 and not has_reattack and chroma_cos >= 0.86:
                    if loc_att < max(med_attack * 0.72, act_att * 0.48):
                        act_f0 = int(round(act_sec * tracker.fps))
                        a_win = tracker.mag[:, min(n_frames - 1, act_f0 + 1) : min(n_frames, act_f0 + 6)]
                        c_win = tracker.mag[:, min(n_frames - 1, fi + 1) : min(n_frames, fi + 5)]
                        if a_win.size and c_win.size:
                            a_bin = int(np.argmax(a_win.mean(axis=1)))
                            c_bin = int(np.argmax(c_win.mean(axis=1)))
                            if abs(a_bin - c_bin) <= 1:
                                is_cqt_ramp_echo = True

                # Case A: Previous note's struck pitches are still actively ringing, nothing new struck, no crisp re-attack
                is_active_ring_ghost = (
                    dt_sec >= 0.12
                    and ring_lvl >= RING_FLOOR
                    and not has_new_pitches
                    and not has_reattack
                    and chroma_cos >= chroma_hold_cos
                )
                # Case B: Weak dying-tail ripple on the same pitch/chord before note has finished decaying
                is_dying_tail_ghost = (
                    0.12 <= dt_sec < 1.20
                    and dt_ticks >= int(0.45 * grid.tpb)
                    and not has_new_pitches
                    and chroma_cos >= 0.88
                    and loc_rms < act_rms * 0.52
                    and loc_att < med_attack * 0.85
                )
                # Case C: Note-off release artifact (RMS actively dropping into silence with zero new pitches)
                is_release_drop = (
                    dt_sec >= 0.18
                    and pre_rms > 1e-6
                    and loc_rms < pre_rms * 0.65
                    and not has_new_pitches
                    and loc_att < med_attack * 1.15
                )
                if is_cqt_ramp_echo or is_active_ring_ghost or is_dying_tail_ghost or is_release_drop:
                    continue

        kept.append((q_tick, t_sec, loc_rms, loc_att))
        act_tick = q_tick
        act_sec = t_sec
        act_rms = loc_rms
        act_att = loc_att
        act_profile = cand_prof

    # 3. Measure true CQT ring duration for every surviving note -> dot vs sustain
    return classify_segmented_durations(
        kept,
        tracker,
        grid,
        sustain_scale=sustain_scale,
        max_beats=max_beats,
    )


def apply_sustains(notes: Sequence, tracker: SustainTracker, grid, *, max_beats: int = 16) -> List:
    """Return `notes` (Expert lanes 96-100) with every length re-measured from the stem.

    Ends snap to 16ths and leave a 16th of space before the next note so the release is playable.
    """
    by_tick: Dict[int, List] = defaultdict(list)
    out: List = []
    for n in notes:
        if 96 <= n.pitch <= 100:
            by_tick[n.start_tick].append(n)
        else:
            out.append(n)
    ticks = sorted(by_tick)
    sixteenth = grid.tpb // 4
    end_of_song = grid.sec_to_tick(grid.duration_sec)
    for i, tick in enumerate(ticks):
        nxt = ticks[i + 1] if i + 1 < len(ticks) else max(tick + sixteenth, end_of_song)
        length = min(TAP_TICKS, max(55, nxt - tick - 20))
        room = min(nxt - sixteenth, tick + max_beats * grid.tpb)
        if room - tick >= 3 * sixteenth:
            start_sec = grid.tick_to_sec(tick)
            ring = tracker.ring_seconds(start_sec, grid.tick_to_sec(nxt))
            if ring >= MIN_RING_SEC:
                end = tick + int(round((grid.sec_to_tick(start_sec + ring) - tick) / sixteenth)) * sixteenth
                if min(end, room) - tick >= 3 * sixteenth:
                    length = min(end, room) - tick
        out.extend(type(n)(tick, tick + length, n.pitch, n.velocity) for n in by_tick[tick])
    return out
