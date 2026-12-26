"""Synthetic 12-second Hungarian alt-rock fixture generator for tests and smoke runs.

Generates inside a target directory (e.g. `inbox/_smoke_test/`):
- `audio.wav`: 12s stereo 44.1 kHz / 16-bit WAV at 120 BPM containing:
    - Kick (65 Hz) on beats 1 & 3, snare burst on beats 2 & 4, hi-hat clicks on 8ths
    - Bass root notes following Am -> F -> C -> G
    - Slightly panned guitar chord dyads
    - Clear centered vocal melody (440 Hz / 493.88 Hz / 523.25 Hz) with a 2.0s silence gap
      between phrases and a pitch glide to exercise `+` slides & Note 105 phrase splitting.
- `lyrics.txt`: Realistic Hungarian lyrics with ő, ű, Ő, Ű, `világvége`, `menetszél`, and `#` talkie line.
- `chords.txt`: `[Verse 1] Am F C G` + `[Chorus] F C G Am`.
- `meta.yaml`: Song metadata.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf


def generate_synthetic_song(target_dir: Path, duration_sec: float = 12.0, sr: int = 44100) -> Path:
    """Create a complete synthetic inbox/<slug>/ song folder and return target_dir."""
    target_dir.mkdir(parents=True, exist_ok=True)
    n_samples = int(round(duration_sec * sr))
    t = np.arange(n_samples, dtype=np.float64) / float(sr)

    rng = np.random.default_rng(42)
    left = np.zeros(n_samples, dtype=np.float64)
    right = np.zeros(n_samples, dtype=np.float64)

    bpm = 120.0
    beat_sec = 60.0 / bpm  # 0.5s per beat -> 24 beats in 12.0s

    # 1. Drums (center): kick on beats 0, 2, 4...; snare on beats 1, 3, 5...; hi-hat on 8ths
    n_beats = int(duration_sec / beat_sec)
    for b in range(n_beats):
        start_idx = int(round(b * beat_sec * sr))
        if b % 2 == 0:
            # Kick: pitch-drop sine 110Hz -> 55Hz over 120ms
            k_len = min(int(0.12 * sr), n_samples - start_idx)
            if k_len > 0:
                kt = np.arange(k_len) / float(sr)
                freq = 55.0 + 65.0 * np.exp(-kt * 28.0)
                phase = 2.0 * np.pi * np.cumsum(freq) / float(sr)
                kick = 0.40 * np.sin(phase) * np.exp(-kt * 18.0)
                left[start_idx : start_idx + k_len] += kick
                right[start_idx : start_idx + k_len] += kick
        else:
            # Snare: 200Hz body + filtered noise burst over 100ms
            s_len = min(int(0.10 * sr), n_samples - start_idx)
            if s_len > 0:
                st = np.arange(s_len) / float(sr)
                noise = rng.standard_normal(s_len) * 0.22
                body = 0.22 * np.sin(2.0 * np.pi * 200.0 * st)
                snare = (noise + body) * np.exp(-st * 26.0)
                left[start_idx : start_idx + s_len] += snare
                right[start_idx : start_idx + s_len] += snare

        # Hi-hat on every 8th note
        for sub in (0.0, 0.5):
            h_idx = int(round((b + sub) * beat_sec * sr))
            h_len = min(int(0.035 * sr), n_samples - h_idx)
            if h_len > 0:
                ht = np.arange(h_len) / float(sr)
                hat = 0.08 * np.sin(2.0 * np.pi * 7600.0 * ht) * rng.uniform(0.6, 1.0, h_len) * np.exp(-ht * 65.0)
                left[h_idx : h_idx + h_len] += hat
                right[h_idx : h_idx + h_len] += hat

    # 2. Bass & Guitar chord progression: Am (0-3s), F (3-6s), C (6-9s), G (9-12s)
    chords = [
        (0.0, 3.0, 55.00, (220.00, 261.63, 329.63)),   # Am
        (3.0, 6.0, 43.65, (174.61, 220.00, 261.63)),   # F
        (6.0, 9.0, 65.41, (261.63, 329.63, 392.00)),   # C
        (9.0, 12.0, 49.00, (196.00, 246.94, 293.66)),  # G
    ]
    for c_start, c_end, bass_hz, gtr_freqs in chords:
        i0 = int(round(c_start * sr))
        i1 = min(n_samples, int(round(c_end * sr)))
        seg_t = t[i0:i1] - c_start
        # Pulsed bass on quarter notes
        env_bass = 0.20 * (0.5 + 0.5 * np.exp(-((seg_t % beat_sec) * 6.0)))
        bass_sig = env_bass * (np.sin(2.0 * np.pi * bass_hz * seg_t) + 0.35 * np.sin(2.0 * np.pi * 2.0 * bass_hz * seg_t))
        left[i0:i1] += bass_sig
        right[i0:i1] += bass_sig

        # Stereo panned strummed guitar on half-note beats
        env_gtr = 0.09 * np.exp(-((seg_t % (2.0 * beat_sec)) * 3.5))
        gtr_l = np.zeros(i1 - i0, dtype=np.float64)
        gtr_r = np.zeros(i1 - i0, dtype=np.float64)
        for k, f_hz in enumerate(gtr_freqs):
            tone = env_gtr * np.sin(2.0 * np.pi * f_hz * seg_t)
            gtr_l += tone * (1.15 if k % 2 == 0 else 0.75)
            gtr_r += tone * (0.75 if k % 2 == 0 else 1.15)
        left[i0:i1] += gtr_l
        right[i0:i1] += gtr_r

    # 3. Clear centered vocal melody (440 Hz A4, 493.88 Hz B4, 523.25 Hz C5)
    # Phrase 1: 0.5s - 4.5s | Silence gap: 4.5s - 6.5s (2.0s > 1.5s) | Phrase 2: 6.5s - 10.8s
    vocal_notes = [
        (0.5, 1.5, 440.0, 440.0),       # A4 steady
        (1.6, 2.7, 440.0, 523.25),      # A4 -> C5 slide (+3 semitones)
        (2.8, 3.6, 493.88, 493.88),     # B4
        (3.7, 4.5, 523.25, 523.25),     # C5
        # 2.0s silence gap (4.5 -> 6.5) triggers Note 105 phrase break
        (6.5, 7.6, 493.88, 493.88),     # B4
        (7.7, 8.8, 523.25, 440.0),      # C5 -> A4 slide (-3 semitones)
        (9.0, 10.8, 440.0, 440.0),      # A4 / talkie backing
    ]
    for v0, v1, f0, f1 in vocal_notes:
        i0 = int(round(v0 * sr))
        i1 = min(n_samples, int(round(v1 * sr)))
        if i1 <= i0:
            continue
        vt = np.arange(i1 - i0, dtype=np.float64) / float(sr)
        dur = float(i1 - i0) / float(sr)
        # Smooth attack/release envelope
        env = np.minimum(1.0, vt / 0.03) * np.minimum(1.0, (dur - vt) / 0.03)
        if abs(f1 - f0) > 1.0:
            # Step-glide halfway through note so pitch-slide detector sees distinct halves
            freqs = np.where(vt < dur * 0.5, f0, f1)
            phase = 2.0 * np.pi * np.cumsum(freqs) / float(sr)
        else:
            phase = 2.0 * np.pi * f0 * vt
        vox = 0.32 * env * (np.sin(phase) + 0.25 * np.sin(2.0 * phase) + 0.1 * np.sin(3.0 * phase))
        left[i0:i1] += vox
        right[i0:i1] += vox

    stereo = np.stack([left, right], axis=1)
    peak = float(np.max(np.abs(stereo)))
    if peak > 0:
        stereo = stereo / peak * 0.90

    sf.write(str(target_dir / "audio.wav"), stereo.astype(np.float32), sr, subtype="PCM_16")

    lyrics_content = """[Verse 1]
Őszi világvége fúj a menetszél
Űzzük az erdőben a tűzhely fényét

[Chorus]
# Ne állj meg most világvége
"""
    (target_dir / "lyrics.txt").write_text(lyrics_content, encoding="utf-8")

    chords_content = """Key: Am
[Verse 1] Am F C G
[Chorus] F C G Am
"""
    (target_dir / "chords.txt").write_text(chords_content, encoding="utf-8")

    meta_content = """artist: "Teszt Zenekar"
title: "Világvége Menetszél"
year: 2026
genre: "Alternative Rock"
language: "hu"
"""
    (target_dir / "meta.yaml").write_text(meta_content, encoding="utf-8")
    return target_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic Hungarian test song fixture")
    parser.add_argument("--slug", default="_smoke_test", help="Folder name inside inbox/")
    parser.add_argument("--inbox", type=Path, default=Path("inbox"), help="Inbox root directory")
    args = parser.parse_args()

    out = generate_synthetic_song(args.inbox / args.slug)
    print(f"Generated synthetic song fixture at: {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
