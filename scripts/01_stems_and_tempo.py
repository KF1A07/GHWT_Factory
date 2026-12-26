"""Stage 01: Stem separation (Demucs / DSP fallback) and tempo map extraction.

Produces:
- `ready_to_edit/<slug>/stems/{vocals,guitar,bass,drums,other,song}.wav` (44.1 kHz / 16-bit PCM stereo)
- `work/<slug>/tempo.mid` (480 TPB MIDI with tempo map + 4/4 time signature)
- `work/<slug>/tempo_meta.json` (global BPM, beat timestamps, BPM drift warnings)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import librosa
import mido
import numpy as np
import soundfile as sf
from scipy import signal

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.common import (
    CHART_VERSION,
    TempoGrid,
    SongBlueprint,
    bootstrap_env,
    cleanup_gpu,
    decode_audio_to_wav,
    format_mmss,
    load_config,
    load_manifest,
    mark_stage_done,
    mark_stage_failed,
    mark_stage_running,
    resolve_paths,
    save_normalized_wav,
)


def _butter_filter(
    audio_2ch: np.ndarray,
    sr: int,
    lowcut: Optional[float] = None,
    highcut: Optional[float] = None,
    order: int = 4,
) -> np.ndarray:
    """Zero-phase Butterworth bandpass/lowpass/highpass on (samples, 2) audio."""
    nyq = 0.5 * sr
    if lowcut and highcut:
        b, a = signal.butter(order, [lowcut / nyq, min(0.99, highcut / nyq)], btype="band")
    elif lowcut:
        b, a = signal.butter(order, lowcut / nyq, btype="high")
    elif highcut:
        b, a = signal.butter(order, min(0.99, highcut / nyq), btype="low")
    else:
        return audio_2ch.copy()
    out = np.zeros_like(audio_2ch)
    for ch in range(audio_2ch.shape[1]):
        out[:, ch] = signal.sosfiltfilt(signal.tf2sos(b, a), audio_2ch[:, ch]) if False else signal.filtfilt(b, a, audio_2ch[:, ch])
    return out.astype(np.float32)


def _separate_stems_dsp(audio_2ch: np.ndarray, sr: int) -> Tuple[Dict[str, np.ndarray], str]:
    """Deterministic CPU DSP stem separator used when --skip-gpu-models is set or Demucs unavailable."""
    # Ensure stereo (samples, 2)
    left = audio_2ch[:, 0]
    right = audio_2ch[:, 1]
    mono = 0.5 * (left + right)

    # Harmonic-Percussive separation on mono, applied as soft masks to stereo
    n_fft = 2048
    hop = 512
    D_mono = librosa.stft(mono, n_fft=n_fft, hop_length=hop)
    H_mag, P_mag = librosa.decompose.hpss(np.abs(D_mono), margin=2.0)
    total = H_mag + P_mag + 1e-8
    h_mask = H_mag / total
    p_mask = P_mag / total

    harm_ch = []
    perc_ch = []
    for ch in range(2):
        D_ch = librosa.stft(audio_2ch[:, ch], n_fft=n_fft, hop_length=hop)
        harm_ch.append(librosa.istft(D_ch * h_mask, hop_length=hop, length=len(mono)))
        perc_ch.append(librosa.istft(D_ch * p_mask, hop_length=hop, length=len(mono)))

    harm = np.stack(harm_ch, axis=1).astype(np.float32)
    drums = np.stack(perc_ch, axis=1).astype(np.float32)

    # Bass: low frequencies of harmonic component (< 210 Hz)
    bass = _butter_filter(harm, sr, highcut=210.0)
    upper_harm = harm - bass

    # Mid/Side split: lead vocals sit primarily in center (mid) 220..3600 Hz
    mid_sig = 0.5 * (upper_harm[:, 0] + upper_harm[:, 1])
    side_sig = 0.5 * (upper_harm[:, 0] - upper_harm[:, 1])
    mid_stereo = np.stack([mid_sig, mid_sig], axis=1)
    side_stereo = np.stack([side_sig, -side_sig], axis=1)

    vocals = _butter_filter(mid_stereo, sr, lowcut=240.0, highcut=3400.0)
    guitar_band = _butter_filter(side_stereo, sr, lowcut=160.0, highcut=4500.0)
    # If the source is mono (side == 0), carve guitar from lower-mid harmonic band
    if float(np.max(np.abs(guitar_band))) < 1e-4:
        guitar = _butter_filter(upper_harm, sr, lowcut=160.0, highcut=900.0) * 0.65
    else:
        guitar = guitar_band

    other = upper_harm - vocals - guitar
    stems = {
        "vocals": vocals,
        "guitar": guitar,
        "bass": bass,
        "drums": drums,
        "other": other,
        "song": audio_2ch.copy(),
    }
    return stems, "dsp_hpss_fallback"


def _separate_stems_demucs(
    audio_2ch: np.ndarray,
    sr: int,
    model_name: str,
    fallback_model_name: str,
    segment_sec: int = 7,
    shifts: int = 1,
    overlap: float = 0.25,
) -> Tuple[Dict[str, np.ndarray], str]:
    """Run Demucs sequentially on CUDA (if available) with automatic VRAM cleanup and 4-stem fallback."""
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tried = [model_name]
    if fallback_model_name and fallback_model_name != model_name:
        tried.append(fallback_model_name)

    last_err: Optional[Exception] = None
    for candidate in tried:
        model = None
        try:
            print(f"[01_stems_and_tempo] Loading Demucs model '{candidate}' on {device}...")
            model = get_model(candidate)
            model.to(device)
            model.eval()

            model_sr = int(getattr(model, "samplerate", 44100))
            wav_in = audio_2ch.T.astype(np.float32)  # (2, samples)
            if sr != model_sr:
                wav_in = np.stack(
                    [
                        librosa.resample(wav_in[0], orig_sr=sr, target_sr=model_sr),
                        librosa.resample(wav_in[1], orig_sr=sr, target_sr=model_sr),
                    ],
                    axis=0,
                )

            ref = wav_in.mean(0)
            ref_mean = float(ref.mean())
            ref_std = float(ref.std()) + 1e-8
            norm_wav = (wav_in - ref_mean) / ref_std

            tensor_in = torch.from_numpy(norm_wav).unsqueeze(0).to(device)
            with torch.no_grad():
                sources = apply_model(
                    model,
                    tensor_in,
                    shifts=shifts,
                    split=True,
                    overlap=overlap,
                    progress=False,
                    device=device,
                    segment=segment_sec,
                )[0]  # (num_sources, 2, samples)

            sources = sources.cpu().numpy() * ref_std + ref_mean
            source_names = list(model.sources)
            raw_map: Dict[str, np.ndarray] = {}
            for idx, name in enumerate(source_names):
                arr = sources[idx].T  # (samples, 2)
                if model_sr != sr:
                    arr = np.stack(
                        [
                            librosa.resample(arr[:, 0], orig_sr=model_sr, target_sr=sr),
                            librosa.resample(arr[:, 1], orig_sr=model_sr, target_sr=sr),
                        ],
                        axis=1,
                    )
                raw_map[name] = arr.astype(np.float32)

            del tensor_in, sources, model
            model = None
            cleanup_gpu()

            # Map 6-stem or 4-stem output to required GHWT stem set
            n_samples = audio_2ch.shape[0]

            def _fit(a: np.ndarray) -> np.ndarray:
                if a.shape[0] == n_samples:
                    return a
                if a.shape[0] > n_samples:
                    return a[:n_samples]
                pad = np.zeros((n_samples - a.shape[0], 2), dtype=np.float32)
                return np.vstack([a, pad])

            vocals = _fit(raw_map["vocals"])
            drums = _fit(raw_map["drums"])
            bass = _fit(raw_map["bass"])

            if "guitar" in raw_map:
                guitar = _fit(raw_map["guitar"])
                other = _fit(raw_map["other"])
                if "piano" in raw_map:
                    other = other + _fit(raw_map["piano"])
            else:
                # 4-stem fallback: carve guitar band from `other`
                full_other = _fit(raw_map["other"])
                guitar = _butter_filter(full_other, sr, lowcut=160.0, highcut=4500.0)
                other = full_other - guitar

            return (
                {
                    "vocals": vocals,
                    "guitar": guitar,
                    "bass": bass,
                    "drums": drums,
                    "other": other,
                    "song": audio_2ch.copy(),
                },
                f"demucs:{candidate}:{device}",
            )
        except Exception as exc:
            last_err = exc
            print(f"[01_stems_and_tempo] Demucs '{candidate}' failed: {exc}")
            if model is not None:
                del model
            cleanup_gpu()

    raise RuntimeError(f"All Demucs models failed: {last_err}")


def measure_beat_lag(track_sig: np.ndarray, sr: int, beat_times: np.ndarray) -> float:
    """Seconds by which tracked beats trail the hits they follow (librosa's frames run ~10-20 ms late).

    One shared correction for the whole song: moving beats one by one would only add jitter.
    """
    hop = max(1, int(round(sr * 0.003)))
    n = len(track_sig) // hop
    if n < 100 or len(beat_times) < 8:
        return 0.0
    level = np.sqrt((track_sig[: n * hop].reshape(n, hop) ** 2).mean(axis=1))
    level = np.log(level + 0.02 * float(np.percentile(level, 95)) + 1e-9)
    rise = np.zeros(n)
    rise[2:] = np.maximum(level[2:] - level[:-2], 0.0)
    # Only as far as the tracker can really be off; loose drumming has other hits further away
    offsets = np.arange(-10, 3)
    centre = np.round(np.asarray(beat_times) * sr / hop).astype(int)
    curve = np.array([rise[np.clip(centre + o, 0, n - 1)].mean() for o in offsets])
    if curve.max() < 1.5 * np.median(curve) or curve.max() <= 1e-6:
        return 0.013
    # The rise spans two frames, so its onset is one frame earlier than its peak
    return float(-(offsets[int(np.argmax(curve))] - 1) * hop / sr)


def steady_bpm(beat_times: List[float], fallback: float) -> float:
    """Typical tempo over 16-beat spans; single beats are rounded to 23 ms frames, which skews the BPM shown."""
    t = np.asarray(beat_times)
    if len(t) < 32:
        return fallback
    spans = (t[16:] - t[:-16]) / 16.0
    bpm = 60.0 / float(np.median(spans))
    return bpm if abs(bpm - fallback) <= 0.04 * fallback else fallback


def detect_tempo_and_beats(
    song_audio: np.ndarray,
    drums_audio: np.ndarray,
    sr: int,
    min_bpm: float = 60.0,
    max_bpm: float = 200.0,
    drift_warn_percent: float = 4.0,
    tempo_ratio: float = 1.0,
) -> Dict[str, object]:
    """Estimate BPM, beat grid, and local BPM drift segments.

    `tempo_ratio` retracks at a multiple of the first estimate, for songs where the tracker counts
    every third 8th note as a beat (2/3 of the real tempo) or the reverse.
    """
    mono_drums = np.mean(drums_audio, axis=1) if drums_audio.ndim == 2 else drums_audio
    mono_song = np.mean(song_audio, axis=1) if song_audio.ndim == 2 else song_audio

    # Blend drums (heavily weighted when active) + full mix for tight drummer-locked beat tracking
    if float(np.max(np.abs(mono_drums))) > 1e-3:
        track_sig = 0.78 * mono_drums + 0.22 * mono_song
    else:
        track_sig = mono_song

    onset_env = librosa.onset.onset_strength(y=track_sig, sr=sr)
    tempo_est, beat_frames = librosa.beat.beat_track(
        onset_envelope=onset_env,
        sr=sr,
        start_bpm=120.0,
        trim=False,
    )
    if isinstance(tempo_est, np.ndarray):
        global_bpm = float(tempo_est.flat[0]) if tempo_est.size else 120.0
    else:
        global_bpm = float(tempo_est)

    if tempo_ratio != 1.0 and global_bpm > 0:
        tempo_est, beat_frames = librosa.beat.beat_track(
            onset_envelope=onset_env, sr=sr, bpm=global_bpm * tempo_ratio, trim=False
        )
        global_bpm *= tempo_ratio

    # Fold octave errors into target rock BPM window
    if global_bpm <= 0 or np.isnan(global_bpm):
        global_bpm = 120.0
    while global_bpm < min_bpm:
        global_bpm *= 2.0
    while global_bpm > max_bpm:
        global_bpm *= 0.5

    raw_beats = librosa.frames_to_time(beat_frames, sr=sr)
    beat_lag = measure_beat_lag(track_sig, sr, raw_beats)
    beat_times = np.maximum(0.0, raw_beats - beat_lag).tolist()
    duration_sec = float(len(mono_song)) / float(sr)

    # Build a closed-loop bar-locked tempo map (exact integer beat ticks, zero cumulative drift!)
    tpb = 480
    tempo_changes: List[Dict[str, float]] = [{"tick": 0, "time_sec": 0.0, "bpm": round(global_bpm, 3)}]
    drift_warnings: List[Dict[str, object]] = []

    if len(beat_times) >= 8:
        ibis = np.diff(beat_times)
        valid_ibis = ibis[(ibis > 0.2) & (ibis < 1.5)]
        if len(valid_ibis) >= 4:
            median_bpm = float(60.0 / np.median(valid_ibis))
            while median_bpm < min_bpm:
                median_bpm *= 2.0
            while median_bpm > max_bpm:
                median_bpm *= 0.5
            if abs(median_bpm - global_bpm) <= 10.0:
                global_bpm = steady_bpm(beat_times, median_bpm)

        median_ibi = 60.0 / max(min_bpm, global_bpm)
        # Anchor beat 0 cleanly at t=0.0s so every tracked beat aligns to exact integer beat ticks
        aligned_beats: List[float] = list(beat_times)
        while aligned_beats and aligned_beats[0] > median_ibi * 1.25:
            aligned_beats.insert(0, aligned_beats[0] - median_ibi)
        if aligned_beats[0] <= 0.05:
            aligned_beats[0] = 0.0
        elif aligned_beats[0] < median_ibi * 0.45 and len(aligned_beats) >= 2:
            # Tiny leading offset (< 45% beat): absorb into Beat 0 -> Beat 1 interval
            aligned_beats[0] = 0.0
        else:
            aligned_beats.insert(0, 0.0)

        # Closed-loop bar-by-bar tempo anchors (every 4 beats = 1920 ticks; Beat 0->1 lead if needed)
        lo_bpm = max(min_bpm, global_bpm * 0.80)
        hi_bpm = min(max_bpm, global_bpm * 1.22)
        tempo_changes = []
        midi_t = 0.0
        idx = 0
        n_b = len(aligned_beats)

        # If initial beat 0 -> 1 differs noticeably from median_ibi, set Beat 0->1 exact lead tempo first
        if n_b >= 2 and abs((aligned_beats[1] - 0.0) - median_ibi) > 0.025:
            dt0 = max(0.20, aligned_beats[1])
            b0 = max(min_bpm * 0.75, min(max_bpm * 1.25, 60.0 / dt0))
            us0 = int(round(60_000_000.0 / b0))
            tempo_changes.append({"tick": 0, "time_sec": 0.0, "bpm": round(60_000_000.0 / us0, 3)})
            midi_t += us0 / 1_000_000.0
            idx = 1

        step_beats = 4
        while idx < n_b - 1:
            nxt = min(n_b - 1, idx + step_beats)
            n_span = nxt - idx
            if n_span <= 0:
                break
            target_t = aligned_beats[nxt]
            dt = target_t - midi_t
            if dt <= 0.15 * n_span:
                raw_bpm = global_bpm
            else:
                raw_bpm = (60.0 * n_span) / dt
            # Clamp extreme silence-gap jumps while keeping tight tracking on real drummer drift
            clamped_bpm = max(lo_bpm, min(hi_bpm, raw_bpm))
            us_per_beat = int(round(60_000_000.0 / clamped_bpm))
            exact_bpm = 60_000_000.0 / float(us_per_beat)
            tick_cur = idx * tpb

            if not tempo_changes or abs(exact_bpm - tempo_changes[-1]["bpm"]) >= 0.25:
                tempo_changes.append(
                    {
                        "tick": int(tick_cur),
                        "time_sec": round(midi_t, 4),
                        "bpm": round(exact_bpm, 3),
                    }
                )

            pct_diff = abs(exact_bpm - global_bpm) / global_bpm * 100.0
            if pct_diff >= drift_warn_percent and idx >= 4:
                drift_warnings.append(
                    {
                        "time_sec": round(midi_t, 2),
                        "timestamp_mmss": format_mmss(midi_t),
                        "local_bpm": round(exact_bpm, 2),
                        "global_bpm": round(global_bpm, 2),
                        "drift_percent": round(pct_diff, 2),
                    }
                )

            midi_t += (n_span * us_per_beat) / 1_000_000.0
            idx = nxt

        if not tempo_changes:
            tempo_changes = [{"tick": 0, "time_sec": 0.0, "bpm": round(global_bpm, 3)}]

    return {
        "chart_version": CHART_VERSION,
        "global_bpm": round(float(global_bpm), 2),
        "duration_sec": round(duration_sec, 3),
        "time_signature": "4/4",
        "beat_times": [round(float(t), 4) for t in beat_times],
        "tempo_changes": tempo_changes,
        "drift_warnings": drift_warnings,
    }


def write_tempo_midi(tempo_meta: Dict[str, object], out_midi: Path, tpb: int = 480) -> Path:
    """Write Stage 01 tempo map MIDI (480 TPB, Track 0) with exact tick-locked tempo changes."""
    mid = mido.MidiFile(type=1, ticks_per_beat=tpb)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage("track_name", name="TEMPO", time=0))
    track.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, clocks_per_click=24, notated_32nd_notes_per_beat=8, time=0))

    changes = tempo_meta.get("tempo_changes") or [{"tick": 0, "time_sec": 0.0, "bpm": tempo_meta["global_bpm"]}]
    has_ticks = all("tick" in c for c in changes)
    changes = sorted(changes, key=lambda c: int(c["tick"]) if has_ticks else float(c["time_sec"]))

    prev_time = 0.0
    prev_tick = 0
    prev_bpm = float(changes[0]["bpm"])
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(prev_bpm), time=0))

    for ch in changes[1:]:
        bpm = float(ch["bpm"])
        if has_ticks:
            cur_tick = int(ch["tick"])
            delta_ticks = cur_tick - prev_tick
            if delta_ticks <= 0:
                continue
            track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=delta_ticks))
            prev_tick = cur_tick
            prev_bpm = bpm
        else:
            t_sec = float(ch["time_sec"])
            dt_sec = max(0.0, t_sec - prev_time)
            delta_ticks = int(round(dt_sec * (prev_bpm / 60.0) * tpb))
            if delta_ticks <= 0:
                continue
            track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=delta_ticks))
            prev_time = t_sec
            prev_bpm = bpm

    track.append(mido.MetaMessage("end_of_track", time=0))
    out_midi.parent.mkdir(parents=True, exist_ok=True)
    mid.save(str(out_midi))
    return out_midi


def run_stems_and_tempo(
    slug: str,
    skip_gpu_models: bool = False,
    config_path: Optional[Path] = None,
) -> Tuple[Path, Path]:
    """Execute Stage 01 for `slug`: separate stems and detect tempo map."""
    bootstrap_env()
    cfg = load_config(config_path)
    paths = resolve_paths(cfg)
    work_dir = paths["work"]
    song_work = work_dir / slug
    ready_stems_dir = paths["ready_to_edit"] / slug / "stems"

    bp_path = song_work / "blueprint.json"
    if not bp_path.exists():
        raise FileNotFoundError(f"Blueprint missing ({bp_path}). Run Stage 00 first.")
    blueprint = SongBlueprint.model_validate_json(bp_path.read_text(encoding="utf-8"))

    manifest = load_manifest(work_dir, slug)
    mark_stage_running(work_dir, manifest, "01_stems_and_tempo")

    try:
        audio_cfg = cfg.get("audio", {})
        stems_cfg = cfg.get("stems", {})
        tempo_cfg = cfg.get("tempo", {})
        target_sr = int(audio_cfg.get("target_sample_rate", 44100))
        target_ch = int(audio_cfg.get("target_channels", 2))
        peak_db = float(audio_cfg.get("peak_normalize_db", -1.0))

        # 1. Decode input audio to standardized 44.1 kHz / 16-bit WAV
        decoded_wav = song_work / "input_44k.wav"
        decode_audio_to_wav(Path(blueprint.meta.source_audio), decoded_wav, sample_rate=target_sr, channels=target_ch)
        audio_data, sr = sf.read(str(decoded_wav), dtype="float32", always_2d=True)
        if audio_data.shape[1] == 1:
            audio_data = np.repeat(audio_data, 2, axis=1)

        # 2. Stem separation (Demucs on GPU/CPU or DSP fallback)
        notes: List[str] = []
        if skip_gpu_models:
            stems_dict, backend_used = _separate_stems_dsp(audio_data, sr)
            notes.append("Used deterministic DSP stem separator (--skip-gpu-models).")
        else:
            try:
                stems_dict, backend_used = _separate_stems_demucs(
                    audio_data,
                    sr,
                    model_name=str(stems_cfg.get("demucs_model", "htdemucs_6s")),
                    fallback_model_name=str(stems_cfg.get("demucs_fallback_model", "htdemucs_ft")),
                    segment_sec=int(stems_cfg.get("demucs_segment", 7)),
                    shifts=int(stems_cfg.get("demucs_shifts", 1)),
                    overlap=float(stems_cfg.get("demucs_overlap", 0.25)),
                )
                notes.append(f"Demucs separation completed with {backend_used}.")
            except Exception as demucs_exc:
                stems_dict, backend_used = _separate_stems_dsp(audio_data, sr)
                notes.append(f"Demucs unavailable/failed ({demucs_exc}); fell back to {backend_used}.")

        # 3. Consistent studio-balanced peak normalization across song + stems
        song_peak = float(np.max(np.abs(stems_dict["song"]))) if stems_dict["song"].size else 0.0
        target_linear = float(10.0 ** (peak_db / 20.0))
        gain_scale = (target_linear / song_peak) if song_peak > 1e-6 else 1.0

        stem_artifacts: Dict[str, str] = {}
        stem_durations: Dict[str, float] = {}
        for name in ("vocals", "guitar", "bass", "drums", "other", "song"):
            out_wav = ready_stems_dir / f"{name}.wav"
            saved_path, dur = save_normalized_wav(
                stems_dict[name],
                sample_rate=sr,
                out_path=out_wav,
                gain_scale=gain_scale,
                target_sr=target_sr,
            )
            stem_artifacts[f"stem_{name}"] = str(saved_path.resolve())
            stem_durations[name] = round(dur, 4)

        # 4. Beat & Tempo detection
        tempo_meta = detect_tempo_and_beats(
            song_audio=stems_dict["song"],
            drums_audio=stems_dict["drums"],
            sr=sr,
            min_bpm=float(tempo_cfg.get("min_bpm", 60.0)),
            max_bpm=float(tempo_cfg.get("max_bpm", 200.0)),
            drift_warn_percent=float(tempo_cfg.get("drift_warn_percent", 4.0)),
        )
        tempo_meta["backend"] = backend_used
        tempo_meta["stem_durations"] = stem_durations

        tempo_meta_path = song_work / "tempo_meta.json"
        tempo_meta_path.write_text(json.dumps(tempo_meta, indent=2), encoding="utf-8")

        tpb = int(cfg.get("instruments", {}).get("ticks_per_beat", 480))
        tempo_midi_path = song_work / "tempo.mid"
        write_tempo_midi(tempo_meta, tempo_midi_path, tpb=tpb)

        artifacts = {
            **stem_artifacts,
            "tempo_midi": str(tempo_midi_path.resolve()),
            "tempo_meta": str(tempo_meta_path.resolve()),
        }
        notes.append(
            f"Detected BPM: {tempo_meta['global_bpm']} | Duration: {tempo_meta['duration_sec']}s | Drift warnings: {len(tempo_meta['drift_warnings'])}"
        )
        mark_stage_done(work_dir, manifest, "01_stems_and_tempo", artifacts=artifacts, notes=notes)
        cleanup_gpu()
        return tempo_midi_path, tempo_meta_path
    except Exception as exc:
        cleanup_gpu()
        mark_stage_failed(work_dir, manifest, "01_stems_and_tempo", str(exc))
        raise


def retime_vocals_to_tempo(vocals_midi: Path, tempo_midi: Path) -> None:
    """Rewrite `vocals.mid` (or any stage MIDI with Track 0 = tempo) onto a new tempo map so every note keeps its real time in seconds.

    MIDI stores beat positions, so merging old vocals under a new map would move them off the singer.
    """
    try:
        mid = mido.MidiFile(str(vocals_midi), charset="utf-8")
    except UnicodeDecodeError:
        mid = mido.MidiFile(str(vocals_midi), charset="latin-1")
    new_tempo = mido.MidiFile(str(tempo_midi))

    def _grid(tempo_track: mido.MidiTrack, tpb: int) -> TempoGrid:
        tick = 0
        changes = []
        for msg in tempo_track:
            tick += msg.time
            if msg.type == "set_tempo":
                changes.append({"tick": tick, "bpm": mido.tempo2bpm(msg.tempo)})
        return TempoGrid({"tempo_changes": changes or [{"tick": 0, "bpm": 120.0}]}, tpb=tpb)

    old_grid = _grid(mid.tracks[0], mid.ticks_per_beat)
    new_grid = _grid(new_tempo.tracks[0], new_tempo.ticks_per_beat)
    for track in mid.tracks[1:]:
        old_tick = last_tick = 0
        for i, msg in enumerate(track):
            old_tick += msg.time
            new_tick = max(last_tick, new_grid.sec_to_tick(old_grid.tick_to_sec(old_tick)))
            track[i] = msg.copy(time=new_tick - last_tick)
            last_tick = new_tick
    mid.tracks[0] = new_tempo.tracks[0]
    mid.save(str(vocals_midi))


def recompute_tempo_from_stems(
    slug: str,
    config_path: Optional[Path] = None,
) -> Tuple[Path, Path]:
    """Recompute closed-loop beat-locked `tempo.mid` + `tempo_meta.json` from existing stems (no Demucs rerun)."""
    bootstrap_env()
    cfg = load_config(config_path)
    paths = resolve_paths(cfg)
    song_work = paths["work"] / slug
    ready_stems_dir = paths["ready_to_edit"] / slug / "stems"
    song_wav = ready_stems_dir / "song.wav"
    drums_wav = ready_stems_dir / "drums.wav"
    if not song_wav.is_file():
        raise FileNotFoundError(f"Missing stems/song.wav for '{slug}': {song_wav}")

    song_data, sr = sf.read(str(song_wav), dtype="float32", always_2d=True)
    if drums_wav.is_file():
        drums_data, _ = sf.read(str(drums_wav), dtype="float32", always_2d=True)
    else:
        drums_data = song_data

    tempo_cfg = cfg.get("tempo", {})
    tempo_meta = detect_tempo_and_beats(
        song_audio=song_data,
        drums_audio=drums_data,
        sr=sr,
        min_bpm=float(tempo_cfg.get("min_bpm", 60.0)),
        max_bpm=float(tempo_cfg.get("max_bpm", 200.0)),
        drift_warn_percent=float(tempo_cfg.get("drift_warn_percent", 4.0)),
    )
    old_meta_path = song_work / "tempo_meta.json"
    if old_meta_path.is_file():
        try:
            old_meta = json.loads(old_meta_path.read_text(encoding="utf-8"))
            if "backend" in old_meta:
                tempo_meta["backend"] = old_meta["backend"]
            if "stem_durations" in old_meta:
                tempo_meta["stem_durations"] = old_meta["stem_durations"]
        except Exception:
            pass

    song_work.mkdir(parents=True, exist_ok=True)
    old_meta_path.write_text(json.dumps(tempo_meta, indent=2), encoding="utf-8")
    tpb = int(cfg.get("instruments", {}).get("ticks_per_beat", 480))
    tempo_midi_path = song_work / "tempo.mid"
    write_tempo_midi(tempo_meta, tempo_midi_path, tpb=tpb)
    vocals_midi = song_work / "vocals.mid"
    if vocals_midi.is_file():
        retime_vocals_to_tempo(vocals_midi, tempo_midi_path)
    return tempo_midi_path, old_meta_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 01: Stem Separation & Tempo Map")
    parser.add_argument("--song", required=True, help="Song slug")
    parser.add_argument("--skip-gpu-models", action="store_true", help="Use fast CPU DSP fallback instead of Demucs")
    parser.add_argument("--retempo-only", action="store_true", help="Recompute tempo map from existing stems without re-running Demucs")
    parser.add_argument("--config", type=Path, default=None, help="Optional config.yaml path")
    args = parser.parse_args()

    if args.retempo_only:
        tmid, tmeta = recompute_tempo_from_stems(args.song, config_path=args.config)
    else:
        tmid, tmeta = run_stems_and_tempo(args.song, skip_gpu_models=args.skip_gpu_models, config_path=args.config)
    print(f"[01_stems_and_tempo] Tempo MIDI: {tmid} | Meta: {tmeta}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
