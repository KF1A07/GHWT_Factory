"""Tests for rigorous vocal alignment audit, Demucs bleed filtering, guitar_source (synth/piano/mix),
anti-hallucination pad guard, and Clone Hero export + GUI APIs.
"""

from __future__ import annotations

import importlib
import json
import threading
import urllib.request
from pathlib import Path
from typing import Tuple

import mido
import numpy as np
import soundfile as sf
import yaml

from gui_server import create_server
from scripts.common import SongBlueprint, SongMeta
from scripts.vocal_audit import audit_vocal_alignment

inst_mod = importlib.import_module("scripts.02_chart_instruments")
vocals_mod = importlib.import_module("scripts.03_chart_vocals")
ch_mod = importlib.import_module("scripts.07_export_clone_hero")


def _write_stereo_wav(path: Path, mono: np.ndarray, sr: int = 22050) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    stereo = np.stack([mono, mono], axis=1).astype(np.float32)
    sf.write(str(path), stereo, sr, subtype="PCM_16")
    return path


def _make_vocal_midi(path: Path, phrases_spec: list[list[tuple[float, float, str, int]]], bpm: float = 120.0) -> Path:
    """Create a 480 TPB MIDI with PART VOCALS notes and Note 105 phrases at exact seconds."""
    tpb = 480
    mid = mido.MidiFile(type=1, ticks_per_beat=tpb, charset="utf-8")
    t0 = mido.MidiTrack([
        mido.MetaMessage("track_name", name="TEMPO", time=0),
        mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0),
        mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0),
        mido.MetaMessage("end_of_track", time=0),
    ])
    mid.tracks.append(t0)

    def _s2t(sec: float) -> int:
        return int(round(sec * (bpm / 60.0) * tpb))

    evs = []
    for ph in phrases_spec:
        if not ph:
            continue
        ps = _s2t(ph[0][0])
        pe = _s2t(ph[-1][1])
        evs.append((ps, 1, mido.Message("note_on", note=105, velocity=100, time=0)))
        evs.append((pe, 0, mido.Message("note_off", note=105, velocity=0, time=0)))
        for s_sec, e_sec, lyr, pitch in ph:
            st = _s2t(s_sec)
            en = max(st + 10, _s2t(e_sec))
            evs.append((st, 2, mido.MetaMessage("lyrics", text=lyr, time=0)))
            evs.append((st, 3, mido.Message("note_on", note=pitch, velocity=100, time=0)))
            evs.append((en, 0, mido.Message("note_off", note=pitch, velocity=0, time=0)))

    evs.sort(key=lambda x: (x[0], x[1]))
    vtr = mido.MidiTrack([mido.MetaMessage("track_name", name="PART VOCALS", time=0)])
    last_t = 0
    for tk, _, msg in evs:
        vtr.append(msg.copy(time=max(0, tk - last_t)))
        last_t = tk
    vtr.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(vtr)
    mid.save(str(path))
    return path


def test_vocal_bleed_chunk_filter_rejects_synth_bleed_and_keeps_quiet_verses() -> None:
    env_times = np.arange(0.0, 60.01, 0.01, dtype=np.float64)
    env_rms = np.full_like(env_times, 0.002)
    other_rms = np.full_like(env_times, 0.020)

    # Chunk 1 (5..15s): loud real chorus (voc=0.14, other=0.07 -> voc/oth=2.0)
    env_rms[(env_times >= 5.0) & (env_times <= 15.0)] = 0.14
    other_rms[(env_times >= 5.0) & (env_times <= 15.0)] = 0.07

    # Chunk 2 (20..30s): loud synth/string swell bleeding into vocals (voc=0.020, other=0.18 -> voc/oth=0.11!)
    env_rms[(env_times >= 20.0) & (env_times <= 30.0)] = 0.020
    other_rms[(env_times >= 20.0) & (env_times <= 30.0)] = 0.18

    # Chunk 3 (35..45s): quiet acoustic verse (voc=0.032, other=0.018 -> voc/oth=1.78!)
    env_rms[(env_times >= 35.0) & (env_times <= 45.0)] = 0.032
    other_rms[(env_times >= 35.0) & (env_times <= 45.0)] = 0.018

    raw_chunks = [(5.0, 15.0), (20.0, 30.0), (35.0, 45.0)]
    kept = vocals_mod.filter_vocal_bleed_chunks(
        raw_chunks, env_times, env_rms, silence_thresh=0.014, other_rms=other_rms
    )
    assert (5.0, 15.0) in kept
    assert (35.0, 45.0) in kept
    assert (20.0, 30.0) not in kept  # Synth/string swell bleed rejected!


def test_vocal_audit_detects_locked_vs_drifted_silent_and_uncovered_singing(tmp_path: Path) -> None:
    sr = 22050
    t = np.arange(int(26.0 * sr), dtype=np.float64) / sr
    y_voc = np.zeros_like(t, dtype=np.float32)
    y_oth = np.full_like(t, 0.02, dtype=np.float32)

    # Real singing windows: [1.0..4.0], [12.0..15.0], and uncovered singing at [19.0..24.0]!
    for s0, s1 in [(1.0, 4.0), (12.0, 15.0), (19.0, 24.0)]:
        m = (t >= s0) & (t <= s1)
        y_voc[m] = (0.28 * np.sin(2.0 * np.pi * 330.0 * t[m])).astype(np.float32)

    # Bleed-only window at [6.0..9.0]: quiet vocals bleed (0.012) while synth other is huge (0.25)
    m_bleed = (t >= 6.0) & (t <= 9.0)
    y_voc[m_bleed] = (0.012 * np.sin(2.0 * np.pi * 220.0 * t[m_bleed])).astype(np.float32)
    y_oth[m_bleed] = (0.25 * np.sin(2.0 * np.pi * 220.0 * t[m_bleed])).astype(np.float32)

    voc_wav = _write_stereo_wav(tmp_path / "vocals.wav", y_voc, sr=sr)
    oth_wav = _write_stereo_wav(tmp_path / "other.wav", y_oth, sr=sr)

    # 1. Locked chart (covers all 3 singing spans cleanly!)
    locked_mid = _make_vocal_midi(
        tmp_path / "locked.mid",
        [
            [(1.02, 1.80, "Let", 64), (1.85, 2.60, "it", 64), (2.65, 3.85, "happen", 64)],
            [(12.02, 12.80, "Rea-", 64), (12.85, 13.70, "dy", 64), (13.75, 14.85, "now", 64)],
            [(19.02, 20.50, "All", 64), (20.55, 22.00, "a-", 64), (22.05, 23.80, "long", 64)],
        ],
    )
    rep_ok = audit_vocal_alignment(locked_mid, voc_wav, other_wav_path=oth_wav)
    assert rep_ok["verdict"] == "LOCKED"
    assert rep_ok["overall_sync_score"] >= 85
    assert rep_ok["off_phrases"] == 0
    assert len(rep_ok["uncovered_spans"]) == 0

    # 2. Bad chart: Phrase 1 locked, Phrase 2 on bleed/silence with crushed 20ms syllables,
    #    Phrase 3 shifted +650ms late with ASR mismatch, AND [19..24s] completely uncovered!
    bad_mid = _make_vocal_midi(
        tmp_path / "bad.mid",
        [
            [(1.02, 1.80, "Let", 64), (1.85, 2.60, "it", 64), (2.65, 3.85, "happen", 64)],
            [(6.20, 6.22, "Ba-", 64), (6.23, 6.25, "by", 64), (6.26, 6.28, "now", 64), (6.30, 8.70, "ready", 64)],
            [(12.65, 13.20, "Wrong", 64), (13.25, 13.80, "lyric", 64), (13.85, 14.40, "shifted", 64), (14.45, 14.95, "late", 64)],
        ],
    )
    rep_bad = audit_vocal_alignment(
        bad_mid,
        voc_wav,
        other_wav_path=oth_wav,
        asr_words=[("ready", 12.0, 12.6), ("moving", 12.6, 13.2), ("on", 13.2, 13.8), ("along", 13.8, 14.8)],
    )
    assert rep_bad["verdict"] != "LOCKED"
    assert rep_bad["overall_sync_score"] < rep_ok["overall_sync_score"]
    assert rep_bad["off_phrases"] >= 1
    assert len(rep_bad["uncovered_spans"]) >= 1
    codes = {f["code"] for f in rep_bad["findings"]}
    assert "uncovered_singing_span" in codes
    assert ("vocal_sync_off" in codes) or ("vocal_sync_drift" in codes)


def test_guitar_source_resolution_auto_synth_keys_mix_and_per_song_override(tmp_path: Path) -> None:
    sr = 22050
    t = np.arange(sr, dtype=np.float64) / sr
    sine = np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)

    # Case A: Synth-led song with faint guitar (Tame Impala profile: gtr=0.015, other=0.12) -> auto => "mix"
    s_tame = tmp_path / "tame_stems"
    _write_stereo_wav(s_tame / "guitar.wav", sine * 0.021, sr=sr)
    _write_stereo_wav(s_tame / "other.wav", sine * 0.17, sr=sr)
    bp_auto = SongBlueprint(meta=SongMeta(slug="tame", source_audio="audio.wav", guitar_source="auto"))
    res_mode, req_mode, _ = inst_mod.resolve_guitar_source(bp_auto, s_tame, {"guitar_source": "auto"})
    assert req_mode == "auto"
    assert res_mode == "mix"

    # Case B: Pure piano/synth song (gtr=0.002, other=0.14) -> auto => "synth_keys"
    s_piano = tmp_path / "piano_stems"
    _write_stereo_wav(s_piano / "guitar.wav", sine * 0.003, sr=sr)
    _write_stereo_wav(s_piano / "other.wav", sine * 0.20, sr=sr)
    res_p, _, _ = inst_mod.resolve_guitar_source(bp_auto, s_piano, {"guitar_source": "auto"})
    assert res_p == "synth_keys"

    # Case C: Guitar-led rock song (gtr=0.15, other=0.02) -> auto => "guitar"
    s_rock = tmp_path / "rock_stems"
    _write_stereo_wav(s_rock / "guitar.wav", sine * 0.22, sr=sr)
    _write_stereo_wav(s_rock / "other.wav", sine * 0.025, sr=sr)
    res_r, _, _ = inst_mod.resolve_guitar_source(bp_auto, s_rock, {"guitar_source": "auto"})
    assert res_r == "guitar"

    # Case D: Per-song meta.guitar_source="synth_keys" overrides global config "guitar"!
    bp_override = SongBlueprint(meta=SongMeta(slug="bohemian", source_audio="audio.wav", guitar_source="synth_keys"))
    res_ov, req_ov, _ = inst_mod.resolve_guitar_source(bp_override, s_rock, {"guitar_source": "guitar"})
    assert req_ov == "synth_keys"
    assert res_ov == "synth_keys"


def test_pad_shimmer_guard_prevents_fake_notes_on_sustained_synth_pad() -> None:
    sr = 22050
    dur = 6.0
    t = np.arange(int(dur * sr), dtype=np.float64) / sr
    # Lush sustained Dm synth chord pad with slow 2.5 Hz chorus/phaser amplitude ripple (NO re-attacks!)
    lfo = 1.0 + 0.07 * np.sin(2.0 * np.pi * 2.5 * t)
    pad = (
        0.18 * np.sin(2.0 * np.pi * 293.66 * t)
        + 0.14 * np.sin(2.0 * np.pi * 349.23 * t)
        + 0.15 * np.sin(2.0 * np.pi * 440.00 * t)
    ) * lfo
    # Smooth 60ms attack ramp starting at t=0.5s, fading gently at t=5.5s
    env = np.zeros_like(t)
    env[(t >= 0.5) & (t <= 5.5)] = 1.0
    y = (pad * env).astype(np.float32)

    onsets, *_ = inst_mod.detect_multicue_note_onsets(
        y,
        sr,
        fmin_hz=82.41,
        n_bins=60,
        band_low_hz=85.0,
        band_high_hz=5800.0,
        attack_delta=0.068,
        cqt_delta=0.088,
        min_wait_frames=4,
        enable_rhythm_grid_fill=False,
        pad_shimmer_guard=True,
    )
    # A single sustained 5-second synth pad must NOT hallucinate 15-25 fake shimmer hits!
    assert len(onsets) <= 3, f"Hallucinated {len(onsets)} hits on a single held synth pad: {onsets}"


def test_clone_hero_exporter_creates_valid_folder_and_routes_synth_keys_stems(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    work = tmp_path / "work"
    ready = tmp_path / "ready_to_edit"
    slug = "queen_bohemian_test"
    (work / slug).mkdir(parents=True)
    stems = ready / slug / "stems"
    stems.mkdir(parents=True)

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "paths": {
                    "inbox": str(inbox),
                    "work": str(work),
                    "ready_to_edit": str(ready),
                    "cache_dir": str(tmp_path / ".cache"),
                },
                "instruments": {"guitar_source": "auto"},
            }
        ),
        encoding="utf-8",
    )

    bp = SongBlueprint(
        meta=SongMeta(
            slug=slug,
            artist="Queen",
            title="Bohemian Rhapsody",
            year=1975,
            genre="Classic Rock",
            guitar_source="synth_keys",
            source_audio="audio.wav",
        )
    )
    (work / slug / "blueprint.json").write_text(bp.model_dump_json(indent=2), encoding="utf-8")

    sr = 22050
    t = np.arange(int(4.0 * sr), dtype=np.float64) / sr
    # Distinct signals: quiet guitar (0.01), loud piano/synth other (0.35), bass, drums, vocals
    _write_stereo_wav(stems / "guitar.wav", (0.01 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), sr=sr)
    _write_stereo_wav(stems / "other.wav", (0.35 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), sr=sr)
    _write_stereo_wav(stems / "bass.wav", (0.20 * np.sin(2 * np.pi * 110 * t)).astype(np.float32), sr=sr)
    _write_stereo_wav(stems / "drums.wav", (0.15 * np.sin(2 * np.pi * 90 * t)).astype(np.float32), sr=sr)
    _write_stereo_wav(stems / "vocals.wav", (0.20 * np.sin(2 * np.pi * 330 * t)).astype(np.float32), sr=sr)
    _write_stereo_wav(stems / "song.wav", (0.40 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), sr=sr)

    # Create a short notes.mid with a first note at 0.5s (so lead-in padding >= 2.5s triggers!)
    from tests.test_midi_and_reaper import _make_minimal_valid_midi

    _make_minimal_valid_midi(ready / slug / "notes.mid", tpb=480)

    res = ch_mod.export_clone_hero_song(slug, config_path=cfg_path, audio_format="wav")
    assert res["valid"] is True
    assert res["folder_name"] == "Queen - Bohemian Rhapsody"
    assert res["guitar_source"] == "synth_keys"
    assert res["lead_in_added_sec"] >= 2.0

    exp_dir = Path(str(res["export_dir"]))
    ini_txt = (exp_dir / "song.ini").read_text(encoding="utf-8")
    assert "[song]" in ini_txt
    assert "name = Bohemian Rhapsody" in ini_txt
    assert "artist = Queen" in ini_txt
    assert "charter = GHWT_Factory" in ini_txt
    # Exported guitar.wav must carry the loud piano/synth stem (rms > 0.15), NOT the quiet 0.01 guitar!
    y_g_out, _ = sf.read(str(exp_dir / "guitar.wav"), dtype="float32", always_2d=True)
    assert float(np.sqrt(np.mean(y_g_out ** 2))) > 0.12


def test_gui_endpoints_guitar_source_audit_vocals_and_clone_hero_export(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "paths": {
                    "inbox": str(tmp_path / "inbox"),
                    "work": str(tmp_path / "work"),
                    "ready_to_edit": str(tmp_path / "ready_to_edit"),
                    "cache_dir": str(tmp_path / ".cache"),
                },
                "instruments": {"guitar_source": "auto"},
                "vocals": {"language": "auto", "compute_type": "int8"},
            }
        ),
        encoding="utf-8",
    )

    httpd, _ = create_server(host="127.0.0.1", port=0, root=tmp_path, config_path=cfg_path)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"

    def _req(url: str, payload: object | None = None) -> Tuple[int, dict]:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        r = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
        with urllib.request.urlopen(r, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    try:
        # 1. Persist guitar_source in /api/config
        st, cfg_res = _req(f"{base}/api/config", {"guitar_source": "synth_keys"})
        assert st == 200
        assert cfg_res["config"]["instruments"]["guitar_source"] == "synth_keys"

        # 2. Create song with per-song guitar_source="mix"
        st2, cr = _req(
            f"{base}/api/inbox/create",
            {"slug": "Tame Demo", "artist": "Tame Impala", "title": "Demo", "guitar_source": "mix"},
        )
        assert st2 == 200
        slug = cr["slug"]
        assert cr["song"]["guitar_source"] == "mix"
        _, tx = _req(f"{base}/api/inbox/{slug}/texts")
        assert tx["guitar_source"] == "mix"

        # 3. Seed ready_to_edit + blueprint for vocal audit & Clone Hero export endpoints
        rd = tmp_path / "ready_to_edit" / slug
        wk = tmp_path / "work" / slug
        (rd / "stems").mkdir(parents=True, exist_ok=True)
        wk.mkdir(parents=True, exist_ok=True)
        bp = SongBlueprint(meta=SongMeta(slug=slug, artist="Tame Impala", title="Demo", guitar_source="mix", source_audio="audio.wav"))
        (wk / "blueprint.json").write_text(bp.model_dump_json(indent=2), encoding="utf-8")

        sr = 22050
        t = np.arange(int(4.0 * sr), dtype=np.float64) / sr
        tone = (0.25 * np.sin(2 * np.pi * 330 * t)).astype(np.float32)
        for sname in ("vocals", "guitar", "other", "bass", "drums", "song"):
            _write_stereo_wav(rd / "stems" / f"{sname}.wav", tone, sr=sr)
        _make_vocal_midi(rd / "notes.mid", [[(0.5, 1.5, "Let", 64), (1.6, 2.5, "it", 64)]])

        st_a, aud_res = _req(f"{base}/api/audit_vocals/{slug}", {})
        assert st_a == 200
        assert aud_res["ok"] is True
        assert aud_res["audit"]["overall_sync_score"] >= 70

        st_ch, ch_res = _req(f"{base}/api/export_clone_hero/{slug}", {})
        assert st_ch == 200
        assert ch_res["ok"] is True
        assert ch_res["folder_name"] == "Tame Impala - Demo"

        _, files_res = _req(f"{base}/api/files/{slug}")
        assert files_res["clone_hero_folder"] == "Tame Impala - Demo"
    finally:
        httpd.shutdown()
        httpd.server_close()
