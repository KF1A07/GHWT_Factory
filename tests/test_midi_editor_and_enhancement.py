"""Tests for gameplay enhancement presets, parallel charting, preview ticks, and interactive MIDI editor."""

from __future__ import annotations

import importlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import mido
import numpy as np
import soundfile as sf
import yaml

inst_mod = importlib.import_module("scripts.02_chart_instruments")
stage1 = importlib.import_module("scripts.01_stems_and_tempo")
stage4 = importlib.import_module("scripts.04_merge_and_validate")
stage5 = importlib.import_module("scripts.05_build_reaper")

from scripts.common import ChordItem, SongBlueprint, SongMeta, TempoGrid, resolve_paths
from scripts.midi_editor import (
    MAX_MIDI_BACKUPS,
    apply_track_note_edits,
    backup_notes_mid,
    list_midi_backups,
    rechart_song_region,
    undo_last_midi_edit,
)
from scripts.validate_midi import extract_chart_for_preview, validate_midi_file


def _synth_chord_strum(midis: List[int], duration: float, sr: int, amp: float = 0.22) -> np.ndarray:
    t = np.arange(int(duration * sr), dtype=np.float64) / sr
    env = np.minimum(1.0, t * 250.0) * np.exp(-3.8 * t)
    sig = np.zeros_like(t)
    for m in midis:
        f = 440.0 * (2.0 ** ((m - 69) / 12.0))
        sig += np.sin(2.0 * np.pi * f * t) + 0.45 * np.sin(4.0 * np.pi * f * t) + 0.2 * np.sin(6.0 * np.pi * f * t)
    sig = (sig / max(1, len(midis))) * env * amp
    return sig.astype(np.float32)


def _add_clip(buf: np.ndarray, at_sec: float, clip: np.ndarray, sr: int) -> None:
    i = int(round(at_sec * sr))
    if 0 <= i < len(buf):
        end = min(len(buf), i + len(clip))
        buf[i:end] += clip[: end - i]


def _build_synthetic_rock_song(root: Path, slug: str = "enh_demo") -> Tuple[Path, Dict[str, Path], SongBlueprint, Dict[str, object]]:
    """Build a 16-second rock song with chords, single-note leads, driving bass, drums, and vocals."""
    sr = 44100
    bpm = 120.0
    beat = 60.0 / bpm  # 0.5s
    dur = 16.0
    n = int(dur * sr)
    rng = np.random.default_rng(42)

    guitar = rng.normal(0.0, 0.0004, n).astype(np.float32)
    bass = rng.normal(0.0, 0.0004, n).astype(np.float32)
    drums = rng.normal(0.0, 0.0004, n).astype(np.float32)
    other = rng.normal(0.0, 0.0002, n).astype(np.float32)
    vocals = rng.normal(0.0, 0.0002, n).astype(np.float32)

    # 8 bars at 120 BPM (0..16s):
    # Bars 0-3 (0..8s): chordal rhythm progression (Am, F, C, G) on quarter/8th beats with loud chorus accents
    chords = [
        [57, 60, 64, 69],  # Am
        [53, 57, 60, 65],  # F
        [48, 52, 55, 60],  # C
        [55, 59, 62, 67],  # G
    ]
    roots = [45, 41, 36, 43]
    for bar in range(8):
        b_start = bar * 4.0 * beat
        ch = chords[bar % 4]
        rt = roots[bar % 4]
        loud_bar = (bar in (2, 3, 6, 7))
        amp_g = 0.42 if loud_bar else 0.24
        for step in range(8):
            t = b_start + step * (beat / 2.0)
            if step in (0, 2, 4, 6) or (loud_bar and step in (1, 3, 5, 7)):
                # Mix full chords on downbeats & loud bars, single notes on quiet off-beats
                notes = ch if (step == 0 or loud_bar) else [ch[step % len(ch)]]
                _add_clip(guitar, t, _synth_chord_strum(notes, 0.35, sr, amp=amp_g), sr)
            if step in (0, 2, 4, 6):
                _add_clip(bass, t, _synth_chord_strum([rt], 0.35, sr, amp=0.35), sr)
            # Drums: kick on 0,4; snare on 2,6; hat on all 8ths
            if step in (0, 4):
                tk = np.arange(5000) / sr
                kick = (0.55 * np.sin(2 * np.pi * (55 * tk + 2.0 * (1 - np.exp(-28 * tk)))) * np.exp(-16 * tk)).astype(np.float32)
                _add_clip(drums, t, kick, sr)
            if step in (2, 6):
                snare = (0.28 * rng.normal(size=3500) * np.exp(-np.arange(3500) / 850.0)).astype(np.float32)
                _add_clip(drums, t, snare, sr)
            hat = (0.06 * rng.normal(size=1400) * np.exp(-np.arange(1400) / 300.0)).astype(np.float32)
            _add_clip(drums, t, hat, sr)

    song = (0.45 * guitar + 0.35 * bass + 0.35 * drums + 0.1 * other + 0.1 * vocals).astype(np.float32)

    cfg_path = root / "config.yaml"
    cfg_data = {
        "paths": {
            "inbox": str(root / "inbox"),
            "work": str(root / "work"),
            "ready_to_edit": str(root / "ready_to_edit"),
            "cache_dir": str(root / ".cache"),
        },
        "instruments": {
            "backend": "auto",
            "ticks_per_beat": 480,
            "grid_subdivision": 16,
            "generate_star_power": True,
            "guitar_source": "guitar",
            "gameplay_enhancement": "balanced",
        },
        "vocals": {"sanitize_hungarian_fonts": True},
        "validation": {
            "ticks_per_beat": 480,
            "required_tracks": ["EVENTS", "PART GUITAR", "PART BASS", "PART DRUMS", "PART VOCALS"],
        },
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")
    paths = resolve_paths(cfg_data)

    song_work = paths["work"] / slug
    stems_dir = paths["ready_to_edit"] / slug / "stems"
    song_work.mkdir(parents=True, exist_ok=True)
    stems_dir.mkdir(parents=True, exist_ok=True)

    for name, wav in (("guitar", guitar), ("bass", bass), ("drums", drums), ("other", other), ("vocals", vocals), ("song", song)):
        sf.write(str(stems_dir / f"{name}.wav"), wav, sr, subtype="PCM_16")

    tempo_meta: Dict[str, object] = {
        "global_bpm": bpm,
        "duration_sec": dur,
        "beat_times": [i * beat for i in range(int(dur / beat) + 1)],
        "tempo_changes": [{"tick": 0, "time_sec": 0.0, "bpm": bpm}],
    }
    (song_work / "tempo_meta.json").write_text(json.dumps(tempo_meta), encoding="utf-8")
    stage1.write_tempo_midi(tempo_meta, song_work / "tempo.mid")

    bp = SongBlueprint(
        meta=SongMeta(slug=slug, artist="Test Band", title="Enhancement Demo", source_audio=str(stems_dir / "song.wav")),
        key="Am",
        chords_flat=[
            ChordItem(symbol="Am", normalized_symbol="Am", root_midi=9, quality="min"),
            ChordItem(symbol="F", normalized_symbol="F", root_midi=5, quality="maj"),
            ChordItem(symbol="C", normalized_symbol="C", root_midi=0, quality="maj"),
            ChordItem(symbol="G", normalized_symbol="G", root_midi=7, quality="maj"),
        ],
    )
    (song_work / "blueprint.json").write_text(bp.model_dump_json(indent=2), encoding="utf-8")

    # Minimal valid vocals.mid
    voc_mid = mido.MidiFile(type=1, ticks_per_beat=480)
    voc_mid.tracks.append(mido.MidiFile(str(song_work / "tempo.mid")).tracks[0].copy())
    vtr = mido.MidiTrack()
    vtr.append(mido.MetaMessage("track_name", name="PART VOCALS", time=0))
    vtr.append(mido.Message("note_on", note=105, velocity=100, time=480))
    vtr.append(mido.MetaMessage("lyrics", text="hel-", time=0))
    vtr.append(mido.Message("note_on", note=64, velocity=100, time=0))
    vtr.append(mido.Message("note_off", note=64, velocity=0, time=240))
    vtr.append(mido.MetaMessage("lyrics", text="lo", time=20))
    vtr.append(mido.Message("note_on", note=67, velocity=100, time=0))
    vtr.append(mido.Message("note_off", note=67, velocity=0, time=240))
    vtr.append(mido.Message("note_off", note=105, velocity=0, time=20))
    vtr.append(mido.MetaMessage("end_of_track", time=0))
    voc_mid.tracks.append(vtr)
    voc_mid.save(str(song_work / "vocals.mid"))

    return cfg_path, paths, bp, tempo_meta


def _write_full_midi_from_tracks(
    out_path: Path,
    tempo_mid_path: Path,
    tracks: Dict[str, mido.MidiTrack],
    vocals_mid_path: Path,
) -> None:
    mid = mido.MidiFile(type=1, ticks_per_beat=480)
    mid.tracks.append(mido.MidiFile(str(tempo_mid_path)).tracks[0].copy())
    ev = mido.MidiTrack()
    ev.append(mido.MetaMessage("track_name", name="EVENTS", time=0))
    ev.append(mido.MetaMessage("text", text="[section verse_1]", time=0))
    ev.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(ev)
    for name in ("PART GUITAR", "PART BASS", "PART DRUMS"):
        mid.tracks.append(tracks[name])
    vmid = mido.MidiFile(str(vocals_mid_path))
    mid.tracks.append(vmid.tracks[1].copy())
    mid.save(str(out_path))


def _count_expert_chords_and_hits(track: mido.MidiTrack) -> Tuple[int, int, int]:
    """Return (unique_hit_ticks, multi_note_chord_ticks, total_expert_note_ons)."""
    by_tick: Dict[int, List[int]] = defaultdict(list)
    abs_t = 0
    for msg in track:
        abs_t += msg.time
        if msg.type == "note_on" and msg.velocity > 0 and 96 <= msg.note <= 100:
            by_tick[abs_t].append(msg.note)
    chords = sum(1 for ps in by_tick.values() if len(ps) >= 2)
    total = sum(len(ps) for ps in by_tick.values())
    return len(by_tick), chords, total


def test_resolve_enhancement_settings_presets_and_overrides() -> None:
    presets = inst_mod.GAMEPLAY_ENHANCEMENT_PRESETS
    assert set(presets.keys()) == {"raw", "subtle", "balanced", "enhanced", "hero"}

    raw = inst_mod.resolve_enhancement_settings({"gameplay_enhancement": "raw"})
    assert raw["pattern_consistency"] is False
    assert raw["rhythm_fill"] == "off"
    assert raw["loud_gap_fill"] is False
    assert raw["climax_3note"] is False
    assert raw["mark_solos"] is False
    assert raw["chord_boost"] == 0.80
    assert raw["hopo_boost"] == 0.75
    assert raw["sustain_scale"] == 0.90

    bal = inst_mod.resolve_enhancement_settings({})
    assert bal["gameplay_enhancement"] == "balanced"
    assert bal["pattern_consistency"] is True
    assert bal["pattern_sim_threshold"] == 0.85
    assert bal["rhythm_fill"] == "auto"
    assert bal["loud_gap_fill"] is True
    assert bal["chord_boost"] == 1.0
    assert bal["climax_3note"] is True
    assert bal["hopo_boost"] == 1.0
    assert bal["mark_solos"] is True
    assert bal["sustain_scale"] == 1.0

    # Explicit overrides win over preset values
    overridden = inst_mod.resolve_enhancement_settings(
        {
            "gameplay_enhancement": "raw",
            "pattern_consistency": True,
            "mark_solos": True,
            "rhythm_fill": "full",
            "sustain_sensitivity": "long",
            "chords_style": "high",
            "hopo_style": "hopos",
            "note_density": 1.35,
        }
    )
    assert overridden["pattern_consistency"] is True
    assert overridden["mark_solos"] is True
    assert overridden["rhythm_fill"] == "full"
    assert overridden["sustain_scale"] > raw["sustain_scale"]
    assert overridden["chords_style"] == "high"
    assert overridden["hopo_style"] == "hopos"
    assert overridden["note_density"] == 1.35


def test_all_five_enhancement_presets_valid_and_distinct(tmp_path: Path) -> None:
    _, paths, bp, tempo_meta = _build_synthetic_rock_song(tmp_path)
    song_work = paths["work"] / "enh_demo"
    stems_dir = paths["ready_to_edit"] / "enh_demo" / "stems"

    stats: Dict[str, Tuple[int, int, int]] = {}
    for level in ("raw", "subtle", "balanced", "enhanced", "hero"):
        charter = inst_mod.LocalHeuristicCharter()
        cfg = {
            "instruments": {
                "ticks_per_beat": 480,
                "grid_subdivision": 16,
                "generate_star_power": True,
                "guitar_source": "guitar",
                "gameplay_enhancement": level,
            }
        }
        tracks = charter.chart(bp, stems_dir, tempo_meta, cfg)
        assert set(tracks.keys()) == {"PART GUITAR", "PART BASS", "PART DRUMS"}
        # Stem cache must have been populated by parallel charting
        assert len(charter._stem_cache) >= 3

        mid_path = tmp_path / f"preset_{level}.mid"
        _write_full_midi_from_tracks(mid_path, song_work / "tempo.mid", tracks, song_work / "vocals.mid")
        report = validate_midi_file(mid_path)
        assert report.valid is True, f"Preset '{level}' failed validation: {report.findings}"
        assert report.error_count == 0
        stats[level] = _count_expert_chords_and_hits(tracks["PART GUITAR"])

    raw_hits, raw_chords, raw_notes = stats["raw"]
    hero_hits, hero_chords, hero_notes = stats["hero"]
    assert raw_hits > 0 and hero_hits > 0
    # Hero enhancement produces richer chords / denser arcade fills than raw transcription
    assert hero_chords > raw_chords or hero_notes > raw_notes
    assert hero_chords >= raw_chords and hero_notes >= raw_notes


def test_extract_chart_for_preview_exposes_ticks_and_force_flags(tmp_path: Path) -> None:
    mid = mido.MidiFile(type=1, ticks_per_beat=480)
    t0 = mido.MidiTrack()
    t0.append(mido.MetaMessage("track_name", name="TEMPO", time=0))
    t0.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120), time=0))
    t0.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(t0)

    gtr = inst_mod._notes_to_track(
        "PART GUITAR",
        [
            inst_mod.NoteEvent(0, 120, 96, 100),
            inst_mod.NoteEvent(240, 360, 97, 100),
            inst_mod.NoteEvent(240, 285, 101, 100),  # Force HOPO on tick 240
            inst_mod.NoteEvent(360, 480, 98, 100),
            inst_mod.NoteEvent(360, 405, 102, 100),  # Force Strum on tick 360
            inst_mod.NoteEvent(0, 120, 84, 100),
        ],
    )
    mid.tracks.append(gtr)

    p = tmp_path / "preview_ticks.mid"
    mid.save(str(p))

    prev = extract_chart_for_preview(p)
    assert len(prev["beats"]) >= 2
    assert prev["beats"][0]["tick"] == 0
    assert prev["beats"][1]["tick"] == 480

    exp = prev["guitar"]["difficulties"]["expert"]
    assert [(n["tick"], n["end_tick"], n["lane"]) for n in exp] == [
        (0, 120, 0),
        (240, 360, 1),
        (360, 480, 2),
    ]
    assert [n["force_hopo"] for n in exp] == [False, True, False]
    assert [n["force_strum"] for n in exp] == [False, False, True]
    assert [n["hopo"] for n in exp] == [False, True, False]


def test_midi_editor_apply_cascade_preserve_undo_and_region_rechart(tmp_path: Path) -> None:
    cfg_path, paths, _, _ = _build_synthetic_rock_song(tmp_path)
    slug = "enh_demo"
    song_work = paths["work"] / slug
    ready_dir = paths["ready_to_edit"] / slug

    # Build full baseline song (stages 02 -> 04 -> 05)
    inst_mod.run_chart_instruments(slug, config_path=cfg_path)
    stage4.run_merge_and_validate(slug, config_path=cfg_path)
    stage5.run_build_reaper(slug, config_path=cfg_path)

    notes_mid = ready_dir / "notes.mid"
    orig_preview = extract_chart_for_preview(notes_mid)
    orig_vocals = orig_preview["vocals"]
    orig_sections = orig_preview["sections"]
    orig_bass = orig_preview["bass"]["difficulties"]["expert"]
    orig_sp = orig_preview["guitar"]["star_power"]

    # 1. Apply Expert note edits on PART GUITAR with cascade_difficulties=True
    custom_notes = [
        {"tick": 0, "end_tick": 240, "lane": 0},
        {"tick": 480, "end_tick": 600, "lane": 1, "force_hopo": True},
        {"tick": 600, "end_tick": 720, "lane": 2, "force_strum": True},
        {"tick": 960, "end_tick": 1440, "lane": 3},
        {"tick": 1920, "end_tick": 2160, "lane": 0},
        {"tick": 1920, "end_tick": 2160, "lane": 2},
        {"tick": 2400, "end_tick": 2640, "lane": 4},
        {"tick": 3840, "end_tick": 4320, "lane": 2},
    ]
    res = apply_track_note_edits(
        slug=slug,
        part="guitar",
        difficulty="expert",
        notes=custom_notes,
        cascade_difficulties=True,
        config_path=cfg_path,
    )
    assert res["ok"] is True
    assert res["qa"]["valid"] is True
    assert res["qa"]["error_count"] == 0
    assert res["backup_path"] is not None
    assert Path(res["backup_path"]).is_file()
    assert res["backups_remaining"] == 1

    edited = res["chart"]
    exp_after = edited["guitar"]["difficulties"]["expert"]
    assert [(n["tick"], n["lane"]) for n in exp_after] == [(n["tick"], n["lane"]) for n in custom_notes]
    # Cascade regenerated Hard, Medium, and Easy cleanly
    assert len(edited["guitar"]["difficulties"]["hard"]) > 0
    assert len(edited["guitar"]["difficulties"]["medium"]) > 0
    assert len(edited["guitar"]["difficulties"]["easy"]) > 0
    # Force HOPO / Strum preserved on Expert
    by_tick = {n["tick"]: n for n in exp_after}
    assert by_tick[480]["force_hopo"] is True and by_tick[480]["hopo"] is True
    assert by_tick[600]["force_strum"] is True and by_tick[600]["hopo"] is False
    # Other tracks, EVENTS, and Star Power preserved untouched!
    assert edited["vocals"] == orig_vocals
    assert edited["sections"] == orig_sections
    assert edited["bass"]["difficulties"]["expert"] == orig_bass
    assert edited["guitar"]["star_power"] == orig_sp
    # QA report, review_notes, and RPP exist & are valid
    assert (song_work / "qa_report.json").is_file()
    assert (ready_dir / "review_notes.md").is_file()
    assert (ready_dir / f"{slug}.rpp").is_file()

    # 2. Edit ONLY Hard without cascading (Expert must remain untouched)
    hard_only = [{"t": 0.0, "e": 0.25, "lane": 1}, {"t": 1.0, "e": 1.25, "lane": 3}]
    res_h = apply_track_note_edits(
        slug=slug,
        part="guitar",
        difficulty="hard",
        notes=hard_only,
        cascade_difficulties=False,
        config_path=cfg_path,
    )
    assert res_h["ok"] is True and res_h["qa"]["error_count"] == 0
    assert [(n["tick"], n["lane"]) for n in res_h["chart"]["guitar"]["difficulties"]["hard"]] == [(0, 1), (960, 3)]
    assert [(n["tick"], n["lane"]) for n in res_h["chart"]["guitar"]["difficulties"]["expert"]] == [
        (n["tick"], n["lane"]) for n in custom_notes
    ]
    assert res_h["backups_remaining"] == 2

    # 3. Undo twice -> restores original chart completely
    u1 = undo_last_midi_edit(slug, config_path=cfg_path)
    assert u1["ok"] is True and u1["backups_remaining"] == 1
    assert u1["qa"]["error_count"] == 0

    u2 = undo_last_midi_edit(slug, config_path=cfg_path)
    assert u2["ok"] is True and u2["backups_remaining"] == 0
    assert u2["qa"]["error_count"] == 0
    assert [(n["tick"], n["lane"]) for n in u2["chart"]["guitar"]["difficulties"]["expert"]] == [
        (n["tick"], n["lane"]) for n in orig_preview["guitar"]["difficulties"]["expert"]
    ]

    # Undo with no backups returns ok=False cleanly
    u_empty = undo_last_midi_edit(slug, config_path=cfg_path)
    assert u_empty["ok"] is False and u_empty["backups_remaining"] == 0

    # 4. Region re-chart: modify ONLY [4.0s, 8.0s] (ticks 3840..7680) while preserving notes outside!
    pre_region = extract_chart_for_preview(notes_mid)["guitar"]["difficulties"]["expert"]
    outside_before = [(n["tick"], n["end_tick"], n["lane"]) for n in pre_region if n["tick"] < 3840 or n["tick"] > 7680]
    assert len(outside_before) > 0

    reg_res = rechart_song_region(
        slug=slug,
        part="guitar",
        start_sec=4.0,
        end_sec=8.0,
        overrides={"gameplay_enhancement": "hero", "chords_style": "high"},
        cascade_difficulties=True,
        config_path=cfg_path,
    )
    assert reg_res["ok"] is True
    assert reg_res["qa"]["valid"] is True
    assert reg_res["qa"]["error_count"] == 0
    assert reg_res["region"]["start_tick"] == 3840
    assert reg_res["region"]["end_tick"] == 7680

    post_region = reg_res["chart"]["guitar"]["difficulties"]["expert"]
    outside_after = [(n["tick"], n["end_tick"], n["lane"]) for n in post_region if n["tick"] < 3840 or n["tick"] > 7680]
    # Every note strictly outside the window must remain untouched (start tick and lane identical; end tick preserved
    # unless a boundary sustain slightly crossed into start_tick)
    assert [(t, l) for t, _, l in outside_after] == [(t, l) for t, _, l in outside_before]
    inside_after = [n for n in post_region if 3840 <= n["tick"] <= 7680]
    assert len(inside_after) > 0

    # 5. Backup pruning keeps at most MAX_MIDI_BACKUPS (25)
    for _ in range(MAX_MIDI_BACKUPS + 5):
        backup_notes_mid(slug, paths)
    assert len(list_midi_backups(slug, paths)) == MAX_MIDI_BACKUPS


def test_midi_editor_easy_guitar_bass_clears_stray_lanes_and_preserves_in_ghwt_midi(tmp_path: Path) -> None:
    """Verify Easy Guitar + Bass edits persist together, purge stray pitches 63/64, resolve relative paths,
    and survive `prepare_ghwt_midi()` intact (with lead-in tick shifting)."""
    compile_mod = importlib.import_module("scripts.06_compile_ghwt")

    cfg_path, paths, _, _ = _build_synthetic_rock_song(tmp_path)
    slug = "enh_demo"
    ready_dir = paths["ready_to_edit"] / slug

    # Build baseline notes.mid using absolute paths first, then switch config.yaml to RELATIVE paths
    # so we specifically verify midi_editor.py resolves relative paths against config_path.parent!
    inst_mod.run_chart_instruments(slug, config_path=cfg_path)
    stage4.run_merge_and_validate(slug, config_path=cfg_path)

    rel_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    rel_cfg["paths"] = {
        "inbox": "inbox",
        "work": "work",
        "ready_to_edit": "ready_to_edit",
        "cache_dir": ".cache",
    }
    cfg_path.write_text(yaml.safe_dump(rel_cfg), encoding="utf-8")

    notes_mid = ready_dir / "notes.mid"

    # Inject stray Easy pitches 63 (B) and 64 (O) into PART GUITAR & PART BASS (simulating external MIDI)
    mid = mido.MidiFile(str(notes_mid))
    for idx, tr in enumerate(mid.tracks):
        tname = ""
        for msg in tr:
            if msg.type == "track_name":
                tname = msg.name.strip().upper()
                break
        if tname in ("PART GUITAR", "PART BASS"):
            existing = []
            abs_t = 0
            active: Dict[int, Tuple[int, int]] = {}
            for msg in tr:
                abs_t += msg.time
                if msg.type == "note_on" and msg.velocity > 0:
                    active[msg.note] = (abs_t, int(msg.velocity))
                elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                    if msg.note in active:
                        st, vel = active.pop(msg.note)
                        existing.append(inst_mod.NoteEvent(st, max(st + 30, abs_t), msg.note, vel))
            existing.append(inst_mod.NoteEvent(480, 600, 63, 100))
            existing.append(inst_mod.NoteEvent(960, 1080, 64, 100))
            mid.tracks[idx] = inst_mod._notes_to_track(tname, existing)
    mid.save(str(notes_mid))

    # Flush order matching GUI Ctrl+S: Expert (with cascade) first, then custom Easy Guitar, then custom Easy Bass
    expert_gtr = [
        {"tick": 480, "end_tick": 600, "lane": 0},
        {"tick": 960, "end_tick": 1080, "lane": 3},
        {"tick": 1440, "end_tick": 1680, "lane": 4},
    ]
    easy_gtr = [
        {"tick": 480, "end_tick": 720, "lane": 0},
        {"tick": 1440, "end_tick": 1680, "lane": 2},
    ]
    easy_bass = [
        {"tick": 960, "end_tick": 1200, "lane": 1},
        {"tick": 1920, "end_tick": 2160, "lane": 2},
    ]

    r_exp = apply_track_note_edits(
        slug=slug,
        part="guitar",
        difficulty="expert",
        notes=expert_gtr,
        cascade_difficulties=True,
        config_path=cfg_path,
    )
    assert r_exp["ok"] is True

    r_eg = apply_track_note_edits(
        slug=slug,
        part="guitar",
        difficulty="easy",
        notes=easy_gtr,
        cascade_difficulties=False,
        config_path=cfg_path,
    )
    assert r_eg["ok"] is True

    r_eb = apply_track_note_edits(
        slug=slug,
        part="bass",
        difficulty="easy",
        notes=easy_bass,
        cascade_difficulties=False,
        config_path=cfg_path,
    )
    assert r_eb["ok"] is True and r_eb["qa"]["valid"] is True and r_eb["qa"]["error_count"] == 0

    # Verify BOTH Guitar Easy and Bass Easy persisted, Expert remained intact, and stray 63/64 were purged
    final_preview = extract_chart_for_preview(notes_mid)
    assert [(n["tick"], n["end_tick"], n["lane"]) for n in final_preview["guitar"]["difficulties"]["expert"]] == [
        (480, 600, 0),
        (960, 1080, 3),
        (1440, 1680, 4),
    ]
    assert [(n["tick"], n["end_tick"], n["lane"]) for n in final_preview["guitar"]["difficulties"]["easy"]] == [
        (480, 720, 0),
        (1440, 1680, 2),
    ]
    assert [(n["tick"], n["end_tick"], n["lane"]) for n in final_preview["bass"]["difficulties"]["easy"]] == [
        (960, 1200, 1),
        (1920, 2160, 2),
    ]

    def _collect_easy_pitches(mid_path: Path, track_name: str) -> List[Tuple[int, int]]:
        mf = mido.MidiFile(str(mid_path))
        out: List[Tuple[int, int]] = []
        for tr in mf.tracks:
            tn = next((m.name.strip().upper() for m in tr if m.type == "track_name"), "")
            if tn != track_name:
                continue
            abs_t = 0
            for m in tr:
                abs_t += m.time
                if m.type == "note_on" and m.velocity > 0 and 60 <= m.note <= 64:
                    out.append((abs_t, m.note))
        return out

    assert _collect_easy_pitches(notes_mid, "PART GUITAR") == [(480, 60), (1440, 62)]
    assert _collect_easy_pitches(notes_mid, "PART BASS") == [(960, 61), (1920, 62)]

    # Verify prepare_ghwt_midi() preserves modified Easy Guitar & Bass notes accurately (including lead-in shift)
    pad_ticks = 1920
    staged_mid = tmp_path / "staged_ghwt.mid"
    compile_mod.prepare_ghwt_midi(notes_mid, staged_mid, pad_ticks=pad_ticks, strip_accents=True)

    assert _collect_easy_pitches(staged_mid, "PART GUITAR") == [(480 + pad_ticks, 60), (1440 + pad_ticks, 62)]
    assert _collect_easy_pitches(staged_mid, "PART BASS") == [(960 + pad_ticks, 61), (1920 + pad_ticks, 62)]


def test_midi_editor_hard_cascade_derives_medium_and_easy_preserving_expert(tmp_path: Path) -> None:
    """Editing Hard with cascade_difficulties=True must regenerate Medium & Easy from Hard
    while leaving Expert completely untouched (for both Guitar/Bass and Drums, plus region re-chart)."""
    cfg_path, paths, _, _ = _build_synthetic_rock_song(tmp_path)
    slug = "enh_demo"
    ready_dir = paths["ready_to_edit"] / slug
    notes_mid = ready_dir / "notes.mid"

    inst_mod.run_chart_instruments(slug, config_path=cfg_path)
    stage4.run_merge_and_validate(slug, config_path=cfg_path)

    before = extract_chart_for_preview(notes_mid)
    orig_expert_gtr = [(n["tick"], n["end_tick"], n["lane"]) for n in before["guitar"]["difficulties"]["expert"]]
    orig_expert_drm = [(n["tick"], n["end_tick"], n["lane"]) for n in before["drums"]["difficulties"]["expert"]]
    assert len(orig_expert_gtr) > 0 and len(orig_expert_drm) > 0

    # 1. Edit Hard Guitar with distinct notes + chord + sustain + Force HOPO, cascade to Med & Easy
    custom_hard_gtr = [
        {"tick": 0, "end_tick": 480, "lane": 0},
        {"tick": 0, "end_tick": 480, "lane": 2},
        {"tick": 960, "end_tick": 1070, "lane": 1, "force_hopo": True},
        {"tick": 1440, "end_tick": 1550, "lane": 3},
        {"tick": 1920, "end_tick": 2880, "lane": 4},
        {"tick": 3840, "end_tick": 4320, "lane": 0},
        {"tick": 3840, "end_tick": 4320, "lane": 3},
    ]
    res_g = apply_track_note_edits(
        slug=slug,
        part="guitar",
        difficulty="hard",
        notes=custom_hard_gtr,
        cascade_difficulties=True,
        config_path=cfg_path,
    )
    assert res_g["ok"] is True
    assert res_g["qa"]["valid"] is True and res_g["qa"]["error_count"] == 0

    gtr_after = res_g["chart"]["guitar"]["difficulties"]
    # Expert stayed 100% untouched!
    assert [(n["tick"], n["end_tick"], n["lane"]) for n in gtr_after["expert"]] == orig_expert_gtr
    # Hard matches our exact edits verbatim
    assert [(n["tick"], n["lane"]) for n in gtr_after["hard"]] == [(n["tick"], n["lane"]) for n in custom_hard_gtr]
    # Medium & Easy were freshly derived from Hard (only ticks from our custom Hard set!)
    hard_ticks = {n["tick"] for n in custom_hard_gtr}
    assert len(gtr_after["medium"]) > 0 and {n["tick"] for n in gtr_after["medium"]}.issubset(hard_ticks)
    assert len(gtr_after["easy"]) > 0 and {n["tick"] for n in gtr_after["easy"]}.issubset(hard_ticks)
    # Easy strictly single notes (0..2), Medium <= 3 with no G+B stretch
    easy_by_t = defaultdict(list)
    for n in gtr_after["easy"]:
        easy_by_t[n["tick"]].append(n["lane"])
    assert all(len(ls) == 1 and 0 <= ls[0] <= 2 for ls in easy_by_t.values())
    med_by_t = defaultdict(list)
    for n in gtr_after["medium"]:
        med_by_t[n["tick"]].append(n["lane"])
    assert all(max(ls) <= 3 and not (0 in ls and 3 in ls) for ls in med_by_t.values())

    # 2. Edit Hard Drums with cascade -> Medium & Easy derived from Hard, Expert Drums untouched
    custom_hard_drm = [
        {"tick": 0, "end_tick": 90, "lane": 0},
        {"tick": 240, "end_tick": 330, "lane": 0},
        {"tick": 480, "end_tick": 570, "lane": 1},
        {"tick": 960, "end_tick": 1050, "lane": 0},
        {"tick": 1440, "end_tick": 1530, "lane": 4},
    ]
    res_d = apply_track_note_edits(
        slug=slug,
        part="drums",
        difficulty="hard",
        notes=custom_hard_drm,
        cascade_difficulties=True,
        config_path=cfg_path,
    )
    assert res_d["ok"] is True and res_d["qa"]["valid"] is True and res_d["qa"]["error_count"] == 0
    drm_after = res_d["chart"]["drums"]["difficulties"]
    assert [(n["tick"], n["end_tick"], n["lane"]) for n in drm_after["expert"]] == orig_expert_drm
    assert [(n["tick"], n["lane"]) for n in drm_after["hard"]] == [(n["tick"], n["lane"]) for n in custom_hard_drm]
    assert {n["tick"] for n in drm_after["medium"]}.issubset({n["tick"] for n in custom_hard_drm})
    assert {n["tick"] for n in drm_after["easy"]}.issubset({0, 480, 960, 1440})

    # 3. Region re-chart with base_difficulty="hard" preserves Expert completely untouched!
    reg_h = rechart_song_region(
        slug=slug,
        part="guitar",
        start_sec=4.0,
        end_sec=8.0,
        overrides={"gameplay_enhancement": "hero"},
        cascade_difficulties=True,
        base_difficulty="hard",
        config_path=cfg_path,
    )
    assert reg_h["ok"] is True and reg_h["qa"]["valid"] is True and reg_h["qa"]["error_count"] == 0
    assert reg_h["region"]["base_difficulty"] == "hard"
    assert [(n["tick"], n["end_tick"], n["lane"]) for n in reg_h["chart"]["guitar"]["difficulties"]["expert"]] == orig_expert_gtr

