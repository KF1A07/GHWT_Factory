"""Tests for creative ASCII accent formatting, unified exports/ layout, and parallel export staging."""

from __future__ import annotations

import importlib
import os
import shutil
import subprocess
import unicodedata
from pathlib import Path
from unittest.mock import patch

import mido
import numpy as np
import pytest
import soundfile as sf
import yaml

from scripts.common import SongBlueprint, SongMeta, find_song_exports, resolve_paths
from scripts.hu_syllabify import (
    GHWT_ACCENT_MODES,
    format_ghwt_ascii,
    strip_accents_ascii,
)

reaper_mod = importlib.import_module("scripts.05_build_reaper")
ghwt_mod = importlib.import_module("scripts.06_compile_ghwt")
ch_mod = importlib.import_module("scripts.07_export_clone_hero")


def _assert_printable_ascii(text: str) -> None:
    for ch in text:
        assert 32 <= ord(ch) <= 126, f"Non-printable-ASCII char {ch!r} (ord={ord(ch)}) in {text!r}"


def _write_stereo_wav(path: Path, mono: np.ndarray, sr: int = 22050) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    stereo = np.stack([mono, mono], axis=1).astype(np.float32)
    sf.write(str(path), stereo, sr, subtype="PCM_16")
    return path


def _make_accented_midi(path: Path) -> Path:
    mid = mido.MidiFile(type=1, ticks_per_beat=480, charset="utf-8")

    t0 = mido.MidiTrack(
        [
            mido.MetaMessage("track_name", name="TEMPO", time=0),
            mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0),
            mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120), time=0),
            mido.MetaMessage("end_of_track", time=0),
        ]
    )
    mid.tracks.append(t0)

    ev = mido.MidiTrack(
        [
            mido.MetaMessage("track_name", name="EVENTS", time=0),
            mido.MetaMessage("text", text="[music_start]", time=0),
            mido.MetaMessage("text", text="[section refrén_1]", time=480),
            mido.MetaMessage("end_of_track", time=0),
        ]
    )
    mid.tracks.append(ev)

    for name in ("PART GUITAR", "PART BASS", "PART DRUMS"):
        tr = mido.MidiTrack(
            [
                mido.MetaMessage("track_name", name=name, time=0),
                mido.Message("note_on", note=96, velocity=100, time=240),
                mido.Message("note_off", note=96, velocity=0, time=240),
                mido.MetaMessage("end_of_track", time=0),
            ]
        )
        mid.tracks.append(tr)

    voc = mido.MidiTrack(
        [
            mido.MetaMessage("track_name", name="PART VOCALS", time=0),
            mido.Message("note_on", note=105, velocity=100, time=240),
            mido.MetaMessage("lyrics", text="vi-", time=0),
            mido.Message("note_on", note=64, velocity=100, time=0),
            mido.Message("note_off", note=64, velocity=0, time=120),
            mido.MetaMessage("lyrics", text="lág-#", time=20),
            mido.Message("note_on", note=66, velocity=100, time=0),
            mido.Message("note_off", note=66, velocity=0, time=120),
            mido.MetaMessage("lyrics", text="ő#", time=20),
            mido.Message("note_on", note=67, velocity=100, time=0),
            mido.Message("note_off", note=67, velocity=0, time=120),
            mido.MetaMessage("lyrics", text="ö-", time=20),
            mido.Message("note_on", note=67, velocity=100, time=0),
            mido.Message("note_off", note=67, velocity=0, time=120),
            mido.MetaMessage("lyrics", text="+", time=10),
            mido.Message("note_on", note=69, velocity=100, time=0),
            mido.Message("note_off", note=69, velocity=0, time=120),
            mido.Message("note_off", note=105, velocity=0, time=20),
            mido.MetaMessage("end_of_track", time=0),
        ]
    )
    mid.tracks.append(voc)
    mid.save(str(path))
    return path


def test_format_ghwt_ascii_creative_digraph_and_plain_modes() -> None:
    assert GHWT_ACCENT_MODES == ("creative", "digraph", "plain")

    cases = [
        ("Pál Utcai Fiúk", "Pa'l Utcai Fiu'k", "Pa'l Utcai Fiu'k", "Pal Utcai Fiuk"),
        ("Őszi világvége", "O''szi vila'gve'ge", "Oeszi vila'gve'ge", "Oszi vilagvege"),
        ("Húsrágó Hídverő", "Hu'sra'go' Hi'dvero''", "Hu'sra'go' Hi'dveroe", "Husrago Hidvero"),
        ("Összetört tűzhely", "O:sszeto:rt tu''zhely", "Oesszetoert tuezhely", "Osszetort tuzhely"),
        ("vi-lág-#", "vi-la'g-#", "vi-la'g-#", "vi-lag-#"),
        ("ő#", "o''#", "oe#", "o#"),
        ("ö#", "o:#", "oe#", "o#"),
        ("tűz-", "tu''z-", "tuez-", "tuz-"),
        ("+", "+", "+", "+"),
    ]

    for raw, exp_creative, exp_digraph, exp_plain in cases:
        c_out = format_ghwt_ascii(raw, mode="creative")
        d_out = format_ghwt_ascii(raw, mode="digraph")
        p_out = format_ghwt_ascii(raw, mode="plain")

        assert c_out == exp_creative
        assert d_out == exp_digraph
        assert p_out == exp_plain

        _assert_printable_ascii(c_out)
        _assert_printable_ascii(d_out)
        _assert_printable_ascii(p_out)

    # NFD decomposed Hungarian text produces identical output to NFC
    nfd_sample = unicodedata.normalize("NFD", "Őszi világvége Húsrágó Hídverő")
    assert format_ghwt_ascii(nfd_sample, mode="creative") == "O''szi vila'gve'ge Hu'sra'go' Hi'dvero''"

    # Special Latin letters & curly quotes/dashes
    euro = "Straße niño façade æon œuvre Łódź Đorđe — “don’t”"
    euro_creative = format_ghwt_ascii(euro, mode="creative")
    _assert_printable_ascii(euro_creative)
    assert "Strasse" in euro_creative
    assert "nin~o" in euro_creative
    assert "facade" in euro_creative
    assert "aeon" in euro_creative
    assert "oeuvre" in euro_creative
    assert "Lo'dz" in euro_creative
    assert "Dorde" in euro_creative
    assert '"don\'t"' in euro_creative

    # Backwards-compatibility of strip_accents_ascii (1-arg defaults to plain)
    assert strip_accents_ascii("Pál Utcai Fiúk") == "Pal Utcai Fiuk"
    assert strip_accents_ascii("Pál Utcai Fiúk", mode="creative") == "Pa'l Utcai Fiu'k"


def test_prepare_ghwt_midi_and_song_ini_creative_ascii(tmp_path: Path) -> None:
    src_mid = _make_accented_midi(tmp_path / "src.mid")
    dst_mid = tmp_path / "ghwt_creative.mid"

    ghwt_mod.prepare_ghwt_midi(src_mid, dst_mid, pad_ticks=1920, strip_accents=True, accent_mode="creative")
    mid_out = mido.MidiFile(str(dst_mid), charset="latin-1")

    lyrics_seen = []
    events_seen = []
    for tr in mid_out.tracks:
        for msg in tr:
            if msg.is_meta and msg.type == "lyrics":
                _assert_printable_ascii(msg.text)
                lyrics_seen.append(msg.text)
            elif msg.is_meta and msg.type == "text":
                _assert_printable_ascii(msg.text)
                events_seen.append(msg.text)

    assert lyrics_seen == ["vi-", "la'g-#", "o''#", "o:-", "+"]
    assert "[section refre'n_1]" in events_seen

    bp = SongBlueprint(
        meta=SongMeta(
            slug="puf_hidvero",
            artist="Pál Utcai Fiúk",
            title="Húsrágó Hídverő",
            year=1990,
            genre="Alternatív Rock",
            source_audio="audio.wav",
        )
    )
    checksum = ghwt_mod.make_ghwt_checksum(bp.meta.artist, bp.meta.title, fallback=bp.meta.slug)
    assert checksum.isalnum() and checksum.isascii()

    wtde_ini = ghwt_mod.build_wtde_mod_song_ini(bp, checksum=checksum, accent_mode="creative")
    assert all(ord(c) <= 127 for c in wtde_ini)
    assert f"Checksum={checksum}" in wtde_ini
    assert "Artist=Pa'l Utcai Fiu'k" in wtde_ini
    assert "Title=Hu'sra'go' Hi'dvero''" in wtde_ini
    assert "Genre=Alternati'v Rock" in wtde_ini

    hc_ini = ghwt_mod.build_honeycomb_input_ini(bp, checksum=checksum, preview_start_ms=15000, accent_mode="creative")
    assert all(ord(c) <= 127 for c in hc_ini)
    assert "artist = Pa'l Utcai Fiu'k" in hc_ini
    assert "name = Hu'sra'go' Hi'dvero''" in hc_ini

    # Stage 05 song.ini helper supports optional accent_mode while keeping legacy default intact
    reaper_creative = reaper_mod.build_ghwt_song_ini(bp, accent_mode="creative")
    assert "Artist=Pa'l Utcai Fiu'k" in reaper_creative
    assert "Title=Hu'sra'go' Hi'dvero''" in reaper_creative
    reaper_legacy = reaper_mod.build_ghwt_song_ini(bp, sanitize_fonts=True)
    assert "Title=Húsrágó Hídverö" in reaper_legacy


def test_unified_exports_paths_and_find_song_exports(tmp_path: Path) -> None:
    cfg = {
        "paths": {
            "inbox": "inbox",
            "work": "work",
            "ready_to_edit": "ready_to_edit",
            "exports": "exports",
            "cache_dir": ".cache",
        }
    }
    paths = resolve_paths(cfg, root=tmp_path)
    assert paths["exports"] == (tmp_path / "exports").resolve()

    slug = "puf_oszi"
    artist = "Pál Utcai Fiúk"
    title = "Őszi világvége"
    checksum = ghwt_mod.make_ghwt_checksum(artist, title, fallback=slug)
    ch_name = ch_mod.make_clone_hero_folder_name(artist, title, fallback=slug)

    # Seed blueprint so find_song_exports can resolve artist/title automatically too
    (paths["work"] / slug).mkdir(parents=True)
    bp = SongBlueprint(meta=SongMeta(slug=slug, artist=artist, title=title, source_audio="audio.wav"))
    (paths["work"] / slug / "blueprint.json").write_text(bp.model_dump_json(), encoding="utf-8")

    # 1. Legacy-only exports are recognized
    legacy_ghwt = paths["ready_to_edit"] / slug / "GHWT_MOD" / checksum
    legacy_ch = paths["ready_to_edit"] / slug / "CLONE_HERO" / ch_name
    legacy_ghwt.mkdir(parents=True)
    legacy_ch.mkdir(parents=True)
    (legacy_ghwt / "song.ini").write_text("[ModInfo]\n[SongInfo]\n", encoding="utf-8")
    (legacy_ch / "song.ini").write_text("[song]\n", encoding="utf-8")
    os.utime(legacy_ghwt / "song.ini", (1000, 1000))
    os.utime(legacy_ch / "song.ini", (1000, 1000))

    found_legacy = find_song_exports(paths, slug)
    assert Path(found_legacy["ghwt"]["dir"]) == legacy_ghwt.resolve()
    assert found_legacy["ghwt"]["name"] == checksum
    assert found_legacy["ghwt"]["updated"] == 1000
    assert Path(found_legacy["clone_hero"]["dir"]) == legacy_ch.resolve()
    assert found_legacy["clone_hero"]["name"] == ch_name
    assert found_legacy["clone_hero"]["updated"] == 1000

    # 2. Newer unified exports take precedence over older legacy exports
    unified_ghwt = paths["exports"] / "GHWT_DE" / checksum
    unified_ch = paths["exports"] / "Clone_Hero" / ch_name
    unified_ghwt.mkdir(parents=True)
    unified_ch.mkdir(parents=True)
    (unified_ghwt / "song.ini").write_text("[ModInfo]\n[SongInfo]\n", encoding="utf-8")
    (unified_ch / "song.ini").write_text("[song]\n", encoding="utf-8")
    os.utime(unified_ghwt / "song.ini", (2500, 2500))
    os.utime(unified_ch / "song.ini", (2600, 2600))

    found_unified = find_song_exports(paths, slug, artist=artist, title=title)
    assert Path(found_unified["ghwt"]["dir"]) == unified_ghwt.resolve()
    assert found_unified["ghwt"]["updated"] == 2500
    assert Path(found_unified["clone_hero"]["dir"]) == unified_ch.resolve()
    assert found_unified["clone_hero"]["updated"] == 2600

    # 3. If legacy was rebuilt more recently than unified, newest song.ini wins
    os.utime(legacy_ghwt / "song.ini", (3000, 3000))
    found_mixed = find_song_exports(paths, slug, artist=artist, title=title)
    assert Path(found_mixed["ghwt"]["dir"]) == legacy_ghwt.resolve()
    assert Path(found_mixed["clone_hero"]["dir"]) == unified_ch.resolve()


def test_parallel_clone_hero_and_ghwt_exports_land_in_unified_exports_dir(tmp_path: Path) -> None:
    slug = "puf_parallel_test"
    work_slug = tmp_path / "work" / slug
    ready_slug = tmp_path / "ready_to_edit" / slug
    stems_dir = ready_slug / "stems"
    work_slug.mkdir(parents=True)
    stems_dir.mkdir(parents=True)

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "paths": {
                    "inbox": str(tmp_path / "inbox"),
                    "work": str(tmp_path / "work"),
                    "ready_to_edit": str(tmp_path / "ready_to_edit"),
                    "exports": str(tmp_path / "exports"),
                    "cache_dir": str(tmp_path / ".cache"),
                },
                "instruments": {"guitar_source": "guitar"},
                "vocals": {"sanitize_hungarian_fonts": True, "ghwt_accent_mode": "creative"},
            }
        ),
        encoding="utf-8",
    )

    bp = SongBlueprint(
        meta=SongMeta(
            slug=slug,
            artist="Pál Utcai Fiúk",
            title="Őszi világvége",
            year=1993,
            genre="Alternatív Rock",
            guitar_source="guitar",
            source_audio="audio.wav",
        )
    )
    (work_slug / "blueprint.json").write_text(bp.model_dump_json(indent=2), encoding="utf-8")

    sr = 22050
    t = np.arange(int(3.0 * sr), dtype=np.float64) / sr
    for sname, freq in (
        ("guitar", 220.0),
        ("bass", 110.0),
        ("drums", 90.0),
        ("vocals", 330.0),
        ("other", 440.0),
        ("song", 261.6),
    ):
        _write_stereo_wav(stems_dir / f"{sname}.wav", (0.25 * np.sin(2 * np.pi * freq * t)).astype(np.float32), sr=sr)

    _make_accented_midi(ready_slug / "notes.mid")

    # 1. Parallel Clone Hero export -> exports/Clone_Hero/<Artist - Title>/
    audio_fmt = "ogg" if shutil.which("ffmpeg") else "wav"
    ch_res = ch_mod.export_clone_hero_song(slug, config_path=cfg_path, audio_format=audio_fmt)
    assert ch_res["valid"] is True
    ch_dir = Path(str(ch_res["export_dir"]))
    assert ch_dir.parent == (tmp_path / "exports" / "Clone_Hero").resolve()
    assert ch_dir.name == "Pál Utcai Fiúk - Őszi világvége"
    exported_stems = {Path(p).stem for p in ch_res["audio_files"]}
    assert exported_stems == {"guitar", "bass", "drums", "vocals", "song"}
    ch_mod.validate_clone_hero_dir(ch_dir)

    # 2. Parallel GHWT:DE compile (with mocked Honeycomb-CLI) -> exports/GHWT_DE/<checksum>/
    fake_hc = tmp_path / ".cache" / "tools" / "honeycomb-cli" / "Honeycomb.exe"
    fake_hc.parent.mkdir(parents=True, exist_ok=True)
    fake_hc.write_bytes(b"MZ")

    checksum = ghwt_mod.make_ghwt_checksum(bp.meta.artist, bp.meta.title, fallback=slug)
    staged_files_seen: list[str] = []

    def _fake_run(cmd, **kwargs):
        stage_dir = Path(cmd[2])
        staged_files_seen.extend(sorted(p.name for p in stage_dir.iterdir() if p.is_file()))
        # Verify staged notes.mid & song.ini have creative pure-ASCII accents
        hc_ini = (stage_dir / "song.ini").read_text(encoding="ascii")
        assert "artist = Pa'l Utcai Fiu'k" in hc_ini
        assert "name = O''szi vila'gve'ge" in hc_ini
        (stage_dir / f"{checksum}_song.pak.xen").write_bytes(b"PAK!" + b"\x00" * 2048)
        for suf in ("_1.fsb", "_2.fsb", "_3.fsb", "_preview.fsb"):
            (stage_dir / f"{checksum}{suf}").write_bytes(b"FSB4" + b"\x00" * 256)
        return subprocess.CompletedProcess(cmd, 0, stdout="OK", stderr="")

    with patch.object(ghwt_mod.subprocess, "run", side_effect=_fake_run), patch.object(
        ghwt_mod.shutil, "which", return_value="ffmpeg"
    ):
        ghwt_res = ghwt_mod.compile_ghwt_mod(slug, config_path=cfg_path, allow_download=False)

    assert ghwt_res["valid"] is True
    assert ghwt_res["accent_mode"] == "creative"
    mod_dir = Path(str(ghwt_res["mod_dir"]))
    assert mod_dir == (tmp_path / "exports" / "GHWT_DE" / checksum).resolve()
    assert {"bass.wav", "vocals.wav", "drums_4.wav", "guitar.wav", "song.wav", "notes.mid", "song.ini"} <= set(
        staged_files_seen
    )
    wtde_ini = (mod_dir / "song.ini").read_text(encoding="ascii")
    assert "Artist=Pa'l Utcai Fiu'k" in wtde_ini
    assert "Title=O''szi vila'gve'ge" in wtde_ini
