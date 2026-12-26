"""Unit tests for Stage 00 intake parser and crash-safe manifest resume logic."""

from __future__ import annotations

import importlib
from pathlib import Path

parse_chords_and_lyrics = importlib.import_module("scripts.00_intake").parse_chords_and_lyrics
from scripts.common import (
    STAGE_ORDER,
    is_stage_done,
    load_manifest,
    mark_stage_done,
    mark_stage_failed,
    mark_stage_running,
)


def test_parse_hungarian_chords_and_lyrics() -> None:
    chords_txt = """
Key: Hm
[Bevezető] Hm G D A
[Verze 1]
Hm   G   D   A
[Refrén]
G D A Hm
"""
    lyrics_txt = """[Verze 1]
Őszi világvége menetszél
[Refrén]
# Kiabálj most tűzhely
"""
    key, sections, lines, chords_flat = parse_chords_and_lyrics(chords_txt, lyrics_txt, sanitize_fonts=True)
    assert key == "Hm"
    assert [s.midi_name for s in sections] == ["intro", "verse_1", "chorus_1"]
    assert len(chords_flat) == 12
    # Hungarian 'Hm' normalized to 'Bm' (pitch class 11)
    assert chords_flat[0].normalized_symbol == "Bm"
    assert chords_flat[0].root_midi == 11
    assert len(lines) == 2
    assert lines[0].is_talkie is False
    assert "Ö-" in lines[0].syllables or "Öszi" in "".join(lines[0].syllables)
    assert "vi-" in lines[0].syllables
    assert lines[1].is_talkie is True
    assert all(s.endswith("#") for s in lines[1].syllables)


def test_parse_unbracketed_ref_header_in_lyrics() -> None:
    lyrics = """Tánctanár volt

Ref.:
A NEVKO-ban péntekenként (2x)

(szóló)
(2x)

(refrén)
És a műkövön visszhangzottak
"""
    _, sections, lines, _ = parse_chords_and_lyrics(None, lyrics, sanitize_fonts=True)
    assert len(lines) == 3
    all_syls = [s for ln in lines for s in ln.syllables]
    assert not any("Ref" in s or "szó" in s or "2x" in s or "refrén" in s.lower() for s in all_syls)
    midi_names = [s.midi_name for s in sections]
    assert any(n.startswith("chorus") for n in midi_names)
    assert any(n.startswith("gtr_solo") for n in midi_names)


def test_manifest_crash_resume_and_artifact_verification(tmp_path: Path) -> None:
    work_dir = tmp_path / "work"
    slug = "resume_song"
    manifest = load_manifest(work_dir, slug)
    assert list(manifest.stages.keys()) == STAGE_ORDER
    assert is_stage_done(manifest, "00_intake") is False

    # Simulate completing stage 00 with a real artifact file
    bp_file = work_dir / slug / "blueprint.json"
    bp_file.parent.mkdir(parents=True, exist_ok=True)
    bp_file.write_text("{}", encoding="utf-8")

    mark_stage_running(work_dir, manifest, "00_intake")
    mark_stage_done(work_dir, manifest, "00_intake", artifacts={"blueprint": str(bp_file)})

    # Reload from disk (simulating crash recovery)
    reloaded = load_manifest(work_dir, slug)
    assert is_stage_done(reloaded, "00_intake", verify_artifacts=True) is True
    assert is_stage_done(reloaded, "01_stems_and_tempo") is False

    # If an artifact was deleted on disk, is_stage_done must detect it and return False
    bp_file.unlink()
    assert is_stage_done(reloaded, "00_intake", verify_artifacts=True) is False

    # Failure state tracking
    mark_stage_failed(work_dir, reloaded, "01_stems_and_tempo", "Simulated OOM")
    reloaded2 = load_manifest(work_dir, slug)
    assert reloaded2.stages["01_stems_and_tempo"].status == "failed"
    assert "OOM" in (reloaded2.stages["01_stems_and_tempo"].error or "")


def test_expand_hungarian_song_sheet_stanza_and_named_chorus_repeats() -> None:
    chords_txt = """Dm                 C     Bb
Otthon ülök, munka nincs

Refr A:
Dm                       C           Bb
Nincs időm a szerelemre, nincs időm soha
Dm                      C            Bb
nincs időm az emberekre nincs időm elég (refr vége)
Dm                           C       Bb
beszélgetni csak úgy megy ha sokat iszok

Refr B
       Dm
Nagyon jó csávó a Markó
       C          Bb
Nagyon jó csávó a Markó (x3)
       Am         Gm
Nagyon jó csávó a Markó
       Fm         E
Nagyon jó - jó csávó

3X Refr B

3X Refrén A
"""
    lyrics_txt = """Nagyon jó csávó a Markó,
Nagyon jó csávó a Markó,
Nagyon jó csávó a Markó,
nagyon jó, jó csávó... 2x

Nagyon jó csávó a Markó,
Nagyon jó csávó a Markó,
Nagyon jó csávó a Markó,
nagyon jó, jó csávó... 4x
"""
    key, sections, lines, chords_flat = parse_chords_and_lyrics(chords_txt, lyrics_txt, sanitize_fonts=True)
    assert key == "Dm"
    # 2x (8 lines) + 4x (16 lines) = 24 expanded lyric lines, zero stray '2x'/'4x' tokens
    assert len(lines) == 24
    assert not any("2x" in ln.raw_text.lower() or "4x" in ln.raw_text.lower() for ln in lines)
    # Named chord repeats ("3X Refr B" + "3X Refrén A" bounded by "(refr vége)") expanded chords cleanly
    assert len(chords_flat) >= 50
    # Chords-only fallback also expands named choruses without "(refr vége)" or "(x3)" or "-" tokens
    _, _, emb_lines, _ = parse_chords_and_lyrics(chords_txt, None, sanitize_fonts=True)
    assert any("Nincs időm a szerelemre" in ln.raw_text for ln in emb_lines)
    assert not any("refr" in ln.raw_text.lower() or "x3" in ln.raw_text.lower() for ln in emb_lines)
    assert not any("-" in ln.words for ln in emb_lines)

