"""Unit tests for offline chord/key analyzer and LRCLIB lyric overlap scoring."""

from __future__ import annotations

from pathlib import Path

from scripts.chord_analyzer import (
    analyze_chords_from_stems,
    compare_lyrics_overlap,
    parse_audio_filename,
    verify_chords_against_detected,
)
from tests.synthetic_fixture import generate_synthetic_song


def test_compare_lyrics_overlap_hungarian() -> None:
    transcribed = "Menet szelbe beletartom az arcomat nagyon fejlett orszagon"
    reference = "Menetszélbe beletartom az arcomat\nNagyon fejlett országon át"
    score = compare_lyrics_overlap(transcribed, reference)
    assert score >= 0.55

    unrelated = "Totally different English song about spaceships"
    assert compare_lyrics_overlap(transcribed, unrelated) < 0.1


def test_verify_chords_against_detected() -> None:
    res = verify_chords_against_detected("[Verse 1] Am F C G", ["Am", "F", "C", "G", "Am"])
    assert res is not None
    assert res["match_percent"] == 100
    assert res["verdict"] == "STRONG MATCH"

    res_low = verify_chords_against_detected("[Verse 1] F#m C#m B", ["C", "G", "Am"])
    assert res_low is not None
    assert res_low["match_percent"] < 40


def test_offline_chord_analyzer_on_synthetic_am_f_c_g(tmp_path: Path) -> None:
    song_dir = generate_synthetic_song(tmp_path / "syn")
    stems_dir = tmp_path / "stems"
    stems_dir.mkdir()
    # Provide audio.wav as song.wav to exercise harmonic chord/key analysis
    (stems_dir / "song.wav").write_bytes((song_dir / "audio.wav").read_bytes())

    analysis = analyze_chords_from_stems(stems_dir, bpm=120.0, user_chords_text="[Verse 1] Am F C G")
    assert analysis["key"] in ("Am", "C", "F", "G")
    assert analysis["bar_count"] >= 4
    assert len(analysis["top_chords"]) >= 1
    assert "Key:" in analysis["chords_text"]
    assert analysis["verification"] is not None
    assert analysis["verification"]["match_percent"] >= 50


def test_parse_downloaded_hungarian_filenames() -> None:
    p1 = parse_audio_filename("Kiscsillag - Menetszél.wav")
    assert p1["artist"] == "Kiscsillag"
    assert p1["title"] == "Menetszél"
    assert p1["slug"] == "kiscsillag_menetszel"

    p2 = parse_audio_filename("01. Kispál és a Borz - Ha az életben (Official Video) [HQ] (1997).mp3")
    assert p2["artist"] == "Kispál és a Borz"
    assert p2["title"] == "Ha az életben"
    assert p2["year"] == 1997
    assert p2["slug"] == "kispal_es_a_borz_ha_az_eletben"

    p3 = parse_audio_filename("30 y pécsi tánctanár.wav")
    assert p3["clean_query"] == "30Y pécsi tánctanár"
    assert p3["slug"] == "30_y_pecsi_tanctanar"

    p4 = parse_audio_filename("30Y - Pécsi Tánctanár [u4GtXE6tMzs].mp3")
    assert p4["artist"] == "30Y"
    assert p4["title"] == "Pécsi Tánctanár"
    assert p4["slug"] == "30y_pecsi_tanctanar"


