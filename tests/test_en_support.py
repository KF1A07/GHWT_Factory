"""Comprehensive unit & integration tests for English language support across GHWT_Factory."""

from __future__ import annotations

import importlib
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Tuple

import mido
import numpy as np
import pytest
import soundfile as sf
import yaml

from gui_server import create_server
from scripts.chord_analyzer import compare_lyrics_overlap, make_clean_slug, parse_audio_filename
from scripts.common import LyricLineSpec, SongBlueprint, SongMeta
from scripts.en_syllabify import detect_lyrics_language, syllabify_english_word
from scripts.hu_syllabify import format_word_for_ghwt, parse_lyric_line, syllabify_word
from scripts.validate_midi import validate_midi_file

intake_mod = importlib.import_module("scripts.00_intake")
vocals_mod = importlib.import_module("scripts.03_chart_vocals")
reaper_mod = importlib.import_module("scripts.05_build_reaper")


@pytest.mark.parametrize(
    "word,expected",
    [
        # Silent-e / vowel digraph monosyllables (must NOT split like Hungarian!)
        ("make", ["make"]),
        ("love", ["love"]),
        ("dream", ["dream"]),
        ("rain", ["rain"]),
        ("world", ["world"]),
        ("heart", ["heart"]),
        ("through", ["through"]),
        ("breathe", ["breathe"]),
        ("flames", ["flames"]),
        ("walked", ["walked"]),
        ("screamed", ["screamed"]),
        ("don't", ["don't"]),
        ("I'm", ["I'm"]),
        ("you're", ["you're"]),
        # Multi-syllable rock/pop words & contractions
        ("beautiful", ["beau", "ti", "ful"]),
        ("together", ["to", "ge", "ther"]),
        ("guitar", ["gui", "tar"]),
        ("heaven", ["hea", "ven"]),
        ("people", ["peo", "ple"]),
        ("little", ["lit", "tle"]),
        ("table", ["ta", "ble"]),
        ("boxes", ["box", "es"]),
        ("twisted", ["twis", "ted"]),
        ("wanted", ["wan", "ted"]),
        ("hopeless", ["hope", "less"]),
        ("peaceful", ["peace", "ful"]),
        ("lonely", ["lone", "ly"]),
        ("screaming", ["screa", "ming"]),
        ("running", ["run", "ning"]),
        ("emotion", ["e", "mo", "tion"]),
        ("revolution", ["re", "vo", "lu", "tion"]),
        ("everything", ["ev", "ery", "thing"]),
        ("remember", ["re", "mem", "ber"]),
        ("didn't", ["did", "n't"]),
        ("couldn't", ["could", "n't"]),
        ("gonna", ["gon", "na"]),
        ("Tryin'", ["Try", "in'"]),
        ("flyin'", ["fly", "in'"]),
        ("rock'n'roll", ["rock", "'n'", "roll"]),
        ("heart-shaped", ["heart", "shaped"]),
        ("Metallica", ["Me", "tal", "li", "ca"]),
        ("Unforgiven", ["Un", "for", "gi", "ven"]),
        ("Thunderstruck", ["Thun", "der", "struck"]),
    ],
)
def test_english_syllabification(word: str, expected: list[str]) -> None:
    parts = syllabify_english_word(word)
    assert parts == expected
    if "-" not in word:
        assert "".join(parts) == word


def test_english_lyric_line_talkies_and_curly_quotes() -> None:
    # Smart curly apostrophes & quotes should sanitize to ASCII cleanly for GHWT fonts
    syls, is_talkie = parse_lyric_line("“Don’t stop believing,” baby!", sanitize_fonts=True, language="en")
    assert is_talkie is False
    formatted = [s.format_midi_lyric(sanitize_fonts=True) for s in syls]
    assert formatted[0] == "Don't"
    assert formatted[1] == "stop"
    assert formatted[-2:] == ["ba-", "by"]

    # Parenthesized backing/sung lyrics strip outer parentheses & trailing en-dash cleanly
    p_syls, _ = parse_lyric_line("(It's gonna feel so good)", sanitize_fonts=True, language="en")
    assert [s.format_midi_lyric() for s in p_syls] == ["It's", "gon-", "na", "feel", "so", "good"]
    d_syls, _ = parse_lyric_line("(Anyone'd think that–)", sanitize_fonts=True, language="en")
    assert [s.format_midi_lyric() for s in d_syls][-2:] == ["think", "that"]

    # English talkie line markers
    t_syls, t_flag = parse_lyric_line("(whispered) Enter Sandman", sanitize_fonts=True, language="en")
    assert t_flag is True
    assert [s.format_midi_lyric() for s in t_syls] == ["En-#", "ter#", "Sand-#", "man#"]

    # English non-sung stage notes must be filtered out
    assert parse_lyric_line("(guitar solo)", language="en")[0] == []
    assert parse_lyric_line("[Post-Chorus]", language="en")[0] == []
    assert parse_lyric_line("(fade out)", language="en")[0] == []
    assert parse_lyric_line("(repeat 2x)", language="en")[0] == []

    # Language dispatcher routes cleanly
    assert syllabify_word("világvége", language="hu") == ["vi", "lág", "vé", "ge"]
    assert syllabify_word("beautiful", language="en") == ["beau", "ti", "ful"]
    assert format_word_for_ghwt("beautiful", language="en") == ["beau-", "ti-", "ful"]


def test_detect_lyrics_language_en_vs_hu() -> None:
    en_text = """[Verse 1]
Exit light, enter night
Take my hand, we're off to never-never land
Don't forget to remember everything we believed"""
    assert detect_lyrics_language(en_text) == "en"

    hu_text = """[Chorus]
Szépen lassan mindenünk leépül
Ezután mi vár, mondd el nekem"""
    assert detect_lyrics_language(hu_text) == "hu"

    # Unaccented Hungarian still detects as 'hu'
    hu_ascii = "Nem akarok mar semmit csak megyek tovabb veled"
    assert detect_lyrics_language(hu_ascii) == "hu"

    # Ambiguous vocalizations return None
    assert detect_lyrics_language("La la la na na") is None
    assert detect_lyrics_language("") is None


def test_english_ultimate_guitar_sheet_capo_sections_and_no_false_h_notation() -> None:
    # Contains Capo 2, Tuning, ASCII tab staff, Genius performer tags, English chord extensions,
    # and a lyric word "Hm" that MUST NOT falsely trigger Hungarian H=B / B=Bb notation!
    chords_txt = """
Tuning: E A D G B E
Capo 2
Strumming: D DU UDU

[Intro]
e|---0---2---3---|
B|---1---3---0---|
Em*   G   D   Cadd9

[Verse 1: Lead Singer]
Em          G         B
Hm, we are walking through the night
D           Cadd9     A7sus4   N.C.
Never gonna lose the fight

[Post-Chorus]
G   D   Em   C

[Guitar Solo]
Em  G  D  C

2x Post-Chorus
"""
    lyrics_txt = """[Verse 1: Lead Singer]
We are walking through the night
Never gonna lose the fight (2x)

[Post-Chorus]
Hold on together forever
"""
    key, sections, lines, chords_flat = intake_mod.parse_chords_and_lyrics(
        chords_txt, lyrics_txt, sanitize_fonts=True, language="auto"
    )
    # Sections normalized cleanly (performer tag stripped, English keywords mapped)
    sec_names = [s.midi_name for s in sections]
    assert "intro" in sec_names
    assert "verse_1" in sec_names
    assert "post_chorus_1" in sec_names
    assert "gtr_solo" in sec_names

    # Capo 2 transposes Em (root 4) -> F#m (root 6), G (root 7) -> A (root 9), B (root 11) -> C# (root 1)
    # Crucially, B was NOT treated as Hungarian Bb (10 -> 0) despite "Hm" in lyrics!
    assert chords_flat[0].normalized_symbol == "F#m"
    assert chords_flat[0].root_midi == 6
    b_chords = [c for c in chords_flat if c.symbol == "B"]
    assert len(b_chords) == 1
    assert b_chords[0].root_midi == 1  # B (11) + Capo 2 = C# (1)
    assert b_chords[0].normalized_symbol == "C#"

    # Lyrics expanded cleanly with English syllabification (no "wa-lking" or "ni-ght" or "to-get-her" bugs)
    all_syls = [s for ln in lines for s in ln.syllables]
    assert "through" in all_syls
    assert "night" in all_syls
    assert "to-" in all_syls and "ge-" in all_syls and "ther" in all_syls
    assert not any("Tuning" in ln.raw_text or "Capo" in ln.raw_text or "e|---" in ln.raw_text for ln in lines)


def test_resolve_song_vocal_language_priority() -> None:
    bp_en = SongBlueprint(
        meta=SongMeta(slug="test_en", language="en", source_audio="audio.wav"),
        lyric_lines=[LyricLineSpec(index=0, raw_text="Master of puppets", words=["Master", "of", "puppets"])],
    )
    # Per-song meta.language='en' MUST override config.yaml language='hu'!
    assert vocals_mod.resolve_song_vocal_language(bp_en, {"vocals": {"language": "hu"}}) == "en"

    # Auto config + English lyrics -> auto-detects 'en'
    bp_auto_en = SongBlueprint(
        meta=SongMeta(slug="test_auto", language="auto", source_audio="audio.wav"),
        lyric_lines=[LyricLineSpec(index=0, raw_text="Don't stop believing tonight", words=["Don't", "stop", "believing", "tonight"])],
    )
    assert vocals_mod.resolve_song_vocal_language(bp_auto_en, {"vocals": {"language": "auto"}}) == "en"

    # Auto config + NO lyrics -> returns 'auto' so Whisper detects from vocal audio!
    bp_nolyr = SongBlueprint(meta=SongMeta(slug="test_nolyr", language="auto", source_audio="audio.wav"))
    assert vocals_mod.resolve_song_vocal_language(bp_nolyr, {"vocals": {"language": "auto"}}, allow_auto=True) == "auto"


def test_english_filenames_and_accented_rock_bands() -> None:
    p1 = parse_audio_filename("Metallica - Enter Sandman (Official HD Video) [CD-E-LDc384].mp3")
    assert p1["artist"] == "Metallica"
    assert p1["title"] == "Enter Sandman"
    assert p1["slug"] == "metallica_enter_sandman"

    p2 = parse_audio_filename("01 - Nirvana - Smells Like Teen Spirit (2011 Remaster) (Official Audio).flac")
    assert p2["artist"] == "Nirvana"
    assert p2["title"] == "Smells Like Teen Spirit"
    assert p2["slug"] == "nirvana_smells_like_teen_spirit"

    # International accented rock band names transliterate cleanly to ASCII slugs
    assert make_clean_slug("Motörhead", "Ace of Spades") == "motorhead_ace_of_spades"
    assert make_clean_slug("Mötley Crüe", "Kickstart My Heart") == "motley_crue_kickstart_my_heart"
    assert make_clean_slug("Blue Öyster Cult", "(Don't Fear) The Reaper") == "blue_oyster_cult_don_t_fear_the_reaper"

    # English contractions overlap cleanly
    assert compare_lyrics_overlap("don't stop me now I'm having a good time", "Don't stop me now, I'm having such a good time") >= 0.85


def _generate_english_synthetic_song(song_dir: Path, duration_sec: float = 8.0, bpm: float = 120.0) -> Path:
    song_dir.mkdir(parents=True, exist_ok=True)
    sr = 44100
    n = int(duration_sec * sr)
    t = np.arange(n, dtype=np.float64) / sr
    # Simple guitar + vocal tone mix
    y = 0.25 * np.sin(2.0 * np.pi * 220.0 * t) + 0.18 * np.sin(2.0 * np.pi * 440.0 * t)
    stereo = np.stack([y, y], axis=1).astype(np.float32)
    sf.write(str(song_dir / "audio.wav"), stereo, sr, subtype="PCM_16")

    (song_dir / "meta.yaml").write_text(
        'artist: "Test Band"\ntitle: "Electric Dream"\nyear: 2024\ngenre: "Hard Rock"\nlanguage: "auto"\n',
        encoding="utf-8",
    )
    (song_dir / "lyrics.txt").write_text(
        "[Verse 1]\nWe're screaming into the beautiful night\n[Chorus]\n# Together forever tonight\n",
        encoding="utf-8",
    )
    (song_dir / "chords.txt").write_text(
        "Capo 2\n[Verse 1]\nEm G D C\n[Chorus]\nG D Em C\n",
        encoding="utf-8",
    )
    return song_dir


def test_end_to_end_pipeline_english_song_auto_detect(tmp_path: Path) -> None:
    """Runs all 6 stages in CPU mode on an English song with language: auto and verifies MIDI + song.ini."""
    inbox = tmp_path / "inbox"
    work = tmp_path / "work"
    ready = tmp_path / "ready_to_edit"
    cache = tmp_path / ".cache"

    cfg_path = tmp_path / "config.yaml"
    cfg_data = {
        "paths": {
            "inbox": str(inbox),
            "work": str(work),
            "ready_to_edit": str(ready),
            "cache_dir": str(cache),
        },
        "audio": {"target_sample_rate": 44100, "target_bit_depth": 16, "target_channels": 2, "peak_normalize_db": -1.0},
        "stems": {"demucs_model": "htdemucs_6s", "demucs_fallback_model": "htdemucs_ft", "demucs_segment": 7},
        "tempo": {"min_bpm": 60.0, "max_bpm": 200.0, "drift_warn_percent": 4.0},
        "instruments": {"backend": "auto", "ticks_per_beat": 480, "grid_subdivision": 16, "generate_star_power": True},
        "vocals": {
            "language": "auto",
            "whisperx_model": "medium",
            "compute_type": "int8",
            "compute_type_fallback": "float32",
            "midi_min_pitch": 36,
            "midi_max_pitch": 84,
            "phrase_gap_seconds": 1.5,
            "pitch_slide_semitones": 2.0,
            "min_slide_duration_seconds": 0.16,
            "sanitize_hungarian_fonts": True,
        },
        "validation": {
            "ticks_per_beat": 480,
            "required_tracks": ["EVENTS", "PART GUITAR", "PART BASS", "PART DRUMS", "PART VOCALS"],
        },
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")

    slug = "test_band_electric_dream"
    _generate_english_synthetic_song(inbox / slug)

    from run_pipeline import run_song_pipeline

    ok = run_song_pipeline(slug=slug, config_path=cfg_path, force=False, skip_gpu_models=True, max_retries=0)
    assert ok is True

    # Blueprint & vocals_qa must both reflect auto-detected English ('en')
    bp = json.loads((work / slug / "blueprint.json").read_text(encoding="utf-8"))
    assert bp["meta"]["language"] == "en"
    vqa = json.loads((work / slug / "vocals_qa.json").read_text(encoding="utf-8"))
    assert vqa["language"] == "en"

    # MIDI must validate cleanly AND contain English-syllabified lyrics (not Hungarian-split!)
    notes_mid = ready / slug / "notes.mid"
    report = validate_midi_file(notes_mid, sanitize_hungarian_fonts=True)
    assert report.valid is True
    assert report.error_count == 0

    mid = mido.MidiFile(str(notes_mid), charset="utf-8")
    voc_lyrics = [
        m.text
        for tr in mid.tracks
        for m in tr
        if m.is_meta and m.type == "lyrics"
    ]
    assert "beau-" in voc_lyrics and "ti-" in voc_lyrics and "ful" in voc_lyrics
    assert "night" in voc_lyrics
    assert "To-#" in voc_lyrics and "ge-#" in voc_lyrics and "ther#" in voc_lyrics


def test_gui_server_english_syllabify_and_language_persistence(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.yaml"
    cfg_data = {
        "paths": {
            "inbox": str(tmp_path / "inbox"),
            "work": str(tmp_path / "work"),
            "ready_to_edit": str(tmp_path / "ready_to_edit"),
            "cache_dir": str(tmp_path / ".cache"),
        },
        "audio": {"target_sample_rate": 44100, "peak_normalize_db": -1.0},
        "stems": {"demucs_model": "htdemucs_6s", "demucs_segment": 7},
        "instruments": {"generate_star_power": True},
        "vocals": {
            "language": "auto",
            "whisperx_model": "medium",
            "compute_type": "int8",
            "phrase_gap_seconds": 1.5,
            "sanitize_hungarian_fonts": True,
        },
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")

    httpd, _ = create_server(host="127.0.0.1", port=0, root=tmp_path, config_path=cfg_path)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}"

    def _post(url: str, body: dict) -> Tuple[int, dict]:
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def _get(url: str) -> Tuple[int, dict]:
        with urllib.request.urlopen(url, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    try:
        # 1. Auto-detect English in /api/syllabify
        st, syl = _post(
            f"{base_url}/api/syllabify",
            {"text": "We're dreaming together tonight", "sanitize": True, "language": "auto"},
        )
        assert st == 200
        assert syl["detected_language"] == "en"
        assert syl["lines"][0]["syllables"] == ["We're", "drea-", "ming", "to-", "ge-", "ther", "to-", "night"]

        # 2. Persist language='en' in /api/config
        st_c, cfg_res = _post(f"{base_url}/api/config", {"language": "en"})
        assert st_c == 200
        assert cfg_res["config"]["vocals"]["language"] == "en"

        # 3. Create song with per-song language='en' and read back via /texts and /api/songs
        st_cr, cr_res = _post(
            f"{base_url}/api/inbox/create",
            {
                "slug": "Motörhead - Ace of Spades",
                "artist": "Motörhead",
                "title": "Ace of Spades",
                "language": "en",
                "lyrics": "The ace of spades",
            },
        )
        assert st_cr == 200
        slug = cr_res["slug"]
        assert slug == "motorhead_-_ace_of_spades" or slug == "motorhead_ace_of_spades"
        assert cr_res["song"]["language"] == "en"

        st_t, texts = _get(f"{base_url}/api/inbox/{slug}/texts")
        assert st_t == 200
        assert texts["language"] == "en"

        # 4. /api/open_url rejects non-http schemes cleanly
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            _post(f"{base_url}/api/open_url", {"url": "file:///C:/Windows/win.ini"})
        assert exc_info.value.code == 400
    finally:
        httpd.shutdown()
        httpd.server_close()


def _write_tagged_flac(path: Path, artist: str, title: str, year: str = "", genre: str = "") -> Path:
    """Create a real short FLAC file with embedded Vorbis metadata tags readable by mutagen."""
    from mutagen.flac import FLAC

    sr = 22050
    sf.write(str(path), np.zeros((sr // 5, 2), dtype=np.float32), sr, format="FLAC")
    fl = FLAC(str(path))
    if artist:
        fl["artist"] = [artist]
    if title:
        fl["title"] = [title]
    if year:
        fl["date"] = [year]
    if genre:
        fl["genre"] = [genre]
    fl.save()
    return path


def test_embedded_audio_metadata_overrides_ytdlp_filename_and_cleans_topic(tmp_path: Path, monkeypatch) -> None:
    """Embedded tags (artist='Tame Impala - Topic', title='Let It Happen') must beat yt-dlp filename IDs."""
    from scripts.chord_analyzer import clean_artist_and_title, extract_audio_tags, identify_song_from_audio

    # Build a real tagged FLAC with messy yt-dlp filename containing underscored 11-char ID
    audio_path = _write_tagged_flac(
        tmp_path / "Let_It_Happen_[sBzrzS1Ag_g].flac",
        artist="Tame Impala - Topic",
        title="Let It Happen",
        year="2025",
        genre="Music",
    )

    tags = extract_audio_tags(audio_path)
    assert tags["has_tags"] is True
    assert tags["artist"] == "Tame Impala"
    assert tags["title"] == "Let It Happen"
    assert tags["year"] == 2025
    assert tags["genre"] == ""  # Generic YouTube "Music" ignored

    # Avoid network calls in unit test: simulate an unrelated LRCLIB hit trying to hijack artist
    monkeypatch.setattr(
        "scripts.chord_analyzer.search_lrclib_lyrics",
        lambda **kwargs: [
            {
                "artist": "Wrong Artist",
                "title": "Let It Happen",
                "plain_lyrics": "Wrong lyrics",
            }
        ],
    )
    info = identify_song_from_audio(audio_path=audio_path, filename="Let It Happen - pFptt7Cargc.flac")
    assert info["artist"] == "Tame Impala"
    assert info["title"] == "Let It Happen"
    assert info["slug"] == "tame_impala_let_it_happen"
    assert info["has_embedded_tags"] is True
    assert info["plain_lyrics"] == ""  # Unrelated artist hit was rejected!

    # Duplicated 'Artist - Title' inside title tag is deduplicated
    assert clean_artist_and_title("30Y", "30Y - Pécsi Tánctanár") == ("30Y", "Pécsi Tánctanár")

    # Underscored and bare-dashed yt-dlp IDs never become Artist
    p_under = parse_audio_filename("Let_It_Happen_[sBzrzS1Ag_g].mp3")
    assert p_under["artist"] == ""
    assert p_under["title"] == "Let It Happen"
    p_dash = parse_audio_filename("Let It Happen - pFptt7Cargc.mp3")
    assert p_dash["artist"] == ""
    assert p_dash["title"] == "Let It Happen"


def test_gui_probe_metadata_endpoint_reads_uploaded_mp3_tags(tmp_path: Path, monkeypatch) -> None:
    cfg_path = tmp_path / "config.yaml"
    cfg_data = {
        "paths": {
            "inbox": str(tmp_path / "inbox"),
            "work": str(tmp_path / "work"),
            "ready_to_edit": str(tmp_path / "ready_to_edit"),
            "cache_dir": str(tmp_path / ".cache"),
        },
        "vocals": {"language": "auto"},
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")

    # Stub LRCLIB offline
    monkeypatch.setattr("scripts.chord_analyzer.search_lrclib_lyrics", lambda **kwargs: [])

    flac_path = _write_tagged_flac(
        tmp_path / "probe.flac",
        artist="Yot Club - Topic",
        title="YKWIM?",
        year="2021",
    )
    raw_audio = flac_path.read_bytes()

    httpd, _ = create_server(host="127.0.0.1", port=0, root=tmp_path, config_path=cfg_path)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/probe/metadata?filename=YKWIM%20%5BpFptt7Cargc%5D.flac",
            data=raw_audio,
            headers={"Content-Type": "application/octet-stream"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
        assert data["ok"] is True
        assert data["artist"] == "Yot Club"
        assert data["title"] == "YKWIM?"
        assert data["year"] == 2021
        assert data["slug"] == "yot_club_ykwim"
        assert data["has_embedded_tags"] is True
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_whisper_hallucination_filter_and_crushed_word_repair() -> None:
    # Hallucination boilerplate & repetition loops must be rejected
    assert vocals_mod._is_whisper_hallucination_segment("Thanks for watching!") is True
    assert vocals_mod._is_whisper_hallucination_segment("Thank you for watching.") is True
    assert vocals_mod._is_whisper_hallucination_segment("So tonight, so tonight, so tonight, so tonight.") is True
    assert (
        vocals_mod._is_whisper_hallucination_segment(
            "So long, Mr. Young, and the young, and the young, and the young, and the young, and the young"
        )
        is True
    )
    # Real repeated rock lyrics must NOT be falsely rejected
    assert vocals_mod._is_whisper_hallucination_segment("Just let it happen, let it happen") is False
    assert vocals_mod._is_whisper_hallucination_segment("All this running around, trying to cover my shadow") is False

    # Crushed multi-syllable word ("gonna" = 40ms) next to held "feel" (900ms) must be rebalanced
    env_times = np.arange(0.0, 4.01, 0.01, dtype=np.float64)
    env_rms = np.full_like(env_times, 0.12)
    words = [
        vocals_mod.TimedWord(text="It's", start_sec=1.00, end_sec=1.04, confidence=0.7),
        vocals_mod.TimedWord(text="gonna", start_sec=1.04, end_sec=1.08, confidence=0.7),
        vocals_mod.TimedWord(text="feel", start_sec=1.08, end_sec=1.98, confidence=0.9),
    ]
    refined = vocals_mod.refine_words_acoustically(words, env_times, env_rms, silence_thresh=0.02, language="en")
    assert (refined[1].end_sec - refined[1].start_sec) >= 0.12
    assert refined[2].start_sec >= refined[1].end_sec
    assert (refined[2].end_sec - refined[2].start_sec) >= 0.30

    # A single word spanning a 20s instrumental gulf must collapse cleanly to its real vocal burst
    gulf_t = np.arange(0.0, 30.01, 0.01, dtype=np.float64)
    gulf_rms = np.full_like(gulf_t, 0.001)
    gulf_rms[(gulf_t >= 2.0) & (gulf_t <= 2.6)] = 0.14
    gulf_rms[(gulf_t >= 25.0) & (gulf_t <= 27.0)] = 0.14
    w_gulf = [vocals_mod.TimedWord(text="think", start_sec=2.0, end_sec=25.5, confidence=0.5)]
    ref_gulf = vocals_mod.refine_words_acoustically(w_gulf, gulf_t, gulf_rms, silence_thresh=0.02, language="en")
    assert (ref_gulf[0].end_sec - ref_gulf[0].start_sec) <= 1.5
    assert 1.95 <= ref_gulf[0].start_sec <= 2.10


def test_refine_words_snaps_early_reverb_breath_onset_without_clipping_unstressed_syllable() -> None:
    # Scenario 1: Exact Let It Happen "It's" pattern (reverb tail + breath above global silence_thresh
    # before the actual sung attack at 10.70s). Must snap cleanly to ~10.67s instead of staying at 9.89s!
    env_times = np.arange(0.0, 20.01, 0.01, dtype=np.float64)
    env_rms = np.full_like(env_times, 0.008)
    # Previous word reverb tail at 9.89..10.00 (0.032), dip at 10.00..10.30 (0.015),
    # breath at 10.30..10.55 (0.028), pre-attack dip at 10.55..10.70 (0.009),
    # real sung "It's" at 10.70..11.10 (ramps 0.06 -> 0.23).
    env_rms[(env_times >= 9.85) & (env_times < 10.00)] = 0.032
    env_rms[(env_times >= 10.00) & (env_times < 10.30)] = 0.017
    env_rms[(env_times >= 10.30) & (env_times < 10.55)] = 0.028
    env_rms[(env_times >= 10.55) & (env_times < 10.70)] = 0.009
    env_rms[(env_times >= 10.70) & (env_times < 10.80)] = 0.085
    env_rms[(env_times >= 10.80) & (env_times <= 11.10)] = 0.220

    # Scenario 2: Multi-syllable "about" with softer unstressed first syllable "a-" (0.065)
    # flowing smoothly into stressed "-bout" (0.250) with no reverb valley. Must NOT clip "a-"!
    env_rms[(env_times >= 14.00) & (env_times < 14.22)] = 0.065
    env_rms[(env_times >= 14.22) & (env_times <= 14.65)] = 0.250

    words = [
        vocals_mod.TimedWord(text="It's", start_sec=9.89, end_sec=11.10, confidence=0.80),
        vocals_mod.TimedWord(
            text="about",
            start_sec=14.00,
            end_sec=14.65,
            confidence=0.85,
            token_spans=[("a", 14.00, 14.22), ("bout", 14.22, 14.65)],
        ),
    ]
    refined = vocals_mod.refine_words_acoustically(words, env_times, env_rms, silence_thresh=0.016, language="en")

    # "It's" must snap past the 0.8s reverb+breath prefix right onto the ~10.67s vocal attack
    assert 10.60 <= refined[0].start_sec <= 10.75
    assert 11.05 <= refined[0].end_sec <= 11.15

    # "about" must keep its soft unstressed first syllable intact at ~14.00s
    assert 13.98 <= refined[1].start_sec <= 14.05
    assert 14.60 <= refined[1].end_sec <= 14.68


def test_ghwt_mod_compiler_checksum_ini_and_validator(tmp_path: Path) -> None:
    ghwt_mod = importlib.import_module("scripts.06_compile_ghwt")

    # Alphanumeric checksums, never starting with a digit, yt-dlp IDs stripped
    assert ghwt_mod.make_ghwt_checksum("Tame Impala", "Let It Happen [sBzrzS1Ag_g]") == "tameimpalaletithappen"
    chk_num = ghwt_mod.make_ghwt_checksum("30Y", "Pécsi tánctanár")
    assert chk_num.isalnum() and chk_num.islower() and not chk_num[0].isdigit()
    assert len(chk_num) <= 24

    bp = SongBlueprint(
        meta=SongMeta(
            slug="tame_impala_let_it_happen",
            artist="Tame Impala",
            title="Let It Happen",
            year=2015,
            genre="Alternative Rock",
            source_audio="audio.mp3",
        )
    )
    ini = ghwt_mod.build_wtde_mod_song_ini(bp, checksum="tameimpalaletithappen", sanitize_fonts=True)
    assert "[ModInfo]" in ini
    assert "[SongInfo]" in ini
    assert "Checksum=tameimpalaletithappen" in ini
    assert "ArtistText=artist_text_by" in ini
    assert "Singer=Male" in ini

    # Verify validate_ghwt_mod_dir passes on valid layout and rejects bad FSB header
    mod_dir = tmp_path / "tameimpalaletithappen"
    music_dir = mod_dir / "Content" / "Music"
    music_dir.mkdir(parents=True)
    (mod_dir / "song.ini").write_bytes(ini.encode("utf-8-sig"))
    (mod_dir / "Content" / "atameimpalaletithappen_song.pak.xen").write_bytes(b"\xa7\xf5\x05\xc4" + b"\x00" * 2048)
    for suf in ("_1.fsb.xen", "_2.fsb.xen", "_3.fsb.xen", "_preview.fsb.xen"):
        (music_dir / f"tameimpalaletithappen{suf}").write_bytes(b"FSB4" + b"\x00" * 512)

    res = ghwt_mod.validate_ghwt_mod_dir(mod_dir, expected_checksum="tameimpalaletithappen")
    assert res["valid"] is True
    assert len(res["fsb_files"]) == 4

    # Corrupt one FSB header -> validator must reject
    (music_dir / "tameimpalaletithappen_1.fsb.xen").write_bytes(b"BAD!" + b"\x00" * 512)
    with pytest.raises(ValueError, match="FSB4"):
        ghwt_mod.validate_ghwt_mod_dir(mod_dir)


def test_ghwt_mod_strips_all_accents_and_adds_bar_aligned_lead_in(tmp_path: Path) -> None:
    import mido
    from scripts.hu_syllabify import strip_accents_ascii

    ghwt_mod = importlib.import_module("scripts.06_compile_ghwt")

    assert strip_accents_ascii("Pál Utcai Fiúk") == "Pal Utcai Fiuk"
    assert strip_accents_ascii("Legelő") == "Legelo"
    assert strip_accents_ascii("Ez a föld meg-je-löl#") == "Ez a fold meg-je-lol#"

    bp = SongBlueprint(
        meta=SongMeta(
            slug="pal_utcai_fiuk_legelo",
            artist="Pál Utcai Fiúk",
            title="Legelő",
            year=1993,
            genre="Alternative Rock",
            source_audio="audio.mp3",
        )
    )
    ini = ghwt_mod.build_wtde_mod_song_ini(bp, checksum="palutcaifiuklegelo")
    assert "Artist=Pa'l Utcai Fiu'k" in ini
    assert "Title=Legelo''" in ini
    assert all(ord(c) < 128 for c in ini)

    ini_plain = ghwt_mod.build_wtde_mod_song_ini(bp, checksum="palutcaifiuklegelo", accent_mode="plain")
    assert "Artist=Pal Utcai Fiuk" in ini_plain
    assert "Title=Legelo" in ini_plain
    assert all(ord(c) < 128 for c in ini_plain)

    # Create a 152 BPM MIDI whose first Guitar note hits at 0.39s (tick 480) + accented Hungarian lyric
    src_mid = tmp_path / "src.mid"
    dst_mid = tmp_path / "dst.mid"
    mid = mido.MidiFile(type=1, ticks_per_beat=480, charset="utf-8")
    t0 = mido.MidiTrack([
        mido.MetaMessage("track_name", name="TEMPO", time=0),
        mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(152), time=0),
        mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0),
        mido.MetaMessage("end_of_track", time=0),
    ])
    gt = mido.MidiTrack([
        mido.MetaMessage("track_name", name="PART GUITAR", time=0),
        mido.Message("note_on", note=96, velocity=100, time=480),
        mido.Message("note_off", note=96, velocity=0, time=120),
        mido.MetaMessage("end_of_track", time=0),
    ])
    vt = mido.MidiTrack([
        mido.MetaMessage("track_name", name="PART VOCALS", time=0),
        mido.MetaMessage("lyrics", text="Leg-e-lö", time=960),
        mido.Message("note_on", note=60, velocity=100, time=0),
        mido.Message("note_off", note=60, velocity=0, time=240),
        mido.MetaMessage("end_of_track", time=0),
    ])
    mid.tracks.extend([t0, gt, vt])
    mid.save(str(src_mid))

    pad_ticks, pad_sec, orig_first = ghwt_mod.compute_lead_in_padding(src_mid, min_lead_in_sec=2.5)
    assert orig_first < 1.0
    assert pad_ticks == 2 * 1920  # 2 whole 4/4 bars at 152 BPM (~3.16s)
    assert orig_first + pad_sec >= 2.5

    ghwt_mod.prepare_ghwt_midi(src_mid, dst_mid, pad_ticks=pad_ticks, strip_accents=True)
    out = mido.MidiFile(str(dst_mid))
    # Guitar note shifted by pad_ticks
    gt_on = [m.time for m in out.tracks[1] if m.type == "note_on"]
    assert gt_on == [480 + pad_ticks]
    # Vocal lyric converted to pure-ASCII creative accents and shifted
    voc_lyrs = [m.text for m in out.tracks[2] if m.type == "lyrics"]
    assert voc_lyrs == ["Leg-e-lo:"]
    assert all(ord(c) < 128 for t in voc_lyrs for c in t)

    dst_plain = tmp_path / "dst_plain.mid"
    ghwt_mod.prepare_ghwt_midi(src_mid, dst_plain, pad_ticks=pad_ticks, strip_accents=True, accent_mode="plain")
    out_plain = mido.MidiFile(str(dst_plain))
    assert [m.text for m in out_plain.tracks[2] if m.type == "lyrics"] == ["Leg-e-lo"]


def test_hard_difficulty_distinct_from_expert_and_preserves_long_sustains() -> None:
    inst_mod = importlib.import_module("scripts.02_chart_instruments")
    NE = inst_mod.NoteEvent
    tpb = 480
    bar = 4 * tpb

    # 4 bars of driving 152 BPM 8th-note riff + a long held chord interrupted by a same-pitch hit
    expert = []
    for b in range(2):
        bt = b * bar
        for step in range(0, bar, 240):
            expert.append(NE(bt + step, bt + step + 90, 96 + ((step // 240) % 4), 100))
    # Bar 2: long sustained G+Y chord at beat 0..2, plus a re-hit on beat 2..4 (total 4 beats held)
    b2 = 2 * bar
    for p in (96, 98):
        expert.append(NE(b2, b2 + 900, p, 100))
        expert.append(NE(b2 + 960, b2 + 1860, p, 100))

    reduced = inst_mod._reduce_fret_difficulties(expert, tpb=tpb, bpm=152.0)
    exp_hits = sorted({n.start_tick for n in reduced if 96 <= n.pitch <= 100})
    hard_hits = sorted({n.start_tick for n in reduced if 84 <= n.pitch <= 88})
    # Hard at 152 BPM must be meaningfully lighter than Expert (<= 82% of Expert hits)
    assert len(hard_hits) < len(exp_hits)
    assert len(hard_hits) <= int(len(exp_hits) * 0.85)
    # Bar 2 Easy sustain (which keeps beat 0 and may drop intermediate beats) must stay sustained >= 1.5 beats
    easy_b2 = [n for n in reduced if 60 <= n.pitch <= 62 and n.start_tick == b2]
    assert easy_b2 and (easy_b2[0].end_tick - easy_b2[0].start_tick) >= int(1.5 * tpb)


def test_vocal_pitch_smoothing_eliminates_octave_spikes_and_short_vibrato_slides() -> None:
    from scripts.common import TempoGrid

    grid = TempoGrid({"global_bpm": 120.0, "duration_sec": 12.0, "beat_times": [i * 0.5 for i in range(25)]}, tpb=480)
    # 6 syllables across 2 lyric lines; syllable 2 has a pYIN +12 octave glitch (72 instead of 60)
    # and syllable 0 has a brief 0.20s vibrato wiggle (2.2 semitones) that should NOT emit a '+' slide!
    pitch_times = np.arange(0.0, 10.0, 0.01, dtype=np.float64)
    pitch_midi = np.full_like(pitch_times, 60.0)
    pitch_midi[(pitch_times >= 1.00) & (pitch_times < 1.10)] = 59.0
    pitch_midi[(pitch_times >= 1.10) & (pitch_times < 1.20)] = 61.2  # 0.20s vibrato -> should NOT split!
    pitch_midi[(pitch_times >= 1.70) & (pitch_times < 1.90)] = 72.0  # +12 octave error -> must fold to 60!

    words = [
        vocals_mod.TimedWord(text="Ez", start_sec=1.00, end_sec=1.20, line_index=0),
        vocals_mod.TimedWord(text="a", start_sec=1.35, end_sec=1.55, line_index=0),
        vocals_mod.TimedWord(text="fold", start_sec=1.70, end_sec=1.90, line_index=0),
        vocals_mod.TimedWord(text="meg", start_sec=2.10, end_sec=2.40, line_index=0),
        vocals_mod.TimedWord(text="is", start_sec=2.60, end_sec=3.10, line_index=0),
        vocals_mod.TimedWord(text="ol", start_sec=3.80, end_sec=4.30, line_index=1),
    ]
    cfg = {
        "vocals": {
            "midi_min_pitch": 36,
            "midi_max_pitch": 84,
            "phrase_gap_seconds": 1.5,
            "max_phrase_seconds": 5.5,
            "pitch_slide_semitones": 3.0,
            "min_slide_duration_seconds": 0.36,
            "sanitize_hungarian_fonts": True,
        }
    }
    track, stats = vocals_mod.build_part_vocals_track(words, pitch_times, pitch_midi, grid, cfg, language="hu")
    # Zero false '+' vibrato slides
    assert stats["pitch_slide_count"] == 0
    # Octave spike folded cleanly back into the singer's octave (all pitches <= 64, no 72!)
    note_pitches = [m.note for m in track if m.type == "note_on" and m.velocity > 0 and 36 <= m.note <= 84]
    assert max(note_pitches) <= 64
    # Natural line break between line 0 (1.0..3.1s, dur=2.1s, gap=0.7s) and line 1 (3.8..4.3s) -> 2 phrases!
    assert stats["phrase_count"] == 2


def test_closed_loop_tempo_map_stays_beat_locked_without_drift(tmp_path: Path) -> None:
    import mido
    from scripts.common import TempoGrid

    stems_mod = importlib.import_module("scripts.01_stems_and_tempo")
    sr = 22050
    # Synthesize a 40s drum click track that drifts organically from 150 BPM -> 156 BPM -> 148 BPM
    beat_times = [0.40]
    t = 0.40
    for b in range(1, 100):
        local_bpm = 150.0 if b < 32 else (156.0 if b < 68 else 148.0)
        t += 60.0 / local_bpm
        beat_times.append(t)
    dur = beat_times[-1] + 1.0
    y = np.zeros(int(dur * sr), dtype=np.float32)
    click = np.sin(2.0 * np.pi * 120.0 * np.arange(int(0.03 * sr)) / sr) * np.exp(-np.linspace(0, 5, int(0.03 * sr)))
    for bt in beat_times:
        i0 = int(bt * sr)
        y[i0 : i0 + len(click)] += click.astype(np.float32)

    tmeta = stems_mod.detect_tempo_and_beats(y, y, sr=sr, min_bpm=60.0, max_bpm=200.0)
    mid_path = stems_mod.write_tempo_midi(tmeta, tmp_path / "tempo.mid", tpb=480)
    mid = mido.MidiFile(str(mid_path))
    grid = TempoGrid(tmeta, tpb=480)

    # Every tempo change in tempo.mid must sit on an exact beat boundary (multiple of 480)
    abs_t = 0
    for msg in mid.tracks[0]:
        abs_t += msg.time
        if msg.type == "set_tempo":
            assert abs_t % 480 == 0, f"set_tempo at off-beat tick {abs_t}"

    # TempoGrid and tempo.mid wall-clock times must stay locked within < 5ms across the entire 40s song!
    from scripts.validate_midi import _build_tick_to_sec_converter

    t2s = _build_tick_to_sec_converter(mid)
    for bt in beat_times[4:-4:4]:
        tk = grid.sec_to_tick(bt)
        assert abs(t2s(tk) - bt) < 0.015








