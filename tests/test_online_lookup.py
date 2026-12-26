"""Comprehensive unit tests for online discovery, capo-aware chord verification, and song diagnostics."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

import numpy as np
import soundfile as sf

from scripts.chord_analyzer import (
    analyze_chords_from_audio,
    verify_chords_against_detected,
)
from scripts.online_lookup import (
    diagnose_song_issues,
    download_youtube_audio,
    find_and_verify_chords,
    is_youtube_url,
    lookup_song_metadata,
    search_online_chords,
    search_youtube,
)


def _synth_chord_wav(path: Path, chords: List[List[float]], bar_sec: float = 2.0, sr: int = 22050) -> Path:
    """Write a clean harmonic multi-bar WAV (e.g. Am -> C -> G) for deterministic chord tests."""
    chunks: List[np.ndarray] = []
    n = int(round(bar_sec * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    env = np.minimum(1.0, t / 0.03) * np.minimum(1.0, (bar_sec - t) / 0.05)
    for freqs in chords:
        sig = np.zeros(n, dtype=np.float32)
        for f in freqs:
            sig += 0.25 * np.sin(2.0 * np.pi * f * t) + 0.10 * np.sin(2.0 * np.pi * 2.0 * f * t)
        chunks.append((sig * env).astype(np.float32))
    audio = np.concatenate(chunks)
    sf.write(str(path), audio, sr, subtype="PCM_16")
    return path


# ---------------------------------------------------------------------------
# 1. YouTube URL detection, search, and download
# ---------------------------------------------------------------------------


def test_is_youtube_url() -> None:
    assert is_youtube_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
    assert is_youtube_url("https://youtu.be/dQw4w9WgXcQ")
    assert is_youtube_url("https://music.youtube.com/watch?v=u4GtXE6tMzs&feature=share")
    assert is_youtube_url("https://www.youtube.com/shorts/abcDEF12345")
    assert is_youtube_url("youtube.com/watch?v=dQw4w9WgXcQ")

    assert not is_youtube_url("30Y Pécsi Tánctanár")
    assert not is_youtube_url("https://www.youtube.com/")
    assert not is_youtube_url("https://www.youtube.com/watch")
    assert not is_youtube_url("https://vimeo.com/123456")
    assert not is_youtube_url("")


def test_search_youtube_query_and_direct_url() -> None:
    search_lines = "\n".join(
        [
            json.dumps(
                {
                    "id": "u4GtXE6tMzs",
                    "title": "30Y - Pécsi Tánctanár (Official Video)",
                    "uploader": "30Y Official",
                    "duration": 215,
                    "upload_date": "20100514",
                }
            ),
            json.dumps(
                {
                    "id": "long1234567",
                    "title": "30Y Full Album Live at Orfű",
                    "uploader": "RockChannel",
                    "duration": 3600,
                    "upload_date": "20220620",
                }
            ),
            json.dumps(
                {
                    "id": "shrt1234567",
                    "title": "30Y Teaser",
                    "uploader": "30Y - Topic",
                    "duration": 18,
                    "release_year": 2023,
                }
            ),
        ]
    )

    with (
        patch("scripts.online_lookup.find_ytdlp", return_value="yt-dlp"),
        patch(
            "scripts.online_lookup.subprocess.run",
            return_value=subprocess.CompletedProcess(args=["yt-dlp"], returncode=0, stdout=search_lines, stderr=""),
        ) as mock_run,
    ):
        results = search_youtube("30Y Pécsi Tánctanár", limit=5)

    assert "--flat-playlist" in mock_run.call_args[0][0]
    assert len(results) == 3
    assert results[0]["id"] == "u4GtXE6tMzs"
    assert results[0]["url"] == "https://www.youtube.com/watch?v=u4GtXE6tMzs"
    assert results[0]["parsed_artist"] == "30Y"
    assert results[0]["parsed_title"] == "Pécsi Tánctanár"
    assert results[0]["upload_year"] == 2010
    assert results[0]["warnings"] == []

    assert any("Long video" in w for w in results[1]["warnings"])
    assert any("Very short clip" in w for w in results[2]["warnings"])
    assert results[2]["upload_year"] == 2023

    # Direct URL probe mode uses --dump-single-json
    single_json = json.dumps(
        {
            "id": "sBzrzS1Ag_g",
            "webpage_url": "https://www.youtube.com/watch?v=sBzrzS1Ag_g",
            "title": "YKWIM?",
            "artist": "Yot Club",
            "track": "YKWIM?",
            "uploader": "Yot Club - Topic",
            "duration": 212,
            "release_year": 2019,
        }
    )
    with (
        patch("scripts.online_lookup.find_ytdlp", return_value="yt-dlp"),
        patch(
            "scripts.online_lookup.subprocess.run",
            return_value=subprocess.CompletedProcess(args=["yt-dlp"], returncode=0, stdout=single_json, stderr=""),
        ) as mock_run2,
    ):
        direct = search_youtube("https://youtu.be/sBzrzS1Ag_g")

    assert "--dump-single-json" in mock_run2.call_args[0][0]
    assert len(direct) == 1
    assert direct[0]["parsed_artist"] == "Yot Club"
    assert direct[0]["parsed_title"] == "YKWIM?"
    assert direct[0]["upload_year"] == 2019


def test_download_youtube_audio_mocked(tmp_path: Path) -> None:
    info = {
        "id": "sBzrzS1Ag_g",
        "webpage_url": "https://www.youtube.com/watch?v=sBzrzS1Ag_g",
        "title": "Yot Club - YKWIM? (Official Audio)",
        "uploader": "Yot Club - Topic",
        "duration": 212,
        "release_year": 2019,
    }

    def fake_run(cmd: List[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        (tmp_path / "audio.m4a").write_bytes(b"fake-m4a-data")
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=json.dumps(info) + "\n", stderr="")

    with (
        patch("scripts.online_lookup.find_ytdlp", return_value="yt-dlp"),
        patch("scripts.online_lookup.shutil.which", return_value="ffmpeg"),
        patch("scripts.online_lookup.subprocess.run", side_effect=fake_run),
    ):
        res = download_youtube_audio("https://youtu.be/sBzrzS1Ag_g", tmp_path, preferred_format="m4a")

    assert res["filename"] == "audio.m4a"
    assert Path(res["audio_path"]).is_file()
    assert res["artist"] == "Yot Club"
    assert res["title"] == "YKWIM?"
    assert res["year"] == 2019
    assert res["duration_sec"] == 212.0


# ---------------------------------------------------------------------------
# 2. Multi-API Metadata Lookup (Year Auto-Fill & Duration/Artist Guard)
# ---------------------------------------------------------------------------


def test_lookup_song_metadata_year_autofill_and_duration_guard() -> None:
    itunes_payload = {
        "results": [
            {
                # Wrong artist & wrong duration with identical title
                "artistName": "Karan Aujla",
                "trackName": "YKWIM",
                "releaseDate": "2023-08-18T12:00:00Z",
                "primaryGenreName": "Punjabi",
                "collectionName": "Making Memories",
                "trackTimeMillis": 162000,
            },
            {
                # Right song (slightly newer remaster/reissue date on iTunes)
                "artistName": "Yot Club",
                "trackName": "YKWIM?",
                "releaseDate": "2021-01-15T12:00:00Z",
                "primaryGenreName": "Indie Rock",
                "collectionName": "Bipolar",
                "trackTimeMillis": 212000,
            },
        ]
    }
    mb_payload = {
        "recordings": [
            {
                "title": "YKWIM?",
                "length": 212500,
                "first-release-date": "2019-06-14",
                "artist-credit": [{"name": "Yot Club", "joinphrase": ""}],
                "releases": [{"title": "Bipolar", "date": "2019-06-14"}],
                "tags": [{"name": "indie rock", "count": 4}],
            }
        ]
    }
    lrc_payload = [
        {
            "artist": "Karan Aujla",
            "title": "YKWIM",
            "album": "Making Memories",
            "duration": 162.0,
            "plain_lyrics": "Wrong song Punjabi lyrics",
            "source": "lrclib.net",
        },
        {
            "artist": "Yot Club",
            "title": "YKWIM?",
            "album": "Bipolar",
            "duration": 212.0,
            "plain_lyrics": "I could wait for you\nYou know what I mean",
            "source": "lrclib.net",
        },
    ]

    def fake_http_json(url: str, **_kwargs: Any):
        if "itunes.apple.com" in url:
            return itunes_payload, None
        if "musicbrainz.org" in url:
            return mb_payload, None
        return None, "unexpected url"

    with (
        patch("scripts.online_lookup._http_get_json", side_effect=fake_http_json),
        patch("scripts.online_lookup.search_lrclib_lyrics", return_value=lrc_payload),
    ):
        meta = lookup_song_metadata(artist="Yot Club", title="YKWIM?", duration_sec=212.0)

    assert meta["artist"] == "Yot Club"
    assert meta["title"] == "YKWIM?"
    # MusicBrainz earliest original release year (2019) beats iTunes reissue (2021)
    assert meta["year"] == 2019
    assert meta["genre"] == "Indie Rock"
    assert meta["album"] == "Bipolar"
    assert "You know what I mean" in meta["plain_lyrics"]
    assert meta["lyrics_source"] == "lrclib.net"
    assert set(meta["matched_sources"]) == {"itunes", "musicbrainz", "lrclib"}
    assert meta["confidence"] >= 0.85


def test_lookup_song_metadata_rejects_wrong_duration_when_only_title_matches() -> None:
    itunes_payload = {
        "results": [
            {
                "artistName": "Some Cover Band",
                "trackName": "Mystery Track",
                "releaseDate": "2020-01-01T00:00:00Z",
                "primaryGenreName": "Pop",
                "collectionName": "Covers",
                "trackTimeMillis": 410000,  # 200 seconds off!
            }
        ]
    }
    with (
        patch("scripts.online_lookup._http_get_json", side_effect=[(itunes_payload, None), ({"recordings": []}, None)]),
        patch("scripts.online_lookup.search_lrclib_lyrics", return_value=[]),
    ):
        meta = lookup_song_metadata(title="Mystery Track", duration_sec=210.0)

    assert meta["matched_sources"] == []
    assert meta["year"] is None
    assert meta["warnings"]


# ---------------------------------------------------------------------------
# 3. Smart Capo-Aware Chord Verification & Pre-Stem Raw Audio Chord Analysis
# ---------------------------------------------------------------------------


def test_verify_chords_against_detected_capo_plus_2() -> None:
    # Written shapes: Am F C G -> with Capo +2 sounds as Bm G D A
    res = verify_chords_against_detected("[Verse 1]\nAm F C G", ["Bm", "G", "D", "A", "Bm"])
    assert res is not None
    assert res["user_unique_roots"] == 4
    assert res["user_chord_count"] == 4
    assert res["match_percent"] == 50  # only G and A overlap untransposed
    assert res["suggested_capo"] == 2
    assert res["transposed_match_percent"] == 100
    assert "CAPO 2" in res["verdict"]

    # Untransposed already optimal -> suggested_capo == 0
    exact = verify_chords_against_detected("[Verse 1] Am F C G", ["Am", "F", "C", "G"])
    assert exact is not None
    assert exact["suggested_capo"] == 0
    assert exact["transposed_match_percent"] == 100
    assert exact["verdict"] == "STRONG MATCH"


def test_analyze_chords_from_audio_synthetic_am_c_g(tmp_path: Path) -> None:
    # Am (A3=220, C4=261.63, E4=329.63), C (C4, E4, G4=392), G (G3=196, B3=246.94, D4=293.66)
    am = [220.0, 261.63, 329.63]
    c_maj = [261.63, 329.63, 392.0]
    g_maj = [196.0, 246.94, 293.66]
    wav = _synth_chord_wav(tmp_path / "am_c_g.wav", [am, c_maj, g_maj, am], bar_sec=2.0, sr=22050)

    analysis = analyze_chords_from_audio(wav, bpm=120.0, user_chords_text="[Verse 1] Am C G")
    assert analysis["bar_count"] == 4
    assert analysis["key"] in ("Am", "C", "G")
    assert "Key:" in analysis["chords_text"]
    assert analysis["verification"] is not None
    assert analysis["verification"]["match_percent"] >= 66


# ---------------------------------------------------------------------------
# 4. Public Chord Search & Audio Verification Orchestration
# ---------------------------------------------------------------------------


def test_search_online_chords_and_graceful_antibot_handling() -> None:
    songsterr_json = [
        {
            "songId": 9991,
            "artist": "30Y",
            "title": "Pécsi Tánctanár",
            "tracks": [{"instrument": "Electric Guitar"}, {"instrument": "Bass"}],
        }
    ]
    gt_search_html = '<a href="/hu/tabs/30y/pecsi-tanctanar">30Y - Pécsi Tánctanár</a>'
    gt_tab_html = """
    <html><body>
      <pre>
      [Intro]
      Am   F   C   G
      Am   F   C   G
      [Verse 1]
      Am         F
      Valami szöveg itt
      C          G
      Másik sor itt
      </pre>
    </body></html>
    """

    def fake_get_text(url: str, **_kwargs: Any):
        if "gitartab.hu/hu/search" in url:
            return gt_search_html, None
        if "gitartab.hu/hu/tabs/30y/pecsi-tanctanar" in url:
            return gt_tab_html, None
        return None, "HTTP 403 (rate-limited or access blocked)"

    with (
        patch("scripts.online_lookup._http_get_json", return_value=(songsterr_json, None)),
        patch("scripts.online_lookup._http_get_text", side_effect=fake_get_text),
    ):
        res = search_online_chords("30Y", "Pécsi Tánctanár")

    assert res["found"] is True
    assert res["source"] == "gitartab.hu"
    assert "Am" in res["chords_text"] and "C" in res["chords_text"]
    assert "songsterr.com/a/wsa/" in res["songsterr_url"]

    # CAPTCHA / 403 on all sites must never raise and must record notes
    with (
        patch("scripts.online_lookup._http_get_json", return_value=(None, "HTTP 429 (rate-limited or access blocked)")),
        patch("scripts.online_lookup._http_get_text", return_value=(None, "blocked by anti-bot/CAPTCHA challenge")),
    ):
        blocked = search_online_chords("Artist", "Song")

    assert blocked["found"] is False
    assert blocked["chords_text"] == ""
    assert any("CAPTCHA" in n or "429" in n for n in blocked["notes"])


def test_find_and_verify_chords_verified_capo_and_mismatch_fallback(tmp_path: Path) -> None:
    # Build synthetic Am -> C -> G -> Am WAV
    am = [220.0, 261.63, 329.63]
    c_maj = [261.63, 329.63, 392.0]
    g_maj = [196.0, 246.94, 293.66]
    wav = _synth_chord_wav(tmp_path / "song.wav", [am, c_maj, g_maj, am], bar_sec=2.0, sr=22050)

    # Case A: Verified online match
    online_good = {
        "found": True,
        "chords_text": "[Verse 1]\nAm  C  G  Am",
        "source": "gitartab.hu",
        "source_url": "https://www.gitartab.hu/hu/tabs/test",
        "songsterr_url": "",
        "candidates": [],
        "notes": [],
    }
    with patch("scripts.online_lookup.search_online_chords", return_value=online_good):
        good_res = find_and_verify_chords("Band", "Song", audio_path=wav, bpm=120.0)
    assert good_res["status"] == "verified_online"
    assert "Am  C  G  Am" in good_res["chords_text"]
    assert good_res["verification"]["match_percent"] >= 70

    # Case B: Severe mismatch (chromatic roots that cannot match Am/C/G under any capo) -> falls back to audio chords
    online_bad = {
        "found": True,
        "chords_text": "[Verse 1]\nC#m  Dm  Ebm  Em",
        "source": "e-chords.com",
        "source_url": "https://www.e-chords.com/chords/wrong",
        "songsterr_url": "",
        "candidates": [],
        "notes": [],
    }
    with patch("scripts.online_lookup.search_online_chords", return_value=online_bad):
        bad_res = find_and_verify_chords("Band", "Song", audio_path=wav, bpm=120.0)
    assert bad_res["status"] == "mismatch_warning"
    assert "[Detected Progression]" in bad_res["chords_text"]
    assert bad_res["warnings"]

    # Case C: Capo match (+2 semitones: Gm Bb F -> Capo 2 -> Am C G)
    online_capo = {
        "found": True,
        "chords_text": "[Verse 1]\nGm  Bb  F",
        "source": "gitartab.hu",
        "source_url": "https://www.gitartab.hu/hu/tabs/capo",
        "songsterr_url": "",
        "candidates": [],
        "notes": [],
    }
    with patch("scripts.online_lookup.search_online_chords", return_value=online_capo):
        capo_res = find_and_verify_chords("Band", "Song", audio_path=wav, bpm=120.0)
    assert capo_res["status"] == "verified_with_capo"
    assert capo_res["chords_text"].startswith("Capo: 2\n")
    assert capo_res["verification"]["suggested_capo"] == 2


# ---------------------------------------------------------------------------
# 5. Song Diagnostics
# ---------------------------------------------------------------------------


def test_diagnose_song_issues_detects_mismatch_missing_year_and_outdated_builds(tmp_path: Path) -> None:
    slug = "yot_club_ykwim"
    paths = {
        "inbox": tmp_path / "inbox",
        "work": tmp_path / "work",
        "ready_to_edit": tmp_path / "ready_to_edit",
    }
    in_dir = paths["inbox"] / slug
    wk_dir = paths["work"] / slug
    rd_dir = paths["ready_to_edit"] / slug
    in_dir.mkdir(parents=True)
    wk_dir.mkdir(parents=True)
    rd_dir.mkdir(parents=True)

    # Create dummy audio + meta.yaml without year + no lyrics.txt
    (in_dir / "audio.mp3").write_bytes(b"dummy")
    (in_dir / "meta.yaml").write_text("artist: Yot Club\ntitle: YKWIM?\n", encoding="utf-8")

    # Create vocals_qa.json with uncertain language, low sync, and off phrases
    (wk_dir / "vocals_qa.json").write_text(
        json.dumps(
            {
                "language": "unknown",
                "sync_score": 48.0,
                "audit": {"overall_sync_score": 48.0, "off_phrases": 3},
                "findings": [{"code": "vocal_language_uncertain", "message": "Language detection was uncertain."}],
            }
        ),
        encoding="utf-8",
    )

    # Create quality.json with weak guitar score & doubts
    (wk_dir / "quality.json").write_text(
        json.dumps(
            {
                "version": 2,
                "parts": {"guitar": {"score": 42}, "drums": {"score": 88}},
                "summary": {"doubts": ["Guitar: only partly follows the recording."]},
            }
        ),
        encoding="utf-8",
    )

    # Create qa_report.json with errors + tempo_meta.json with drift_warnings
    (wk_dir / "qa_report.json").write_text(
        json.dumps({"valid": False, "error_count": 1, "warning_count": 2, "findings": [{"severity": "error", "message": "Overlapping note"}]}),
        encoding="utf-8",
    )
    (wk_dir / "tempo_meta.json").write_text(
        json.dumps({"global_bpm": 120.0, "drift_warnings": [{"bar": 12, "drift_percent": 6.5}]}),
        encoding="utf-8",
    )

    summary = {
        "artist": "Yot Club",
        "title": "YKWIM?",
        "audio_file": "audio.mp3",
        "has_lyrics": False,
        "builds": {
            "ghwt": {"updated": 100.0, "outdated": True},
            "clone_hero": {"updated": 100.0, "outdated": True},
        },
        "quality": {"state": "changed"},
    }

    fake_tags = {
        "artist": "Karan Aujla",
        "title": "Completely Different Track",
        "album": "",
        "year": None,
        "genre": "",
        "has_tags": True,
    }
    with patch("scripts.online_lookup.extract_audio_tags", return_value=fake_tags):
        issues = diagnose_song_issues(slug, paths, summary)

    codes = {i["code"] for i in issues}
    assert "audio_tag_mismatch" in codes
    assert "missing_year" in codes
    assert "missing_lyrics" in codes
    assert "vocal_language_uncertain" in codes
    assert "vocal_sync_low" in codes
    assert "vocal_off_phrases" in codes
    assert "weak_quality_guitar" in codes
    assert "quality_doubts" in codes
    assert "qa_midi_errors" in codes
    assert "qa_midi_warnings" in codes
    assert "bpm_drift" in codes
    assert "outdated_ghwt_export" in codes
    assert "outdated_clone_hero_export" in codes
    assert "chart_changed" in codes

    # Errors sorted first
    tag_issue = next(i for i in issues if i["code"] == "audio_tag_mismatch")
    assert tag_issue["severity"] == "error"
    assert issues[0]["severity"] == "error"
