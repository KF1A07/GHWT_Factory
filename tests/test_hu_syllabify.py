"""Unit tests for Hungarian syllabification, GHWT font sanitizer, talkies, and pitch slides."""

from __future__ import annotations

import pytest

from scripts.hu_syllabify import (
    clamp_vocal_midi_pitch,
    detect_pitch_slide,
    format_word_for_ghwt,
    parse_lyric_line,
    sanitize_ghwt_text,
    syllabify_hungarian_word,
)


@pytest.mark.parametrize(
    "word,expected",
    [
        ("világvége", ["vi", "lág", "vé", "ge"]),
        ("menetszél", ["me", "net", "szél"]),
        ("erdőben", ["er", "dő", "ben"]),
        ("tűzhely", ["tűz", "hely"]),
        ("összetört", ["ösz", "sze", "tört"]),
        ("megyünk", ["me", "gyünk"]),
        ("dzsungel", ["dzsun", "gel"]),
        ("fia", ["fi", "a"]),
        ("szív-dobbanás", ["szív", "dob", "ba", "nás"]),
        ("szél", ["szél"]),
    ],
)
def test_hungarian_syllabification(word: str, expected: list[str]) -> None:
    assert syllabify_hungarian_word(word) == expected


def test_ghwt_font_sanitizer() -> None:
    raw = "Őszi erdőben Űrhajó tűzhely"
    assert sanitize_ghwt_text(raw, enabled=True) == "Öszi erdöben Ürhajó tüzhely"
    assert sanitize_ghwt_text(raw, enabled=False) == raw


def test_format_word_hyphenation_and_sanitization() -> None:
    assert format_word_for_ghwt("világvége") == ["vi-", "lág-", "vé-", "ge"]
    assert format_word_for_ghwt("erdőben", sanitize_fonts=True) == ["er-", "dö-", "ben"]
    assert format_word_for_ghwt("erdőben", sanitize_fonts=False) == ["er-", "dő-", "ben"]


def test_talkie_line_and_word_markers() -> None:
    syls, is_talkie = parse_lyric_line("# Ne állj világvége", sanitize_fonts=True)
    assert is_talkie is True
    formatted = [s.format_midi_lyric(sanitize_fonts=True) for s in syls]
    assert formatted == ["Ne#", "állj#", "vi-#", "lág-#", "vé-#", "ge#"]

    syls2, line_talkie = parse_lyric_line("Ébredj hé#", sanitize_fonts=True)
    assert line_talkie is False
    formatted2 = [s.format_midi_lyric(sanitize_fonts=True) for s in syls2]
    assert formatted2 == ["Éb-", "redj", "hé#"]

    # Non-sung Hungarian stage / section annotations must be filtered out
    assert parse_lyric_line("(refrén)")[0] == []
    assert parse_lyric_line("(szóló)")[0] == []
    assert parse_lyric_line("(gitárszóló)")[0] == []
    assert parse_lyric_line("(2x)")[0] == []
    syls3, _ = parse_lyric_line("Menetszél fúj (2x)", sanitize_fonts=True)
    assert [s.format_midi_lyric(sanitize_fonts=True) for s in syls3] == ["Me-", "net-", "szél", "fúj"]


def test_detect_pitch_slide() -> None:
    # Clear +3 semitone slide over 0.30s -> True
    has_slide, p1, p2 = detect_pitch_slide([69.0, 69.1, 68.9, 72.0, 72.1, 71.9], duration_seconds=0.30)
    assert has_slide is True
    assert pytest.approx(p1, abs=0.2) == 69.0
    assert pytest.approx(p2, abs=0.2) == 72.0

    # Small vibrato (< 2 semitones) -> False
    has_slide2, _, _ = detect_pitch_slide([69.0, 69.3, 69.1, 69.5, 69.4, 69.2], duration_seconds=0.30)
    assert has_slide2 is False

    # Too short (< 0.16s) -> False
    has_slide3, _, _ = detect_pitch_slide([69.0, 69.0, 74.0, 74.0], duration_seconds=0.10)
    assert has_slide3 is False


def test_clamp_vocal_midi_pitch() -> None:
    assert clamp_vocal_midi_pitch(69.0) == (69, False)
    val_low, adj_low = clamp_vocal_midi_pitch(28.0)
    assert 36 <= val_low <= 84 and adj_low is True
    val_high, adj_high = clamp_vocal_midi_pitch(92.0)
    assert 36 <= val_high <= 84 and adj_high is True


def test_needleman_wunsch_anchors_repeated_choruses_and_skips_solo() -> None:
    import importlib

    from scripts.common import LyricLineSpec

    voc_mod = importlib.import_module("scripts.03_chart_vocals")
    lines = [
        LyricLineSpec(index=0, raw_text="Tánctanár volt erős", words=["Tánctanár", "volt", "erős"]),
        LyricLineSpec(index=1, raw_text="Meghaltak érte a tinilányok", words=["Meghaltak", "érte", "a", "tinilányok"]),
        LyricLineSpec(index=2, raw_text="Száraz martinit szerette", words=["Száraz", "martinit", "szerette"]),
        LyricLineSpec(index=3, raw_text="Meghaltak érte a tinilányok", words=["Meghaltak", "érte", "a", "tinilányok"]),
    ]
    # Simulated WhisperX ASR with 40s intro, ASR typos, split word ("fini" + "lányok"), and 40s guitar solo (125s -> 165s)
    asr_words = [
        ("Egyébként", 0.5, 1.5),
        ("Tánztanár", 41.0, 42.0),
        ("volt", 42.1, 42.6),
        ("erős", 42.7, 43.5),
        ("Meghaltak", 60.0, 61.0),
        ("érte", 61.1, 61.6),
        ("a", 61.7, 61.9),
        ("fini", 62.0, 62.5),
        ("lányok", 62.6, 63.4),
        ("Száraz", 90.0, 91.0),
        ("martinit", 91.1, 92.0),
        ("szerette", 92.1, 93.0),
        # 70s instrumental solo before final repeated chorus
        ("Meghaltak", 165.0, 166.0),
        ("érte", 166.1, 166.6),
        ("a", 166.7, 166.9),
        ("tinilányok", 167.0, 168.2),
    ]
    segs, _ = voc_mod.anchor_lyrics_to_asr_words(lines, asr_words, duration_sec=180.0)
    assert len(segs) == 4
    # Verse 1 starts right after 40s intro
    assert 40.0 <= segs[0]["start"] <= 41.5
    # Chorus 1 stays at ~60s (NOT greedily jumped to 165s!)
    assert 59.0 <= segs[1]["start"] <= 60.5
    # Verse 2 stays at ~90s
    assert 89.0 <= segs[2]["start"] <= 90.5
    # Final Chorus jumps cleanly across solo to ~165s
    assert 164.0 <= segs[3]["start"] <= 165.5


def test_assign_syllable_times_preserves_elongated_final_syllable() -> None:
    import importlib

    voc_mod = importlib.import_module("scripts.03_chart_vocals")
    parts = syllabify_hungarian_word("leépül")
    assert parts == ["le", "é", "pül"]

    # Simulated Whisper BPE sub-word spans where singer holds final syllable "ül" for 0.90s
    token_spans = [
        ("le", 83.96, 84.40),
        ("ép", 84.40, 84.76),
        ("ül", 84.76, 85.66),
    ]
    spans = voc_mod.assign_syllable_times(parts, 83.96, 85.66, token_spans=token_spans)
    assert len(spans) == 3
    dur_le = spans[0][1] - spans[0][0]
    dur_e = spans[1][1] - spans[1][0]
    dur_pul = spans[2][1] - spans[2][0]
    # Elongated final syllable must be strictly longer than either earlier syllable and >= 0.9s
    assert dur_pul >= 0.90
    assert dur_pul > dur_le
    assert dur_pul > dur_e
    assert spans[0][0] < spans[0][1] <= spans[1][0] < spans[1][1] <= spans[2][0] < spans[2][1]


def test_refine_words_trims_silence_and_extends_sustain_tail() -> None:
    import importlib
    import numpy as np

    voc_mod = importlib.import_module("scripts.03_chart_vocals")
    # Build 10ms RMS envelope over 0..6.0s:
    # - 0.0..2.0s: silence (0.002)
    # - 2.0..3.8s: strong sustained singing (0.14)
    # - 3.8..4.5s: silence (0.002)
    # - 4.5..5.2s: next word singing (0.14)
    env_times = np.arange(0.0, 6.01, 0.01, dtype=np.float64)
    env_rms = np.full_like(env_times, 0.002)
    env_rms[(env_times >= 2.0) & (env_times <= 3.8)] = 0.14
    env_rms[(env_times >= 4.5) & (env_times <= 5.2)] = 0.14

    # Word 0 absorbed 1.2s of leading silence (0.8..2.6s) AND stopped early at 2.6s while vocals held to 3.8s!
    words = [
        voc_mod.TimedWord(
            text="leépül",
            start_sec=0.80,
            end_sec=2.60,
            confidence=0.80,
            token_spans=[("le", 0.80, 2.20), ("ép", 2.20, 2.40), ("ül", 2.40, 2.60)],
        ),
        voc_mod.TimedWord(text="nyár", start_sec=4.50, end_sec=5.20, confidence=0.85),
    ]
    refined = voc_mod.refine_words_acoustically(words, env_times, env_rms, silence_thresh=0.02)
    # Leading silence trimmed right near 2.0s vocal onset
    assert 1.95 <= refined[0].start_sec <= 2.05
    # Elongated tail extended right up to ~3.8s sustain release (NOT into the 4.5s word!)
    assert 3.75 <= refined[0].end_sec <= 3.90
    assert refined[0].token_spans is not None
    assert refined[0].token_spans[-1][2] >= 3.75
    # Next word stays cleanly anchored at 4.5..5.2s
    assert 4.45 <= refined[1].start_sec <= 4.55


def test_refine_words_repairs_collapsed_zero_duration_run() -> None:
    import importlib
    import numpy as np

    voc_mod = importlib.import_module("scripts.03_chart_vocals")
    env_times = np.arange(0.0, 5.01, 0.01, dtype=np.float64)
    env_rms = np.full_like(env_times, 0.12)

    words = [
        voc_mod.TimedWord(text="Szépen", start_sec=0.50, end_sec=1.00, confidence=0.9),
        voc_mod.TimedWord(text="lassan", start_sec=1.00, end_sec=1.00, confidence=0.1),
        voc_mod.TimedWord(text="mindenünk", start_sec=1.00, end_sec=1.00, confidence=0.1),
        voc_mod.TimedWord(text="leépül", start_sec=3.00, end_sec=3.80, confidence=0.9),
    ]
    refined = voc_mod.refine_words_acoustically(words, env_times, env_rms, silence_thresh=0.02)
    # Collapsed middle words must be smoothly redistributed across [1.0, 3.0]
    assert refined[1].end_sec - refined[1].start_sec >= 0.40
    assert refined[2].end_sec - refined[2].start_sec >= 0.60
    assert refined[1].start_sec >= refined[0].end_sec
    assert refined[2].start_sec >= refined[1].end_sec
    assert refined[2].end_sec <= refined[3].start_sec + 0.01


def test_anchor_outlier_guard_rejects_intro_hallucination() -> None:
    import importlib

    from scripts.common import LyricLineSpec

    voc_mod = importlib.import_module("scripts.03_chart_vocals")
    lines = [
        LyricLineSpec(
            index=0,
            raw_text="Tánctanár volt olyan erős meg minden",
            words=["Tánctanár", "volt", "olyan", "erős", "meg", "minden"],
        )
    ]
    # Stray intro hallucination at 0.5s matches word 0, while the real line starts at 41..47s
    asr_words = [
        ("Tánctanár", 0.5, 1.2),
        ("volt", 42.3, 43.1),
        ("olyan", 43.2, 44.0),
        ("erős", 44.5, 45.4),
        ("meg", 45.8, 46.1),
        ("minden", 46.3, 47.8),
    ]
    segs, _ = voc_mod.anchor_lyrics_to_asr_words(lines, asr_words, duration_sec=60.0)
    assert len(segs) == 1
    # Line block must NOT start at 0.5s; outlier word 0 must be discarded so line starts ~40..42s!
    assert segs[0]["start"] >= 39.0
    assert segs[0]["end"] <= 49.0

    # Also guard against a single Whisper ASR word stretching across an entire 41s intro (0.0 -> 42.3s)
    # AND against a 1:2 split-word merge ("Tánc" at 0.4s + "tanár" at 41.9s) spanning a 40s intro!
    asr_long_intro = [
        ("Tánc", 0.41, 2.63),
        ("tanár", 41.94, 42.60),
        ("volt", 42.60, 43.36),
        ("olyan", 43.36, 44.74),
        ("erős", 44.84, 45.94),
        ("meg", 45.94, 46.32),
        ("minden", 46.32, 48.12),
    ]
    segs2, _ = voc_mod.anchor_lyrics_to_asr_words(lines, asr_long_intro, duration_sec=60.0)
    assert len(segs2) == 1
    assert segs2[0]["start"] >= 39.0
    assert segs2[0]["end"] <= 49.0


def test_audio_first_reconciler_adds_unlisted_repeat_and_snaps_burst() -> None:
    import importlib
    import numpy as np

    from scripts.common import LyricLineSpec

    voc_mod = importlib.import_module("scripts.03_chart_vocals")
    # Simulate Húsrágó hídverő / Lidocain: website wrote chorus once, audio sings it twice + echo!
    lines = [
        LyricLineSpec(index=0, raw_text="Szépen lassan mindenünk leépül", words=["Szépen", "lassan", "mindenünk", "leépül"]),
        LyricLineSpec(index=1, raw_text="Ezután mi vár", words=["Ezután", "mi", "vár"]),
    ]
    coarse_blocks = [
        {
            "text": "Szépen lassan mindenünk leépül Ezután mi vár",
            "start": 10.0,
            "end": 18.0,
            "words": [
                {"text": w, "is_talkie": False, "line_index": 0, "section": "chorus_1", "anchor_start": 10.0, "anchor_end": 18.0}
                for w in ["Szépen", "lassan", "mindenünk", "leépül", "Ezután", "mi", "vár"]
            ],
            "matched_count": 7,
        }
    ]
    # Audio ALSO has an unlisted echo "Mi vár?" at 24.0..25.5s and full repeat "Ezután mi vár" at 29.0..32.0s!
    asr_timed = [
        voc_mod.TimedWord(text="Szépen", start_sec=10.2, end_sec=11.0, confidence=0.9),
        voc_mod.TimedWord(text="Ezután", start_sec=15.0, end_sec=16.2, confidence=0.9),
        voc_mod.TimedWord(text="Mi", start_sec=24.0, end_sec=24.5, confidence=0.85),
        voc_mod.TimedWord(text="vár", start_sec=24.6, end_sec=25.5, confidence=0.90),
        voc_mod.TimedWord(text="Ezután", start_sec=29.0, end_sec=30.2, confidence=0.90),
        voc_mod.TimedWord(text="mi", start_sec=30.5, end_sec=30.9, confidence=0.85),
        voc_mod.TimedWord(text="vár", start_sec=31.0, end_sec=32.0, confidence=0.92),
    ]
    env_times = np.arange(0.0, 40.01, 0.01, dtype=np.float64)
    env_rms = np.full_like(env_times, 0.002)
    for t0, t1 in [(10.0, 18.0), (23.8, 25.6), (28.5, 32.2)]:
        env_rms[(env_times >= t0) & (env_times <= t1)] = 0.14

    reconciled, notes = voc_mod.reconcile_uncovered_audio_with_lyrics(
        coarse_blocks, lines, asr_timed, env_times, env_rms, silence_thresh=0.02, duration_sec=40.0
    )
    assert len(reconciled) == 3
    assert any("mi vár" in b["text"].lower() for b in reconciled[1:])
    assert any(n["code"] == "audio_repeat_reconciled" for n in notes)

    # Test vocal-burst backward snap (e.g. ASR started at 29.5s while vocal burst started at 28.5s!)
    snapped_s, snapped_e = voc_mod._snap_window_to_vocal_burst(
        29.5, 32.0, prev_end=26.0, next_start=38.0, env_times=env_times, env_rms=env_rms, silence_thresh=0.02
    )
    assert 28.40 <= snapped_s <= 28.60
    assert 32.15 <= snapped_e <= 32.35



