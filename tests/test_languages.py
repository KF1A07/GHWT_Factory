"""Language detection and syllables for Hungarian, English and every other language."""

from __future__ import annotations

import importlib
import re
from pathlib import Path

import numpy as np
import pytest
import yaml

from scripts.common import SongBlueprint, SongMeta, LyricLineSpec
from scripts.en_syllabify import detect_lyrics_language
from scripts.hu_syllabify import parse_lyric_line, resolve_lyrics_language, syllabify_word
from scripts.languages import LANGUAGES, normalize_language, syllabify_general_word

ROOT = Path(__file__).resolve().parent.parent
intake = importlib.import_module("scripts.00_intake")
vocals = importlib.import_module("scripts.03_chart_vocals")

# Short passages written for these tests
HUNGARIAN = {
    "accented": "Elmentem a folyóhoz, és nem találtam ott senkit\nCsak a szél fújt, és az eső esett rám",
    "no accents": "Elmentem a folyohoz es nem talaltam ott senkit\nCsak a szel fujt, mert az eso esett ram",
    "few little words": "Kék hegyek fölött úszó fehér felhők\nŐszi szőlő, hűvös pince, öreg hordó, csend",
    "with English hook": "Baby, baby, hova mész ma éjjel\nNem tudom, hogy hol vagy, de várok rád, baby\nOh yeah, mert minden este itt vagyok",
}
ENGLISH = {
    "plain": "I walked down to the river and nobody was there\nOnly the wind was blowing and the rain fell on me",
    "slang": "Ain't nobody runnin' this town like we do\nGonna ride all night 'til the engine blows",
    "few little words": "Cold wind, broken window, empty street\nDead men walking on the burning sand\nTake my hand",
}
OTHER = {
    "Punjabi": "Ni main tainu dassan ki, mainu neend na aave\nTere bina dil mera kite vi na laggda\nyou know what I mean",
    "Hindi": "Tere bina main kya karun, dil mera ro raha hai\nTum ho to sab kuch hai, tum nahi to kuch nahi",
    "Spanish": "Me fui al río y no había nadie\nSolo el viento y la lluvia que cae sobre mí\nTe espero de noche, mi amor",
    "Spanish, no accents": "Esta noche te espero en la calle de siempre\nY si no vienes, me voy a la casa de mi madre",
    "Portuguese": "Eu fui até o rio e não havia ninguém\nSó o vento e a chuva que cai sobre mim",
    "Italian": "Sono andato al fiume e non c'era nessuno\nSolo il vento e la pioggia che cade su di me",
    "French": "Je suis allé à la rivière et il n'y avait personne\nLe vent souffle et la pluie tombe sur moi",
    "German": "Ich ging zum Fluss und da war niemand mehr\nNur der Wind und der Regen fällt auf mich",
    "Dutch": "Ik liep naar de rivier en er was niemand meer\nAlleen de wind en de regen valt op mij",
    "Swedish": "Jag gick ner till floden men ingen var där\nBara vinden och regnet som faller på mig",
    "Polish": "Poszedłem nad rzekę i nikogo tam nie było\nTylko wiatr i deszcz, który pada na mnie",
    "Polish, no accents": "Nie ma nic, co by nas moglo zatrzymac\nTylko ty i ja, a noc jest jak rzeka",
    "Czech": "Šel jsem k řece a nikdo tam nebyl\nJen vítr a déšť, který na mě padá",
    "Slovak": "Išiel som k rieke a nikto tam nebol\nLen vietor a dážď, ktorý na mňa padá",
    "Croatian": "Otišao sam do rijeke i nikoga nije bilo\nSamo vjetar i kiša koja pada na mene",
    "Romanian": "Am mers la râu și nu era nimeni acolo\nDoar vântul și ploaia care cade pe mine",
    "Finnish": "Kävelin joelle eikä siellä ollut ketään\nVain tuuli ja sade joka lankeaa minun päälle",
    "Turkish": "Nehre gittim ama kimse yoktu\nSadece rüzgar ve üstüme yağan yağmur, bir de sen",
    "Indonesian": "Aku pergi ke sungai dan tidak ada siapa pun\nHanya angin dan hujan yang jatuh di hatiku",
    "Russian": "Я пошёл к реке, и там никого не было\nТолько ветер и дождь",
    "Hindi script": "मैं नदी के पास गया और वहाँ कोई नहीं था",
    "Japanese": "川へ行ったけど誰もいなかった",
}


@pytest.mark.parametrize("name", HUNGARIAN)
def test_hungarian_is_still_hungarian(name: str) -> None:
    assert detect_lyrics_language(HUNGARIAN[name]) == "hu"


@pytest.mark.parametrize("name", ENGLISH)
def test_english_is_still_english(name: str) -> None:
    assert detect_lyrics_language(ENGLISH[name]) == "en"


@pytest.mark.parametrize("name", OTHER)
def test_other_languages_are_left_to_the_recording(name: str) -> None:
    assert detect_lyrics_language(OTHER[name]) is None


def test_real_song_lyrics_keep_their_language() -> None:
    """Every Hungarian or English song in the inbox must still be recognised from its lyrics."""
    expected = {"omega_gyongyhaju_lany": "hu", "hiperkarma_lidocain": "hu", "tame_impala_let_it_happen": "en"}
    for slug, language in expected.items():
        path = ROOT / "inbox" / slug / "lyrics.txt"
        if path.is_file():
            assert detect_lyrics_language(path.read_text(encoding="utf-8")) == language


@pytest.mark.parametrize(
    "value, code",
    [("es", "es"), ("Spanish", "es"), ("pt-BR", "pt"), ("magyar", "hu"), ("haw", "haw"), (False, "no"), ("unknown", "unknown"),
     ("", "auto"), (None, "auto"), ("auto", "auto"), ("klingon", "auto")],
)
def test_normalize_language(value: object, code: str) -> None:
    assert normalize_language(value) == code


def test_language_codes_are_the_ones_whisper_knows() -> None:
    codes = pytest.importorskip("faster_whisper.tokenizer")._LANGUAGE_CODES
    assert set(LANGUAGES) == set(codes)


@pytest.mark.parametrize(
    "word, syllables",
    [
        ("mainu", "mai nu"), ("jaange", "jaan ge"), ("bade", "ba de"), ("hauli-hauli", "hau li hau li"),
        ("amore", "a mo re"), ("corazón", "co ra zón"), ("día", "dí a"), ("quiero", "quie ro"), ("ayer", "a yer"),
        ("schreien", "schrei en"), ("beaucoup", "beau coup"), ("niemand", "nie mand"), ("мелодия", "ме ло ди я"),
        ("strč", "strč"), ("मैं", "मैं"), ("", ""),
    ],
)
def test_general_syllables(word: str, syllables: str) -> None:
    assert syllabify_general_word(word) == syllables.split()


def test_general_syllables_never_lose_letters() -> None:
    for text in OTHER.values():
        for word in re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)*", text):
            assert "".join(syllabify_general_word(word)) == word


def test_dispatcher_picks_the_right_rules() -> None:
    assert syllabify_word("bade", language="pa") == ["ba", "de"]
    assert syllabify_word("bade", language="unknown") == ["ba", "de"]
    assert syllabify_word("make", language="en") == ["make"]
    assert syllabify_word("világvége", language="hu") == ["vi", "lág", "vé", "ge"]
    assert resolve_lyrics_language("auto", OTHER["Spanish"], default="unknown") == "unknown"
    assert [s.format_midi_lyric() for s in parse_lyric_line("# amore mio", language="it")[0]] == ["a-#", "mo-#", "re#", "mio#"]


def _song(folder: Path, lyrics: str, meta: str = "artist: A\ntitle: B\n") -> SongBlueprint:
    song = folder / "inbox" / "demo"
    song.mkdir(parents=True)
    (song / "audio.wav").write_bytes(b"")
    (song / "meta.yaml").write_text(meta, encoding="utf-8")
    (song / "lyrics.txt").write_text(lyrics, encoding="utf-8")
    cfg = folder / "config.yaml"
    cfg.write_text(yaml.safe_dump({"paths": {k: str(folder / k) for k in ("inbox", "work", "ready_to_edit")}}), encoding="utf-8")
    return SongBlueprint.model_validate_json(intake.run_intake("demo", config_path=cfg).read_text(encoding="utf-8"))


def test_other_language_goes_from_intake_to_the_recording(tmp_path: Path) -> None:
    song = _song(tmp_path, OTHER["Punjabi"])
    assert (song.meta.language, song.meta.language_source) == ("auto", None)
    assert vocals.resolve_song_vocal_language(song, {}, allow_auto=True) == "auto"
    assert vocals.resolve_song_vocal_language(song, {}, allow_auto=False) == "unknown"


def test_language_chosen_by_the_user_wins_over_the_lyrics(tmp_path: Path) -> None:
    song = _song(tmp_path, HUNGARIAN["accented"], "artist: A\ntitle: B\nlanguage: es\n")
    assert (song.meta.language, song.meta.language_source) == ("es", "user")
    assert vocals.resolve_song_vocal_language(song, {"vocals": {"language": "en"}}) == "es"


def test_hungarian_from_lyrics_is_stored_as_a_finding_not_a_choice(tmp_path: Path) -> None:
    song = _song(tmp_path, HUNGARIAN["accented"])
    assert (song.meta.language, song.meta.language_source) == ("hu", "text")


@pytest.mark.parametrize("meta, language", [("title: B\n", "auto"), ("title: B\nlanguage: auto\n", "auto"), ("title: B\nlanguage: hu\n", "hu")])
def test_wrong_guess_stored_by_an_older_version_is_not_trusted(tmp_path: Path, meta: str, language: str) -> None:
    (tmp_path / "meta.yaml").write_text(meta, encoding="utf-8")
    old = SongBlueprint(
        meta=SongMeta(slug="old", language="hu", source_audio=str(tmp_path / "audio.mp3")),
        lyric_lines=[LyricLineSpec(index=0, raw_text=OTHER["Punjabi"], words=[])],
    )
    assert vocals.resolve_song_vocal_language(old, {}) == language


class _Listener:
    """Stands in for Whisper: says what it 'hears' in each stretch, in order."""

    def __init__(self, *heard: list) -> None:
        self.heard, self.calls = heard, 0

    def detect_language(self, audio: np.ndarray, vad_filter: bool) -> tuple:
        ranked = self.heard[min(self.calls, len(self.heard) - 1)]
        self.calls += 1
        return (*ranked[0], ranked)


def test_sung_language_is_judged_on_the_whole_song() -> None:
    # An English intro shout, then Punjabi verses
    wm = _Listener([("en", 0.8), ("pa", 0.1)], [("pa", 0.9), ("en", 0.05)], [("pa", 0.8), ("en", 0.1)])
    code, prob = vocals.detect_sung_language(wm, np.zeros(90 * 16000, np.float32), [(0.0, 90.0)])
    assert code == "pa" and prob == pytest.approx(0.6) and wm.calls == 3


def test_sung_language_checks_at_most_six_stretches() -> None:
    wm = _Listener([("es", 0.3), ("pt", 0.25)])
    code, prob = vocals.detect_sung_language(wm, np.zeros(400 * 16000, np.float32), [(0.0, 400.0)])
    assert code == "es" and prob < vocals.MIN_LANGUAGE_PROBABILITY and wm.calls == 6
    assert vocals.detect_sung_language(wm, np.zeros(100, np.float32), []) == ("en", 0.0)


def test_song_editor_offers_every_language() -> None:
    html = (ROOT / "gui" / "index.html").read_text(encoding="utf-8")
    box = html.split('id="inLanguage"')[1].split("</select>")[0]
    assert set(re.findall(r'<option value="([a-z]+)"', box)) == set(LANGUAGES) | {"auto"}
