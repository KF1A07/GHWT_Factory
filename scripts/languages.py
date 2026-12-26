"""Everything about song languages that is neither Hungarian nor English.

- `LANGUAGES`: the codes Whisper accepts, with names for the song editor.
- `normalize_language`: turns what a person typed into a code, `auto` or `unknown`.
- `foreign_share` / `foreign_letter_share`: evidence that a text is in some other language.
- `syllabify_general_word`: syllables for any alphabet with vowels, by sound pattern only.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, FrozenSet, List, Sequence

UNKNOWN = "unknown"

LANGUAGES: Dict[str, str] = {
    "af": "Afrikaans", "am": "Amharic", "ar": "Arabic", "as": "Assamese", "az": "Azerbaijani", "ba": "Bashkir",
    "be": "Belarusian", "bg": "Bulgarian", "bn": "Bengali", "bo": "Tibetan", "br": "Breton", "bs": "Bosnian",
    "ca": "Catalan", "cs": "Czech", "cy": "Welsh", "da": "Danish", "de": "German", "el": "Greek", "en": "English",
    "es": "Spanish", "et": "Estonian", "eu": "Basque", "fa": "Persian", "fi": "Finnish", "fo": "Faroese",
    "fr": "French", "gl": "Galician", "gu": "Gujarati", "ha": "Hausa", "haw": "Hawaiian", "he": "Hebrew",
    "hi": "Hindi", "hr": "Croatian", "ht": "Haitian Creole", "hu": "Hungarian", "hy": "Armenian",
    "id": "Indonesian", "is": "Icelandic", "it": "Italian", "ja": "Japanese", "jw": "Javanese", "ka": "Georgian",
    "kk": "Kazakh", "km": "Khmer", "kn": "Kannada", "ko": "Korean", "la": "Latin", "lb": "Luxembourgish",
    "ln": "Lingala", "lo": "Lao", "lt": "Lithuanian", "lv": "Latvian", "mg": "Malagasy", "mi": "Maori",
    "mk": "Macedonian", "ml": "Malayalam", "mn": "Mongolian", "mr": "Marathi", "ms": "Malay", "mt": "Maltese",
    "my": "Burmese", "ne": "Nepali", "nl": "Dutch", "nn": "Norwegian Nynorsk", "no": "Norwegian", "oc": "Occitan",
    "pa": "Punjabi", "pl": "Polish", "ps": "Pashto", "pt": "Portuguese", "ro": "Romanian", "ru": "Russian",
    "sa": "Sanskrit", "sd": "Sindhi", "si": "Sinhala", "sk": "Slovak", "sl": "Slovenian", "sn": "Shona",
    "so": "Somali", "sq": "Albanian", "sr": "Serbian", "su": "Sundanese", "sv": "Swedish", "sw": "Swahili",
    "ta": "Tamil", "te": "Telugu", "tg": "Tajik", "th": "Thai", "tk": "Turkmen", "tl": "Tagalog", "tr": "Turkish",
    "tt": "Tatar", "uk": "Ukrainian", "ur": "Urdu", "uz": "Uzbek", "vi": "Vietnamese", "yi": "Yiddish",
    "yo": "Yoruba", "yue": "Cantonese", "zh": "Chinese",
}
_BY_NAME = {name.lower(): code for code, name in LANGUAGES.items()} | {"magyar": "hu", "jv": "jw", "nb": "no"}


def normalize_language(value: Any) -> str:
    """Return a Whisper language code, 'unknown', or 'auto' for anything empty or not recognised."""
    if value is False:  # YAML reads an unquoted `language: no` (Norwegian) as False
        return "no"
    text = str(value or "").strip().lower()
    if text in LANGUAGES or text == UNKNOWN:
        return text
    if text in _BY_NAME:
        return _BY_NAME[text]
    short = re.split(r"[-_]", text)[0]  # en-US, pt_BR
    return short if short in LANGUAGES else _BY_NAME.get(short, "auto")


# Common little words. They only have to beat Hungarian and English on text in their own language, so
# words those two share with them ("a", "de", "me", "in") belong here as well.
_FUNCTION_WORDS: Sequence[FrozenSet[str]] = tuple(
    frozenset(words.split())
    for words in (
        # Spanish
        "a al así como con cuando de del donde el ella en eres es esta este está estoy la las le lo los me mi mis más "
        "muy nada ni no nos o para pero por porque que quiero qué se si sin soy su sé sólo solo te ti tu tus tú un una "
        "vez vida y ya yo",
        # Portuguese
        "a ao as com como da de do dos e ela ele em esse está eu foi isso mais mas me meu minha na nada no nos não o os "
        "ou para pra por porque quando que quem se sem ser seu sou sua só te tem tudo tão um uma você vai",
        # Italian
        "a al alla anche che chi ci come con da dei del della di e ed era è gli ho i il in io la le lo ma me mi mia mio "
        "nel nella no noi non o ogni per perché più poi quando quello questa questo se sei senza si solo sono su te ti "
        "tu tutto un una uno voglio vita",
        # French
        "a ai as au aux avec c'est ce ces comme dans de des du elle en es est et il ils j'ai je l'amour la le les leur "
        "ma mais me mes moi mon même ne nous on ou où pas plus pour qu'on que qui quand rien sa sans se ses si son sont "
        "sur ta te tes toi ton tous tout tu un une vie vous y à ça",
        # German
        "aber alle alles als an auch auf aus bei bin bis bist da das dass dein dem den denn der des dich die dir doch du "
        "ein eine einen er es für habe hast hat hier ich ihr im immer in ist ja kann kein keine man mehr mein mich mir "
        "mit nach nicht nichts noch nur oder schon sein sich sie sind so über um und uns von war was wenn wer wie will "
        "wir wo zu zum",
        # Dutch
        "aan al alle als altijd ben bij dan dat de deze die dit door een en er geen haar had heb hebben heeft het hij "
        "hoe ik in is ja je jij jou kan maar me meer met mij mijn naar niet nog nooit nu of om ook op over te toch tot "
        "uit van veel voor waar was wat we weer wel wij wil ze zich zij zijn zo zonder",
        # Swedish, Danish, Norwegian
        "alt alla att av bara blir da de den der det dig din du där då e eg ej ek en er et ett for fra från för ha han "
        "har hon hva hvor hun i igen ikke ikkje in inte ja jag jeg kan kom med meg mej men mig min mitt mot när nu nå "
        "og och om op opp os oss på se seg sig ska skal som så til till um under upp ut var vara vi vil vill är å",
        # Polish, Czech, Slovak
        "a aby ale ani bo by być byl było být bylo ci co co cię czy do dla go i ich ja jak jaké je jego jen jest jestem "
        "ještě już jsem jsi k kde kdy kdyż když ktoś ma mam mi mne mnie moje mu my na nad ne nebo nic nie nikdy no o od "
        "po pod pro přes się sa se si so som są sú ta tak tam te ten to tu tutaj ty tylko už v ve w we wiem z za ze že że",
        # Croatian, Serbian, Bosnian, Slovenian
        "a ako ali bez bi bio da do dok gdje gde ga i iz ja je jer još kad kada kao ko koji li me mene mi moj moja mu "
        "na ne nema nije nisam o od on ona pa po pod sa sam samo se si smo su sve što šta ta te ti to tu u uz va za ću će",
        # Romanian
        "a ai al am are asta așa ca care ce cu cum când da dar de din doar e ea ei el este eu fi fără în îmi iar la le "
        "lui m-am mai mea meu mă mi n-am ne nu o pe pentru prin să se si și sunt sub te tot tu un una va vreau",
        # Finnish, Estonian
        "ei en et että he hän ja jo jos joka kaikki kanssa kuin kun kuka ma me mikä minun minut minä mitä mu mua mun "
        "mutta mä nyt niin no oli olen olet on ole ovat sa se sen sinun sinut sinä sitä sua sun sä te tämä vain vaan "
        "ma mina mind mis mul oled kui aga siis see ta",
        # Turkish
        "ama aşk ben bana beni benim bir biz bu da daha de değil diye en gibi hep her hiç için ile kadar ki mi ne nasıl "
        "o olsun sana sen seni senin sensin şimdi şu var ve ya yok çok",
        # Indonesian, Malay
        "ada aku akan apa bila bisa dalam dan dari di dia dirimu engkau hanya hati ini itu jangan juga kamu karena kau "
        "ke kita ku lagi mu oleh pada saat saja saya semua seperti tak telah tiada tidak untuk yang",
        # Hindi, Urdu and Punjabi in Latin letters
        "aa ae ae aan ab apna apne aur bhi da de dil di do ek haan hai hain hi ho hoke hoya hum hun is ishq jaan je jo "
        "ka kar karda kehnda ke ki ki kinna ko koi kude kya kyun le main mainu mein mera mere meri mujhe na naal nahi "
        "nahin ne ni nu nahin oh pata par pyaar rab raha sab se si sohniye ta tainu te tera tere teri tenu ton toh tu "
        "tujhe tum tumhe vi vich wich ve woh ye yeh",
    )
)

_LATIN_OR_HUNGARIAN = set("abcdefghijklmnopqrstuvwxyzáéíóöőúüűõû")


def foreign_share(tokens: Sequence[str]) -> float:
    """Largest share of the words that any one other language's little words explain."""
    if not tokens:
        return 0.0
    return max(sum(t in words for t in tokens) for words in _FUNCTION_WORDS) / len(tokens)


def foreign_letter_share(text: str) -> float:
    """Share of letters that neither Hungarian nor English uses, including whole other alphabets."""
    letters = [ch for ch in unicodedata.normalize("NFC", text.lower()) if ch.isalpha()]
    return sum(ch not in _LATIN_OR_HUNGARIAN for ch in letters) / len(letters) if letters else 0.0


# ---------------------------------------------------------------------------
# Syllables
# ---------------------------------------------------------------------------

_VOWELS = set("aeiouyæøœəı" + "аеиоуыэюяєіѵ" + "αεηιουω")
# Vowels that make a syllable of their own next to another one
_STRONG = set("aeoæøœə" + "аеиоуыэюяєі" + "αεηοω")
_STRESSED = set("íúìù" + "ίύ")
_DIPHTHONGS = {"ae", "ee", "oo", "aa", "oe", "αι", "ει", "οι", "ου"}
_ONSETS = {a + b for a in "bcdfgkptv" for b in "lr"} - {"dl", "tl"} | {
    "ch", "sh", "th", "ph", "gh", "kh", "dh", "bh", "jh", "zh", "qu", "gn", "ny", "ll", "sch", "chh", "cz", "sz", "rz", "nh", "lh",
} | {a + b for a in "бвгдкпртф" for b in "лр"}


def _base(ch: str) -> str:
    low = ch.lower()
    plain = unicodedata.normalize("NFD", low)[0]
    return low if low in "йё" else plain


def _is_vowel(ch: str) -> bool:
    return _base(ch) in _VOWELS or ch.lower() == "ё"


def syllabify_general_word(word: str) -> List[str]:
    """Split a word of any language into syllables: one consonant (or a natural pair) starts the next one.

    Final vowels are always sung ('ba-de', 'a-mo-re'). Words in scripts without separate vowel letters
    (Devanagari, Arabic, Japanese ...) stay whole, which is safer than cutting them at random.
    """
    raw = unicodedata.normalize("NFC", word.strip())
    if not raw:
        return []
    parts = [p for p in raw.split("-") if p]
    if len(parts) > 1:
        return [s for p in parts for s in syllabify_general_word(p)]

    # Vowel groups: one syllable each, cut where two full vowels or a stressed í/ú meet
    n = len(raw)
    vowel = [_is_vowel(ch) for ch in raw]
    for i, ch in enumerate(raw):
        nxt = i + 1 < n and vowel[i + 1]
        if ch.lower() == "y" and nxt:  # 'yo', 'ayer': a consonant
            vowel[i] = False
        if ch.lower() == "u" and i and raw[i - 1].lower() == "q" and nxt:  # 'que'
            vowel[i] = False
    groups: List[List[int]] = []
    for i in range(n):
        if not vowel[i]:
            continue
        if groups and groups[-1][1] == i:
            pair = raw[i - 1 : i + 1].lower()
            both_full = _base(pair[0]) in _STRONG and _base(pair[1]) in _STRONG
            full_now = _base(pair[1]) in _STRONG
            # 'schrei-en', 'mau-er': a glide between two full vowels opens the next syllable
            glide = full_now and _base(pair[0]) not in _STRONG and groups[-1][0] < i - 1 and _base(raw[i - 2]) in _STRONG
            if raw[i - 1 : i + 2].lower() == "eau":
                both_full = False
            if glide or (both_full and pair not in _DIPHTHONGS) or pair[0] in _STRESSED or pair[1] in _STRESSED:
                groups.append([i, i + 1])
            else:
                groups[-1][1] = i + 1
        else:
            groups.append([i, i + 1])
    if len(groups) < 2:
        return [raw]

    cuts = [0]
    for (_, end), (start, _) in zip(groups, groups[1:]):
        between = raw[end:start].lower()
        size = 0 if not between else 1
        for k in (3, 2):
            if between[-k:] in _ONSETS and len(between) >= k:
                size = k
                break
        cut = start - size
        cuts.append(cut)
    cuts.append(n)
    return [raw[a:b] for a, b in zip(cuts, cuts[1:]) if b > a]
