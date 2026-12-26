"""English syllabifier and bilingual (EN/HU) lyrics language detector for GHWT / Rock Band.

Implements a zero-dependency, offline English syllabifier tailored for Guitar Hero / Rock Band
`PART VOCALS` MIDI authoring:
- Preserves exact original spelling (`"".join(syllables) == word` for non-hyphenated words) and
  capitalization so in-game scrolling lyrics never mangle words.
- Handles English vowel digraphs/trigraphs (`ai`, `ea`, `ee`, `oa`, `oo`, `ou`, `eau`, etc.),
  silent final `-e`, silent `-ed`/`-es`, syllabic consonant+`-le` (`ta-ble`, `peo-ple`, `lit-tle`),
  `-tion`/`-sion`/`-cious` suffixes, `qu`/`gu` glides, contractions (`don't`, `didn't`, `gonna`,
  `rockin'`), and English consonant onset clusters (`th`, `sh`, `ch`, `str`, `thr`, etc.).
- Includes a curated high-frequency English rock/pop lyric exception dictionary for irregular
  English spellings (`every`, `heaven`, `together`, `beautiful`, `guitar`, `rhythm`, `fire`, etc.).
- Also provides `detect_lyrics_language(text)` to automatically distinguish Hungarian (`hu`) vs
  English (`en`) lyrics without external models or network calls.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from scripts.languages import foreign_letter_share, foreign_share

# Curated high-frequency English rock/pop lyric syllabifications.
# Invariant: "".join(parts) == key (exact character preservation).
_EN_SYLLABLE_EXCEPTIONS: Dict[str, List[str]] = {
    # Contractions & colloquial singing forms
    "don't": ["don't"],
    "won't": ["won't"],
    "can't": ["can't"],
    "ain't": ["ain't"],
    "shan't": ["shan't"],
    "aren't": ["aren't"],
    "weren't": ["weren't"],
    "didn't": ["did", "n't"],
    "couldn't": ["could", "n't"],
    "wouldn't": ["would", "n't"],
    "shouldn't": ["should", "n't"],
    "wasn't": ["was", "n't"],
    "isn't": ["is", "n't"],
    "doesn't": ["does", "n't"],
    "haven't": ["have", "n't"],
    "hasn't": ["has", "n't"],
    "hadn't": ["had", "n't"],
    "mustn't": ["must", "n't"],
    "needn't": ["need", "n't"],
    "i'm": ["i'm"],
    "you're": ["you're"],
    "we're": ["we're"],
    "they're": ["they're"],
    "he's": ["he's"],
    "she's": ["she's"],
    "it's": ["it's"],
    "that's": ["that's"],
    "what's": ["what's"],
    "who's": ["who's"],
    "where's": ["where's"],
    "there's": ["there's"],
    "here's": ["here's"],
    "let's": ["let's"],
    "i'll": ["i'll"],
    "you'll": ["you'll"],
    "we'll": ["we'll"],
    "they'll": ["they'll"],
    "he'll": ["he'll"],
    "she'll": ["she'll"],
    "it'll": ["it", "'ll"],
    "i've": ["i've"],
    "you've": ["you've"],
    "we've": ["we've"],
    "they've": ["they've"],
    "i'd": ["i'd"],
    "you'd": ["you'd"],
    "we'd": ["we'd"],
    "they'd": ["they'd"],
    "he'd": ["he'd"],
    "she'd": ["she'd"],
    "gonna": ["gon", "na"],
    "wanna": ["wan", "na"],
    "gotta": ["got", "ta"],
    "kinda": ["kin", "da"],
    "sorta": ["sor", "ta"],
    "outta": ["out", "ta"],
    "gimme": ["gim", "me"],
    "lemme": ["lem", "me"],
    "c'mon": ["c'", "mon"],
    "o'clock": ["o'", "clock"],
    "rock'n'roll": ["rock", "'n'", "roll"],
    "cause": ["cause"],
    "'cause": ["'cause"],
    "'til": ["'til"],
    "'round": ["'round"],
    # Irregular monosyllables often mis-split by naive rules
    "are": ["are"],
    "were": ["were"],
    "here": ["here"],
    "there": ["there"],
    "where": ["where"],
    "fire": ["fire"],
    "wire": ["wire"],
    "tired": ["tired"],
    "hour": ["hour"],
    "hours": ["hours"],
    "our": ["our"],
    "ours": ["ours"],
    "your": ["your"],
    "yours": ["yours"],
    "you": ["you"],
    "world": ["world"],
    "heart": ["heart"],
    "hearts": ["hearts"],
    "earth": ["earth"],
    "breathe": ["breathe"],
    "breath": ["breath"],
    "death": ["death"],
    "dead": ["dead"],
    "head": ["head"],
    "dream": ["dream"],
    "dreams": ["dreams"],
    "scream": ["scream"],
    "screams": ["screams"],
    "eyes": ["eyes"],
    "lies": ["lies"],
    "skies": ["skies"],
    "cries": ["cries"],
    "flies": ["flies"],
    "dies": ["dies"],
    "tries": ["tries"],
    "through": ["through"],
    "though": ["though"],
    "thought": ["thought"],
    "thoughts": ["thoughts"],
    "brought": ["brought"],
    "caught": ["caught"],
    "taught": ["taught"],
    "fought": ["fought"],
    "soul": ["soul"],
    "souls": ["souls"],
    "blood": ["blood"],
    "flood": ["flood"],
    "love": ["love"],
    "loves": ["loves"],
    "loved": ["loved"],
    "move": ["move"],
    "moves": ["moves"],
    "moved": ["moved"],
    "prove": ["prove"],
    "lose": ["lose"],
    "choose": ["choose"],
    "whose": ["whose"],
    "come": ["come"],
    "comes": ["comes"],
    "some": ["some"],
    "done": ["done"],
    "none": ["none"],
    "gone": ["gone"],
    "one": ["one"],
    "once": ["once"],
    "have": ["have"],
    "give": ["give"],
    "gives": ["gives"],
    "live": ["live"],
    "lives": ["lives"],
    "lived": ["lived"],
    "true": ["true"],
    "blue": ["blue"],
    "eye": ["eye"],
    "bye": ["bye"],
    "lie": ["lie"],
    "die": ["die"],
    "tie": ["tie"],
    "pie": ["pie"],
    "change": ["change"],
    "changed": ["changed"],
    "strange": ["strange"],
    "voice": ["voice"],
    "choice": ["choice"],
    "noise": ["noise"],
    "house": ["house"],
    "mouth": ["mouth"],
    "please": ["please"],
    "peace": ["peace"],
    "piece": ["piece"],
    "leave": ["leave"],
    "leaves": ["leaves"],
    "break": ["break"],
    "breaks": ["breaks"],
    "great": ["great"],
    "yeah": ["yeah"],
    "whoa": ["whoa"],
    "woah": ["woah"],
    "ooh": ["ooh"],
    "aah": ["aah"],
    "hmm": ["hmm"],
    "real": ["real"],
    "feel": ["feel"],
    "feels": ["feels"],
    "friend": ["friend"],
    "friends": ["friends"],
    "field": ["field"],
    "shield": ["shield"],
    "build": ["build"],
    "built": ["built"],
    "guilt": ["guilt"],
    "guess": ["guess"],
    "guest": ["guest"],
    "guard": ["guard"],
    "guide": ["guide"],
    "quick": ["quick"],
    "quite": ["quite"],
    "said": ["said"],
    "paid": ["paid"],
    "laid": ["laid"],
    "been": ["been"],
    "seen": ["seen"],
    "queen": ["queen"],
    "green": ["green"],
    "sweet": ["sweet"],
    "street": ["street"],
    "streets": ["streets"],
    "night": ["night"],
    "nights": ["nights"],
    "light": ["light"],
    "lights": ["lights"],
    "right": ["right"],
    "fight": ["fight"],
    "sight": ["sight"],
    "bright": ["bright"],
    "flight": ["flight"],
    "might": ["might"],
    "tight": ["tight"],
    "high": ["high"],
    "sigh": ["sigh"],
    "rain": ["rain"],
    "pain": ["pain"],
    "train": ["train"],
    "brain": ["brain"],
    "chain": ["chain"],
    "chains": ["chains"],
    "wait": ["wait"],
    "straight": ["straight"],
    "road": ["road"],
    "door": ["door"],
    "floor": ["floor"],
    "more": ["more"],
    "four": ["four"],
    "pour": ["pour"],
    "sure": ["sure"],
    "pure": ["pure"],
    "cure": ["cure"],
    # High-frequency multi-syllable rock/pop lyrics
    "people": ["peo", "ple"],
    "little": ["lit", "tle"],
    "middle": ["mid", "dle"],
    "simple": ["sim", "ple"],
    "single": ["sin", "gle"],
    "trouble": ["trou", "ble"],
    "double": ["dou", "ble"],
    "couple": ["cou", "ple"],
    "purple": ["pur", "ple"],
    "circle": ["cir", "cle"],
    "bottle": ["bot", "tle"],
    "battle": ["bat", "tle"],
    "candle": ["can", "dle"],
    "handle": ["han", "dle"],
    "table": ["ta", "ble"],
    "angel": ["an", "gel"],
    "angels": ["an", "gels"],
    "devil": ["de", "vil"],
    "evil": ["e", "vil"],
    "heaven": ["hea", "ven"],
    "heavens": ["hea", "vens"],
    "seven": ["se", "ven"],
    "eleven": ["e", "le", "ven"],
    "never": ["ne", "ver"],
    "ever": ["e", "ver"],
    "forever": ["for", "e", "ver"],
    "forevermore": ["for", "e", "ver", "more"],
    "together": ["to", "ge", "ther"],
    "another": ["a", "no", "ther"],
    "other": ["o", "ther"],
    "others": ["o", "thers"],
    "mother": ["mo", "ther"],
    "father": ["fa", "ther"],
    "brother": ["bro", "ther"],
    "sister": ["sis", "ter"],
    "water": ["wa", "ter"],
    "better": ["bet", "ter"],
    "letter": ["let", "ter"],
    "bitter": ["bit", "ter"],
    "summer": ["sum", "mer"],
    "winter": ["win", "ter"],
    "river": ["ri", "ver"],
    "silver": ["sil", "ver"],
    "over": ["o", "ver"],
    "under": ["un", "der"],
    "after": ["af", "ter"],
    "before": ["be", "fore"],
    "because": ["be", "cause"],
    "between": ["be", "tween"],
    "believe": ["be", "lieve"],
    "believed": ["be", "lieved"],
    "behind": ["be", "hind"],
    "beyond": ["be", "yond"],
    "become": ["be", "come"],
    "becomes": ["be", "comes"],
    "begin": ["be", "gin"],
    "begins": ["be", "gins"],
    "alone": ["a", "lone"],
    "alive": ["a", "live"],
    "awake": ["a", "wake"],
    "away": ["a", "way"],
    "around": ["a", "round"],
    "about": ["a", "bout"],
    "above": ["a", "bove"],
    "across": ["a", "cross"],
    "again": ["a", "gain"],
    "against": ["a", "gainst"],
    "afraid": ["a", "fraid"],
    "already": ["al", "rea", "dy"],
    "always": ["al", "ways"],
    "almost": ["al", "most"],
    "every": ["ev", "ery"],
    "everyone": ["ev", "ery", "one"],
    "everything": ["ev", "ery", "thing"],
    "everybody": ["ev", "ery", "bo", "dy"],
    "everywhere": ["ev", "ery", "where"],
    "everyday": ["ev", "ery", "day"],
    "beautiful": ["beau", "ti", "ful"],
    "wonderful": ["won", "der", "ful"],
    "powerful": ["pow", "er", "ful"],
    "power": ["pow", "er"],
    "flower": ["flow", "er"],
    "flowers": ["flow", "ers"],
    "tower": ["tow", "er"],
    "shower": ["show", "er"],
    "higher": ["high", "er"],
    "desire": ["de", "sire"],
    "yesterday": ["yes", "ter", "day"],
    "tomorrow": ["to", "mor", "row"],
    "tonight": ["to", "night"],
    "today": ["to", "day"],
    "midnight": ["mid", "night"],
    "sunlight": ["sun", "light"],
    "moonlight": ["moon", "light"],
    "starlight": ["star", "light"],
    "highway": ["high", "way"],
    "nothing": ["no", "thing"],
    "something": ["some", "thing"],
    "anything": ["a", "ny", "thing"],
    "someone": ["some", "one"],
    "anyone": ["a", "ny", "one"],
    "nobody": ["no", "bo", "dy"],
    "somebody": ["some", "bo", "dy"],
    "anybody": ["a", "ny", "bo", "dy"],
    "somewhere": ["some", "where"],
    "nowhere": ["no", "where"],
    "anywhere": ["a", "ny", "where"],
    "sometimes": ["some", "times"],
    "inside": ["in", "side"],
    "outside": ["out", "side"],
    "without": ["with", "out"],
    "within": ["with", "in"],
    "into": ["in", "to"],
    "onto": ["on", "to"],
    "until": ["un", "til"],
    "upon": ["u", "pon"],
    "guitar": ["gui", "tar"],
    "guitars": ["gui", "tars"],
    "guilty": ["guil", "ty"],
    "quiet": ["qui", "et"],
    "giant": ["gi", "ant"],
    "riot": ["ri", "ot"],
    "lion": ["li", "on"],
    "question": ["ques", "tion"],
    "rhythm": ["rhy", "thm"],
    "symphony": ["sym", "pho", "ny"],
    "mystery": ["mys", "te", "ry"],
    "memory": ["me", "mo", "ry"],
    "memories": ["me", "mo", "ries"],
    "history": ["his", "to", "ry"],
    "victory": ["vic", "to", "ry"],
    "factory": ["fac", "to", "ry"],
    "family": ["fa", "mi", "ly"],
    "finally": ["fi", "nal", "ly"],
    "really": ["real", "ly"],
    "lonely": ["lone", "ly"],
    "only": ["on", "ly"],
    "holy": ["ho", "ly"],
    "slowly": ["slow", "ly"],
    "crazy": ["cra", "zy"],
    "baby": ["ba", "by"],
    "lady": ["la", "dy"],
    "maybe": ["may", "be"],
    "ready": ["rea", "dy"],
    "heavy": ["hea", "vy"],
    "steady": ["stea", "dy"],
    "happy": ["hap", "py"],
    "sorry": ["sor", "ry"],
    "story": ["sto", "ry"],
    "stories": ["sto", "ries"],
    "glory": ["glo", "ry"],
    "worry": ["wor", "ry"],
    "hurry": ["hur", "ry"],
    "carry": ["car", "ry"],
    "marry": ["mar", "ry"],
    "party": ["par", "ty"],
    "dirty": ["dir", "ty"],
    "pretty": ["pret", "ty"],
    "empty": ["emp", "ty"],
    "city": ["ci", "ty"],
    "pity": ["pi", "ty"],
    "body": ["bo", "dy"],
    "music": ["mu", "sic"],
    "magic": ["ma", "gic"],
    "electric": ["e", "lec", "tric"],
    "fantasy": ["fan", "ta", "sy"],
    "ecstasy": ["ec", "sta", "sy"],
    "energy": ["e", "ner", "gy"],
    "enemy": ["e", "ne", "my"],
    "enemies": ["e", "ne", "mies"],
    "paradise": ["pa", "ra", "dise"],
    "sacrifice": ["sa", "cri", "fice"],
    "butterfly": ["but", "ter", "fly"],
    "lullaby": ["lul", "la", "by"],
    "goodbye": ["good", "bye"],
    "radio": ["ra", "di", "o"],
    "video": ["vi", "de", "o"],
    "stereo": ["ste", "re", "o"],
    "hero": ["he", "ro"],
    "heroes": ["he", "roes"],
    "zero": ["ze", "ro"],
    "echo": ["e", "cho"],
    "echoes": ["e", "choes"],
    "shadow": ["sha", "dow"],
    "shadows": ["sha", "dows"],
    "window": ["win", "dow"],
    "windows": ["win", "dows"],
    "follow": ["fol", "low"],
    "hollow": ["hol", "low"],
    "sorrow": ["sor", "row"],
    "yellow": ["yel", "low"],
    "pillow": ["pil", "low"],
    "rainbow": ["rain", "bow"],
    "diamond": ["dia", "mond"],
    "diamonds": ["dia", "monds"],
    "business": ["busi", "ness"],
    "different": ["dif", "fer", "ent"],
    "evening": ["eve", "ning"],
    "favorite": ["fa", "vo", "rite"],
    "favourite": ["fa", "vou", "rite"],
    "camera": ["ca", "me", "ra"],
    "natural": ["na", "tu", "ral"],
    "several": ["se", "ve", "ral"],
    "emotion": ["e", "mo", "tion"],
    "emotions": ["e", "mo", "tions"],
    "devotion": ["de", "vo", "tion"],
    "motion": ["mo", "tion"],
    "ocean": ["o", "cean"],
    "nation": ["na", "tion"],
    "station": ["sta", "tion"],
    "creation": ["cre", "a", "tion"],
    "salvation": ["sal", "va", "tion"],
    "temptation": ["temp", "ta", "tion"],
    "sensation": ["sen", "sa", "tion"],
    "revolution": ["re", "vo", "lu", "tion"],
    "evolution": ["e", "vo", "lu", "tion"],
    "illusion": ["il", "lu", "sion"],
    "confusion": ["con", "fu", "sion"],
    "vision": ["vi", "sion"],
    "decision": ["de", "ci", "sion"],
    "passion": ["pas", "sion"],
    "mission": ["mis", "sion"],
    "tension": ["ten", "sion"],
    "remember": ["re", "mem", "ber"],
    "december": ["de", "cem", "ber"],
    "november": ["no", "vem", "ber"],
    "september": ["sep", "tem", "ber"],
    "october": ["oc", "to", "ber"],
    "broken": ["bro", "ken"],
    "spoken": ["spo", "ken"],
    "chosen": ["cho", "sen"],
    "frozen": ["fro", "zen"],
    "open": ["o", "pen"],
    "golden": ["gol", "den"],
    "fallen": ["fal", "len"],
    "stolen": ["sto", "len"],
    "hidden": ["hid", "den"],
    "driven": ["dri", "ven"],
    "given": ["gi", "ven"],
    "forgiven": ["for", "gi", "ven"],
    "unforgiven": ["un", "for", "gi", "ven"],
    "forgotten": ["for", "got", "ten"],
    "puppet": ["pup", "pet"],
    "puppets": ["pup", "pets"],
    "master": ["mas", "ter"],
    "faster": ["fas", "ter"],
    "disaster": ["di", "sas", "ter"],
    "monster": ["mon", "ster"],
    "thunder": ["thun", "der"],
    "lightning": ["light", "ning"],
    "darkness": ["dark", "ness"],
    "madness": ["mad", "ness"],
    "sadness": ["sad", "ness"],
    "silence": ["si", "lence"],
    "violence": ["vi", "o", "lence"],
    "distance": ["dis", "tance"],
    "existence": ["e", "xis", "tence"],
    "innocence": ["in", "no", "cence"],
    "cigarette": ["ci", "ga", "rette"],
    "silhouette": ["sil", "hou", "ette"],
    "sympathy": ["sym", "pa", "thy"],
    "tragedy": ["tra", "ge", "dy"],
    "melody": ["me", "lo", "dy"],
    "harmony": ["har", "mo", "ny"],
    "destiny": ["des", "ti", "ny"],
    "gravity": ["gra", "vi", "ty"],
    "reality": ["re", "a", "li", "ty"],
    "eternity": ["e", "ter", "ni", "ty"],
    "infinity": ["in", "fi", "ni", "ty"],
    "sanity": ["sa", "ni", "ty"],
    "insanity": ["in", "sa", "ni", "ty"],
    "humanity": ["hu", "ma", "ni", "ty"],
    "society": ["so", "ci", "e", "ty"],
    "anxiety": ["an", "xi", "e", "ty"],
    "american": ["a", "me", "ri", "can"],
    "california": ["ca", "li", "for", "nia"],
    "bohemian": ["bo", "he", "mi", "an"],
    "rhapsody": ["rhap", "so", "dy"],
    "spirit": ["spi", "rit"],
    "entertain": ["en", "ter", "tain"],
    "contagious": ["con", "ta", "gious"],
    "dangerous": ["dan", "ge", "rous"],
    "famous": ["fa", "mous"],
    "jealous": ["jea", "lous"],
    "nervous": ["ner", "vous"],
    "serious": ["se", "ri", "ous"],
    "curious": ["cu", "ri", "ous"],
    "furious": ["fu", "ri", "ous"],
    "glorious": ["glo", "ri", "ous"],
    "precious": ["pre", "cious"],
    "conscious": ["con", "scious"],
    "sandman": ["sand", "man"],
    "neverland": ["ne", "ver", "land"],
    "nightmare": ["night", "mare"],
    "whatever": ["what", "e", "ver"],
    "whenever": ["when", "e", "ver"],
    "wherever": ["where", "e", "ver"],
    "whoever": ["who", "e", "ver"],
    "however": ["how", "e", "ver"],
    "crying": ["cry", "ing"],
    "dying": ["dy", "ing"],
    "flying": ["fly", "ing"],
    "trying": ["try", "ing"],
    "lying": ["ly", "ing"],
    "playing": ["play", "ing"],
    "staying": ["stay", "ing"],
    "saying": ["say", "ing"],
    "praying": ["pray", "ing"],
    "screaming": ["screa", "ming"],
    "dreaming": ["drea", "ming"],
    "breathing": ["brea", "thing"],
    "bleeding": ["blee", "ding"],
    "feeling": ["fee", "ling"],
    "feelings": ["fee", "lings"],
    "running": ["run", "ning"],
    "falling": ["fal", "ling"],
    "calling": ["cal", "ling"],
    "burning": ["bur", "ning"],
    "turning": ["tur", "ning"],
    "waiting": ["wai", "ting"],
    "spinning": ["spin", "ning"],
    "winning": ["win", "ning"],
    "losing": ["lo", "sing"],
    "whispering": ["whis", "pe", "ring"],
    "wandering": ["wan", "de", "ring"],
    "wondering": ["won", "de", "ring"],
    "listening": ["lis", "te", "ning"],
    "happening": ["hap", "pe", "ning"],
    "opening": ["o", "pe", "ning"],
}

_EN_VOWEL_TRIGRAPHS = ("eau", "iou", "eou", "ieu", "uoy")
_EN_VOWEL_DIGRAPHS = (
    "ai",
    "au",
    "aw",
    "ay",
    "ea",
    "ee",
    "ei",
    "eu",
    "ew",
    "ey",
    "ie",
    "oa",
    "oe",
    "oi",
    "oo",
    "ou",
    "ow",
    "oy",
    "ue",
    "ui",
    "uy",
)
_EN_VALID_ONSETS_3 = {"scr", "shr", "spl", "spr", "str", "thr", "squ"}
_EN_VALID_ONSETS_2 = {
    "bl",
    "br",
    "ch",
    "cl",
    "cr",
    "dr",
    "dw",
    "fl",
    "fr",
    "gl",
    "gr",
    "kn",
    "ph",
    "pl",
    "pr",
    "qu",
    "sc",
    "sh",
    "sk",
    "sl",
    "sm",
    "sn",
    "sp",
    "st",
    "sw",
    "th",
    "tr",
    "tw",
    "wh",
    "wr",
}
_EN_CODA_DIGRAPHS = {"ck", "ng", "gh"}
_EN_CONSONANT_DIGRAPHS = {"ch", "sh", "th", "ph", "wh", "qu", "ck", "ng", "gh"}
_EN_VOWELS = set("aeiou")
_EN_SYLLABIC_LE_CONSONANTS = set("bcdfgkpstz")
_EN_SIBILANT_ENDINGS = ("s", "x", "z", "ch", "sh", "c", "g")


def _restore_case_from_original(original: str, lower_parts: List[str]) -> List[str]:
    """Slice original word using lengths of lowercase syllable parts to preserve exact case."""
    out: List[str] = []
    pos = 0
    for p in lower_parts:
        plen = len(p)
        out.append(original[pos : pos + plen])
        pos += plen
    if pos < len(original) and out:
        out[-1] += original[pos:]
    return out


def _find_english_nuclei(lower: str) -> List[Tuple[int, int]]:
    """Find (start, end) spans of English vowel nuclei inside a lowercase alphabetic word."""
    n = len(lower)
    nuclei: List[Tuple[int, int]] = []
    i = 0
    while i < n:
        ch = lower[i]

        # 'qu' + vowel or 'gu' + e/i/a (e.g. 'queen', 'quiet', 'guitar', 'guess', 'guard'):
        # the 'u' acts as a glide, not its own syllable nucleus.
        if ch == "u" and i > 0 and lower[i - 1] in ("q", "g") and i + 1 < n and lower[i + 1] in "aeioy":
            if lower[i - 1] == "q" or (i >= 1 and lower[i + 1] in "eia"):
                i += 1
                continue

        # Check vowel trigraphs
        if i + 3 <= n and lower[i : i + 3] in _EN_VOWEL_TRIGRAPHS:
            nuclei.append((i, i + 3))
            i += 3
            continue

        # Check -tion / -sion / -cion / -cial / -tial / -cian / -cious / -tious / -gious / -geous
        if ch in ("i", "e") and i > 0 and lower[i - 1] in ("t", "s", "c", "g"):
            tail = lower[i:]
            if re.match(r"^(?:ion|ial|ian|ious|eous)(?:s|ed|ing|al|ly)?$", tail):
                # Merge the 'io'/'ia'/'iou'/'eou' into a single nucleus
                m = re.match(r"^[aeiou]+", tail)
                vlen = len(m.group(0)) if m else 1
                nuclei.append((i, i + vlen))
                i += vlen
                continue

        # Check vowel digraphs (note: 'aw'/'ew'/'ow' are vowel digraphs only when not followed by another vowel?
        # Actually 'pow-er', 'flow-er' are in exceptions; 'aw'/'ew'/'ow' before consonant or end is a digraph)
        if i + 2 <= n and lower[i : i + 2] in _EN_VOWEL_DIGRAPHS:
            dg = lower[i : i + 2]
            # 'aw'/'ew'/'ow' followed directly by a vowel (e.g. 'away', 'awake', 'power', 'flower', 'sewer')
            # uses 'w' as consonant onset of the next syllable rather than part of the first vowel!
            if dg[1] == "w" and i + 2 < n and lower[i + 2] in "aeiouy":
                nuclei.append((i, i + 1))
                i += 1
                continue
            # 'ay'/'ey'/'oy'/'uy' followed by a vowel (e.g. 'player', 'beyond', 'royal', 'coyote') -> keep 'ay'/'oy' as 1 or split 'y'
            if dg[1] == "y" and i + 2 < n and lower[i + 2] in "aeiou":
                # For 'play-er', 'stay-ing' (i), 'roy-al': keep digraph together so split occurs right after y!
                nuclei.append((i, i + 2))
                i += 2
                continue
            nuclei.append((i, i + 2))
            i += 2
            continue

        if ch in _EN_VOWELS:
            nuclei.append((i, i + 1))
            i += 1
            continue

        # 'y' is a vowel in English when not word-initial and either:
        # - not directly followed by a vowel ('my', 'baby', 'rhythm', 'mystery'), OR
        # - preceded by a consonant and followed by 'i' ('tryin'', 'cryin'', 'flying', 'dying', 'lying').
        if ch == "y":
            next_is_v = (i + 1 < n) and (lower[i + 1] in _EN_VOWELS)
            prev_is_c = (i > 0) and (lower[i - 1] not in _EN_VOWELS)
            if i > 0 and (not next_is_v or (prev_is_c and lower[i + 1] == "i")):
                nuclei.append((i, i + 1))
            i += 1
            continue

        i += 1

    if len(nuclei) <= 1:
        return nuclei

    # Drop silent internal 'e' before common consonant-initial suffixes:
    # e.g. 'hopeless' -> hope-less, 'peaceful' -> peace-ful, 'movement' -> move-ment, 'safely' -> safe-ly
    filtered: List[Tuple[int, int]] = []
    for idx, (s, e) in enumerate(nuclei):
        if (
            idx > 0
            and idx < len(nuclei) - 1
            and (e - s) == 1
            and lower[s] == "e"
            and re.match(r"^(?:ly|ment|ments|ness|ful|less|ty|teen|ward|wards)$", lower[e:])
            and s >= 2
            and lower[s - 1] not in _EN_VOWELS
            and lower[s - 1] != "l"  # keep 'gen-tle-ly' / 'sim-ple-ness'
        ):
            continue
        filtered.append((s, e))
    nuclei = filtered if filtered else nuclei

    if len(nuclei) <= 1:
        return nuclei

    # Handle silent final '-e', '-es', '-ed'
    last_s, last_e = nuclei[-1]
    if (last_e - last_s) == 1 and lower[last_s] == "e":
        # 1. Final bare '-e'
        if last_e == n:
            is_syllabic_le = (
                last_s >= 2
                and lower[last_s - 1] == "l"
                and lower[last_s - 2] in _EN_SYLLABIC_LE_CONSONANTS
            )
            if not is_syllabic_le:
                nuclei.pop()
        # 2. Final '-es'
        elif lower[last_s:] == "es":
            pre = lower[:last_s]
            is_syllabic_les = (
                len(pre) >= 2
                and pre[-1] == "l"
                and pre[-2] in _EN_SYLLABIC_LE_CONSONANTS
            )
            is_sibilant = any(pre.endswith(sib) for sib in _EN_SIBILANT_ENDINGS)
            if not is_syllabic_les and not is_sibilant:
                nuclei.pop()
        # 3. Final '-ed'
        elif lower[last_s:] == "ed":
            pre = lower[:last_s]
            is_syllabic_led = (
                len(pre) >= 2
                and pre[-1] == "l"
                and pre[-2] in _EN_SYLLABIC_LE_CONSONANTS
            )
            is_td = bool(pre) and pre[-1] in ("t", "d")
            if not is_syllabic_led and not is_td:
                nuclei.pop()

    return nuclei


def _choose_cluster_split(lower: str, e1: int, s2: int, next_end: int) -> int:
    """Choose the split index inside consonant cluster lower[e1:s2]."""
    clen = s2 - e1
    if clen <= 0:
        return s2
    cluster = lower[e1:s2]

    # Trailing syllabic -le / -les / -led (e.g. 'ta-ble', 'sin-gle', 'lit-tle', 'can-dle')
    if (
        next_end <= len(lower)
        and lower[s2:] in ("e", "es", "ed")
        and clen >= 2
        and cluster[-1] == "l"
        and cluster[-2] in _EN_SYLLABIC_LE_CONSONANTS
    ):
        return s2 - 2

    if clen == 1:
        # 'x' stays in coda ('ex-it', 'tax-i', 'box-es')
        if cluster == "x":
            return s2
        return e1

    # Check common vowel-initial inflectional suffixes: -ing, -ed, -er, -est, -es
    # When preceded by coda digraph 'ck' or 'ng' (e.g. 'rock-ing', 'sing-ing', 'kick-er'), split AFTER digraph!
    if cluster[:2] in _EN_CODA_DIGRAPHS:
        return e1 + 2

    # Double consonants split right down the middle ('run-ning', 'sum-mer', 'bet-ter', 'hap-py')
    if clen == 2 and cluster[0] == cluster[1]:
        return e1 + 1

    # Indivisible 2-letter consonant digraphs ('th', 'sh', 'ch', 'ph', 'wh', 'qu')
    if clen == 2 and cluster in _EN_CONSONANT_DIGRAPHS:
        return e1

    # 3+ letter clusters: find longest valid English onset at the right edge of the cluster
    if clen >= 3:
        if cluster[-3:] in _EN_VALID_ONSETS_3:
            return s2 - 3
        if cluster[-2:] in _EN_VALID_ONSETS_2:
            # Don't split a preceding double consonant unevenly; e.g. 'ap-ple' handled above, 'mat-tress' -> mat-tress
            return s2 - 2
        return s2 - 1

    # 2-letter cluster: keep valid English onset together if it's a stop/fricative + liquid/glide
    # (e.g. 'se-cret', 'a-fraid', 'e-lec-tric'), otherwise split VC-CV ('mas-ter', 'win-ter', 'un-der', 'doc-tor')
    if cluster in {"bl", "br", "cl", "cr", "dr", "fl", "fr", "gl", "gr", "pl", "pr", "tr", "tw", "dw", "wr"}:
        return e1
    return e1 + 1


def syllabify_english_word(word: str) -> List[str]:
    """Split a single English word into Guitar Hero / Rock Band syllables.

    Examples:
        'beautiful'  -> ['beau', 'ti', 'ful']
        'together'   -> ['to', 'ge', 'ther']
        'guitar'     -> ['gui', 'tar']
        'revolution' -> ['re', 'vo', 'lu', 'tion']
        'dream'      -> ['dream']
        'make'       -> ['make']
        'screaming'  -> ['screa', 'ming']
        "didn't"     -> ['did', "n't"]
        "don't"      -> ["don't"]
    """
    raw = word.strip()
    if not raw:
        return []

    # Normalize curly apostrophes inside words for matching while keeping output clean
    raw_norm = raw.replace("’", "'").replace("‘", "'")

    # Explicit hyphenated compound words (e.g. 'heart-shaped', 'all-night')
    if "-" in raw_norm:
        parts = [p for p in raw_norm.split("-") if p]
        if len(parts) > 1:
            result: List[str] = []
            for p in parts:
                result.extend(syllabify_english_word(p))
            return result

    # Separate leading/trailing punctuation (keep internal apostrophes like "don't", "didn't", "c'mon")
    m = re.match(r"^([^A-Za-z0-9']*)(.*?)([^A-Za-z0-9']*)$", raw_norm)
    if not m:
        return [raw_norm]
    lead_punct, core, trail_punct = m.groups()
    if not core:
        return [raw_norm]

    # Exact exception dictionary lookup (includes contractions like "didn't", "'cause", "rock'n'roll")
    lower_core = core.lower()
    if lower_core in _EN_SYLLABLE_EXCEPTIONS:
        syls = _restore_case_from_original(core, _EN_SYLLABLE_EXCEPTIONS[lower_core])
        syls[0] = lead_punct + syls[0]
        syls[-1] = syls[-1] + trail_punct
        return syls

    # Handle leading/trailing elided apostrophes like "'round", "runnin'", "livin'", "singin'"
    extra_lead = ""
    extra_trail = ""
    work_core = core
    if work_core.startswith("'"):
        extra_lead = "'"
        work_core = work_core[1:]
    if work_core.endswith("'"):
        extra_trail = "'"
        work_core = work_core[:-1]
    if not work_core:
        return [raw_norm]

    lower_work = work_core.lower()
    if lower_work in _EN_SYLLABLE_EXCEPTIONS:
        syls = _restore_case_from_original(work_core, _EN_SYLLABLE_EXCEPTIONS[lower_work])
        syls[0] = lead_punct + extra_lead + syls[0]
        syls[-1] = syls[-1] + extra_trail + trail_punct
        return syls

    # Handle general `...n't` contractions (e.g. `mightn't`)
    if lower_work.endswith("n't") and len(lower_work) > 4:
        stem = work_core[:-3]
        if stem[-1].lower() not in "aeiourn":
            syls = syllabify_english_word(stem) + [work_core[-3:]]
            syls[0] = lead_punct + extra_lead + syls[0]
            syls[-1] = syls[-1] + extra_trail + trail_punct
            return syls

    # Handle general possessive or contracted apostrophe suffixes ('s, 're, 've, 'll, 'd, 'm)
    apos_suffix = ""
    m_apos = re.match(r"^([A-Za-z]+)('(?:s|re|ve|ll|d|m))$", work_core, re.IGNORECASE)
    if m_apos:
        work_core = m_apos.group(1)
        apos_suffix = m_apos.group(2)
        lower_work = work_core.lower()
        if lower_work in _EN_SYLLABLE_EXCEPTIONS:
            syls = _restore_case_from_original(work_core, _EN_SYLLABLE_EXCEPTIONS[lower_work])
            syls[0] = lead_punct + extra_lead + syls[0]
            syls[-1] = syls[-1] + apos_suffix + extra_trail + trail_punct
            return syls

    # Algorithmic English syllabification
    nuclei = _find_english_nuclei(lower_work)
    if len(nuclei) <= 1:
        return [lead_punct + extra_lead + work_core + apos_suffix + extra_trail + trail_punct]

    splits: List[int] = [0]
    for k in range(len(nuclei) - 1):
        _, e1 = nuclei[k]
        s2, e2 = nuclei[k + 1]
        sp = _choose_cluster_split(lower_work, e1, s2, e2)
        if sp > splits[-1] and sp < len(work_core):
            splits.append(sp)
    splits.append(len(work_core))

    syllables: List[str] = []
    for idx in range(len(splits) - 1):
        chunk = work_core[splits[idx] : splits[idx + 1]]
        if chunk:
            syllables.append(chunk)

    if not syllables:
        return [raw_norm]

    syllables[0] = lead_punct + extra_lead + syllables[0]
    syllables[-1] = syllables[-1] + apos_suffix + extra_trail + trail_punct
    return syllables


# ---------------------------------------------------------------------------
# Bilingual (Hungarian vs English) Text Language Detector
# ---------------------------------------------------------------------------

_HU_UNIQUE_DIACRITICS = set("őűŐŰ")
_HU_ALL_DIACRITICS = set("áéíóöőúüűÁÉÍÓÖŐÚÜŰ")

_HU_STOPWORDS = {
    "a", "az", "és", "hogy", "nem", "egy", "van", "csak", "már", "még", "meg",
    "volt", "lesz", "vagy", "ezt", "azt", "aki", "ami", "mint", "mert", "ha",
    "de", "is", "el", "fel", "be", "ki", "le", "ne", "te", "én", "mi", "ti",
    "ők", "nekem", "neked", "veled", "velem", "minden", "semmi", "soha",
    "mindig", "most", "itt", "ott", "ahol", "mikor", "amikor", "szeret",
    "élet", "világ", "szív", "fáj", "tudom", "látom", "mondd", "gyere",
    "nincs", "sincs", "leszek", "vagyok", "vagyunk", "voltam", "lenne",
    "kicsi", "nagy", "rossz", "szép", "új", "régi", "este", "éjjel", "nap",
    "ez", "aztán", "pedig", "sem", "se", "igen", "persze", "talán", "olyan",
    "ilyen", "milyen", "miért", "hova", "honnan", "kivel", "mivel", "néha",
    "sokat", "kevés", "több", "jobb", "rosszabb", "elég", "tovább", "vissza",
    # ASCII-folded variants for unaccented Hungarian lyrics
    "es", "mar", "meg", "en", "ok", "elet", "vilag", "sziv", "faj", "szep",
    "miert", "talan", "neha", "eleg", "tovabb", "uj", "regi",
}

_EN_STOPWORDS = {
    "the", "and", "you", "that", "was", "for", "are", "with", "his", "they",
    "this", "have", "from", "one", "had", "but", "not", "what", "all", "were",
    "when", "your", "can", "said", "there", "which", "she", "how", "their",
    "will", "other", "about", "out", "then", "them", "these", "some", "her",
    "would", "make", "like", "him", "into", "time", "has", "look", "two",
    "more", "see", "way", "could", "people", "my", "than", "first", "been",
    "who", "now", "down", "day", "did", "get", "come", "made", "just", "know",
    "take", "love", "never", "feel", "away", "back", "night", "heart", "life",
    "world", "don't", "can't", "won't", "i'm", "you're", "we're", "it's",
    "that's", "ain't", "gonna", "wanna", "gotta", "yeah", "baby", "tonight",
    "forever", "everything", "nothing", "because", "'cause", "where", "here",
    "still", "through", "again", "before", "after", "only", "every", "never",
    "always", "let", "me", "we", "us", "our", "of", "to", "in", "on", "at",
    "by", "up", "so", "if", "or", "no", "yes", "it", "he", "do", "go", "be",
}

_HU_DIGRAPH_RE = re.compile(r"(?:sz|zs|gy|ny|cs|dzs)")
_EN_PATTERN_RE = re.compile(r"(?:th|wh|sh|ght|tion|sion|ing\b|n't\b|'re\b|'ve\b|'ll\b|'m\b)")


# Little words the scoring above leaves out because Hungarian or other languages have them too
_EN_COMMON = _EN_STOPWORDS | {"a", "i", "is", "an", "as", "am"}
# On real songs 20-60 % of the words are little words of the song's own language; in the lyrics of
# another language that merely shares some spellings or quotes a line of English it is under 12 %
_MIN_SHARE = {"hu": 0.14, "en": 0.22}


def _is_convincing(language: str, tokens: List[str], cleaned: str) -> bool:
    """True when the text really reads as `language`, not merely more like it than like the other one."""
    if foreign_letter_share(cleaned) > 0.01:
        return False
    if language == "en":
        own = sum(t in _EN_COMMON or bool(re.search(r"(?:n't|'re|'ve|'ll|'m|in')$", t)) for t in tokens) / len(tokens)
    else:
        own = sum(t in _HU_STOPWORDS or any(ch in "öőüű" for ch in t) for t in tokens) / len(tokens)
    return own >= _MIN_SHARE[language] and own > foreign_share(tokens)


def detect_lyrics_language(text: Optional[str]) -> Optional[str]:
    """Detect whether lyric text is Hungarian ('hu') or English ('en').

    Returns None when the text is empty, too short/ambiguous (e.g. 'la la la') or not convincingly
    either of the two, so callers can ask the vocal audio instead of guessing.
    """
    guess = _closer_of_hungarian_and_english(text)
    if guess is None:
        return None
    cleaned, tokens = _detection_words(str(text))
    return guess if _is_convincing(guess, tokens, cleaned) else None


def _detection_words(text: str) -> Tuple[str, List[str]]:
    """The text without section headers and bracketed remarks, and its words in any alphabet."""
    cleaned = re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", text).replace("’", "'").replace("‘", "'")
    return cleaned, re.findall(r"[^\W\d_]+(?:'[^\W\d_]*)*", cleaned.lower())


def _closer_of_hungarian_and_english(text: Optional[str]) -> Optional[str]:
    """Which of the two the text resembles more; None without any evidence."""
    if not text or not text.strip():
        return None

    # Strip bracketed section headers like [Verse 1], [Chorus], [Refrén] so English
    # standard labels like "[Chorus]" don't bias Hungarian lyrics toward English!
    cleaned = re.sub(r"\[[^\]]*\]", " ", text)
    cleaned = re.sub(r"\([^)]*\)", " ", cleaned)
    cleaned = cleaned.replace("’", "'").replace("‘", "'")

    tokens = re.findall(r"[A-Za-zÁÉÍÓÖŐÕÚÜŰÛáéíóöőõúüűû']+", cleaned.lower())
    if not tokens:
        return None

    hu_score = 0.0
    en_score = 0.0

    # 1. Diacritics (strongest signal for Hungarian)
    unique_hu_chars = sum(1 for ch in cleaned if ch in _HU_UNIQUE_DIACRITICS)
    all_hu_chars = sum(1 for ch in cleaned if ch in _HU_ALL_DIACRITICS)
    hu_score += unique_hu_chars * 4.5
    hu_score += (all_hu_chars - unique_hu_chars) * 2.2

    # 2. Stopword / function-word hits
    for tok in tokens:
        if tok in _HU_STOPWORDS and tok not in _EN_STOPWORDS:
            hu_score += 2.0
        elif tok in _EN_STOPWORDS and tok not in _HU_STOPWORDS:
            en_score += 2.0
        if "'" in tok and re.search(r"(?:n't|'re|'ve|'ll|'m|'d|'s|in')$", tok):
            en_score += 2.5

    # 3. Orthographic n-gram patterns
    joined = " ".join(tokens)
    hu_score += len(_HU_DIGRAPH_RE.findall(joined)) * 0.75
    en_score += len(_EN_PATTERN_RE.findall(joined)) * 0.85

    if hu_score < 1.5 and en_score < 1.5:
        return None
    if hu_score > en_score * 1.15:
        return "hu"
    if en_score > hu_score * 1.15:
        return "en"
    if hu_score > en_score:
        return "hu"
    if en_score > hu_score:
        return "en"
    return None
