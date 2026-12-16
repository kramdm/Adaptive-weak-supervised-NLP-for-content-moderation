"""Russian written in plain Latin transliteration: "Zarabotok bez vlozhenii" -> "заработок без вложений".

Unlike look-alike masking (deobfuscate.py), translit is phonetic: zh = ж, kh = х, shch = щ,
ya = я, ii at the end = ий. Many spellings are ambiguous (y = ы or й, ts = ц or тс, e = е or э),
so each word gets a few candidate spellings and the one that pymorphy3 knows as a Russian word wins.

The decision is per message and only for messages without Cyrillic letters. The message counts as
Russian translit when most of its words turn into known Russian words and it does not read as English
(common English words such as "the", "and", "you" make it English). English text is left untouched.
"""

from __future__ import annotations

import itertools
import re
from functools import lru_cache

# tried longest first; a list means "ambiguous, try each"
_RULES: dict[str, list[str]] = {
    "shch": ["щ"], "sch": ["щ", "сч"], "zh": ["ж"], "kh": ["х"], "ch": ["ч"], "sh": ["ш"],
    "tch": ["ч"], "ts": ["ц", "тс"], "tz": ["ц"], "cz": ["ч"],
    "ya": ["я", "ыа"], "ja": ["я"], "ia": ["ия", "я"], "yu": ["ю", "ыу"], "ju": ["ю"], "iu": ["ию", "ю"],
    "yo": ["ё", "йо"], "jo": ["ё", "йо"], "ye": ["е", "ые"], "je": ["е"],
    "iy": ["ий", "ый"], "yi": ["ый", "ий"], "ij": ["ий"], "yj": ["ый"], "ii": ["ий", "ии"],
    "a": ["а"], "b": ["б"], "c": ["ц", "к", "с"], "d": ["д"], "e": ["е", "э"], "f": ["ф"], "g": ["г"],
    "h": ["х"], "i": ["и", "й"], "j": ["й"], "k": ["к"], "l": ["л"], "m": ["м"], "n": ["н"], "o": ["о"],
    "p": ["п"], "q": ["к"], "r": ["р"], "s": ["с"], "t": ["т"], "u": ["у"], "v": ["в"], "w": ["в", "ш"],
    "x": ["кс", "х"], "y": ["ы", "й", "у"], "z": ["з"], "'": ["ь"], "`": ["ь"], "’": ["ь"],
}
_KEYS = sorted(_RULES, key=len, reverse=True)
_MAX_CANDIDATES = 64

_CYR = re.compile(r"[а-яёА-ЯЁ]")
_WORD = re.compile(r"[A-Za-z'’`]+")
_CAMEL = re.compile(r"[a-z][A-Z]")
_PROTECTED = re.compile(r"://|www\.|@|t\.me/|^#|\w\.[a-z]{2,6}(?:/|$)", re.I)

# Frequent English words: a message with several of them is English, whatever pymorphy says.
_EN = set(
    "the a an and or but of to in on at for with from by is are was were be been am it this that these those "
    "you your we our they their he she his her i me my not no yes do does did have has had will would can "
    "could should what which who how why when where there here all any some more most just only also very "
    "get got make free money work job home now new best click link here please thanks hi hello ok".split()
)
# Short words that are Russian in translit but would never pass the dictionary test on their own.
_RU_SHORT = {"v", "s", "k", "u", "o", "i", "a", "ne", "na", "za", "po", "do", "ot", "iz", "ty", "ya", "my", "vy",
             "on", "ona", "oni", "kak", "chto", "eto", "bez", "pri", "dlya", "vse", "uzhe", "esche", "eshche"}


# frequent words whose first dictionary hit is the wrong one ("ден" is a unit of weight)
_OVERRIDE = {"den": "день", "dnei": "дней", "dney": "дней", "ves": "весь", "mat": "мать"}


@lru_cache(maxsize=1)
def _morph():
    try:
        import pymorphy3
    except ImportError:  # pragma: no cover - translit detection needs the dictionary
        return None
    return pymorphy3.MorphAnalyzer()


@lru_cache(maxsize=20000)
def _candidates(word: str) -> tuple[str, ...]:
    """All spellings of a lower-case Latin word, the most likely first."""
    parts: list[list[str]] = []
    i = 0
    while i < len(word):
        for k in _KEYS:
            if word.startswith(k, i):
                opts = _RULES[k]
                parts.append(opts)
                i += len(k)
                break
        else:
            parts.append([word[i]])
            i += 1
    out = []
    for combo in itertools.product(*parts):
        out.append("".join(combo))
        if len(out) >= _MAX_CANDIDATES:
            break
    return tuple(out)


# Some colloquial forms are absent from pymorphy3. These are spelling
# candidates only. The classifier still decides whether to flag the text.
_EXTRA_RU = frozenset("""
    ебал ебала ебало ебали ебать ебёт ебет ебут ебёшь ебешь
    ебаный ебаная ебаные ебанутый ебанутая еблан ебланы
    долбоеб долбоёб долбоебы долбоёбы уебок уёбок уебки уёбки
    заебал заебала заебали заебать выебал выебали выебать
""".split())


def _known(word: str) -> bool:
    m = _morph()
    return word in _EXTRA_RU or bool(m and m.word_is_known(word))


@lru_cache(maxsize=20000)
def translit_word(word: str) -> tuple[str, bool]:
    """(Cyrillic spelling, whether it is a known Russian word)."""
    low = word.lower()
    if low in _OVERRIDE:
        return _match_case(word, _OVERRIDE[low]), True
    cands = _candidates(low)
    for c in cands:
        if _known(c):
            return _match_case(word, c), True
    for c in cands:  # the soft sign is often dropped: "den" = "день", "daesh" = "даешь"
        if c[-1] not in "аеёиоуыэюяйь" and _known(c + "ь"):
            return _match_case(word, c + "ь"), True
    return _match_case(word, cands[0]), False


def _match_case(src: str, dst: str) -> str:
    if src.isupper() and len(src) > 1:
        return dst.upper()
    if src[:1].isupper():
        return dst[:1].upper() + dst[1:]
    return dst


def is_translit(text: str) -> bool:
    if _CYR.search(text) or _morph() is None:
        return False
    words = [w for w in text.split() if not _PROTECTED.search(w)]
    latin = [m.group(0) for w in words for m in [_WORD.search(w)] if m]
    if len(latin) < 2:
        return False
    # "iPhone", "YouTube": a capital inside a word marks a brand or an English name
    english = sum(w.lower() in _EN or bool(_CAMEL.search(w)) for w in latin)
    if english / len(latin) >= 0.2:
        return False
    long_words = [w.lower() for w in latin if len(w) >= 3 and w.lower() not in _RU_SHORT]
    known = sum(translit_word(w)[1] for w in long_words)
    # at least two dictionary words of 4+ letters, so "Pro Max" alone is not Russian
    strong = sum(translit_word(w)[1] for w in long_words if len(w) >= 4)
    return bool(long_words) and strong >= min(2, len(long_words)) and known / len(long_words) >= 0.6


def detranslit(text: str) -> tuple[str, bool]:
    """Return (text converted to Cyrillic, whether it was Russian translit)."""
    if _CYR.search(text):
        if not re.search(r"[a-zA-Z]{4}", text):
            return text, False
        # In mixed messages convert only unambiguous, standalone additions.
        # Keep English fragments, URLs, Telegram handles and identifiers intact.
        def mixed(match):
            chunk = match.group()
            if _PROTECTED.search(chunk):
                return chunk
            def replace(part):
                word = part.group()
                if _CAMEL.search(word):
                    return word
                candidate, known = translit_word(word)
                return candidate if known and candidate.lower() in _EXTRA_RU else word
            return re.sub(r"(?<![\w.])[A-Za-z]{4,16}(?!\w|\.\w)", replace, chunk)
        result = re.sub(r"\S+", mixed, text)
        return result, result != text
    if not is_translit(text):
        return text, False
    out = []
    for w in text.split():
        if _PROTECTED.search(w):
            out.append(w)
        else:
            out.append(_WORD.sub(lambda m: translit_word(m.group(0))[0], w))
    return " ".join(out), True


# Cyrillic -> Latin, for generating test and training data; several common spellings per letter
_TO_LATIN = {
    "а": ["a"], "б": ["b"], "в": ["v"], "г": ["g"], "д": ["d"], "е": ["e"], "ё": ["e", "yo"], "ж": ["zh"],
    "з": ["z"], "и": ["i"], "й": ["i", "y", "j"], "к": ["k"], "л": ["l"], "м": ["m"], "н": ["n"], "о": ["o"],
    "п": ["p"], "р": ["r"], "с": ["s"], "т": ["t"], "у": ["u"], "ф": ["f"], "х": ["kh", "h"], "ц": ["ts", "c"],
    "ч": ["ch"], "ш": ["sh"], "щ": ["shch", "sch"], "ъ": [""], "ы": ["y"], "ь": ["", "'"], "э": ["e"],
    "ю": ["yu", "ju"], "я": ["ya", "ja"],
}


def to_translit(text: str, rng=None) -> str:
    """Write Russian text in Latin letters, the way people do without a Cyrillic keyboard."""
    out = []
    for ch in text:
        opts = _TO_LATIN.get(ch.lower())
        if opts is None:
            out.append(ch)
            continue
        lat = opts[0] if rng is None else rng.choice(opts)
        out.append(lat.capitalize() if ch.isupper() and lat else lat)
    return "".join(out)
