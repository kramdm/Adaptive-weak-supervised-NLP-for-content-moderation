"""Undo "translit/leet" masking of Russian text with look-alike symbols.

Spammers write Russian with Latin letters, digits and symbol combinations that
look like Cyrillic: "/7poBeguTe" = "проведите", "}|{u3Hb" = "жизнь",
"TaJlaHT" = "талант", "4acTb" = "часть", "-)To" = "это", "cBol-0" = "свою".
Plain Latin→Cyrillic replacement is not enough: case matters (B = в, b = ь),
and some letters are drawn with several symbols (}|{ = ж, bl = ы, l-0 = ю).

The decision is made per message, so ordinary English words, model names
("iPhone") and numbers ("10к", "2-й") are left alone unless the message as a
whole looks masked. A masked message also gets the meta token <obf>, which the
model learns as its own spam signal and shows in explanations.
"""

from __future__ import annotations

import re

# multi-symbol sequences, matched case-insensitively, longest first
_MULTI = {
    "}|{": "ж", ">|<": "ж", "}i{": "ж", "}l{": "ж", "]|[": "ж", "|-|": "н", "|\\/|": "м",
    "l-0": "ю", "i-0": "ю", "|-0": "ю", "l-o": "ю", "|-o": "ю",
    "/7": "п", "/|": "л", "jl": "л", "ji": "л",
    "bl": "ы", "b|": "ы", "-)": "э", "3)": "э",
    "u'": "й", "u`": "й", "u’": "й", "u´": "й",
}
# single symbols, case-sensitive where the case changes the letter
_SINGLE = {
    "A": "а", "a": "а", "B": "в", "b": "ь", "C": "с", "c": "с", "E": "е", "e": "е",
    "H": "н", "h": "н", "K": "к", "k": "к", "M": "м", "m": "м", "O": "о", "o": "о",
    "P": "р", "p": "р", "T": "т", "t": "т", "X": "х", "x": "х", "Y": "у", "y": "у",
    "U": "и", "u": "и", "N": "п", "n": "п", "g": "д", "D": "д", "d": "д", "r": "г",
    "W": "ш", "w": "ш", "Z": "з", "z": "з", "S": "с", "s": "с", "V": "в", "v": "в",
    "F": "ф", "f": "ф", "I": "и", "i": "и", "L": "л", "l": "л",
    "3": "з", "4": "ч", "6": "б", "9": "я", "0": "о",
}
_MULTI_KEYS = sorted(_MULTI, key=len, reverse=True)
_STRONG = ("}|{", ">|<", "}i{", "/7", "l-0", "|-0", "-)", "u'", "u`", "u’", "jl")

_CYR = re.compile(r"[а-яёА-ЯЁ]")
_LAT = re.compile(r"[A-Za-z]")
_SANDWICH_DIGIT = re.compile(r"[A-Za-zА-Яа-яЁё][0-9]+[A-Za-zА-Яа-яЁё]")
_CAMEL = re.compile(r"[a-zа-яё][A-ZА-ЯЁ]")
_PROTECTED = re.compile(r"://|www\.|@|t\.me/|^#|\w\.[a-z]{2,6}(?:/|$)", re.I)  # links, handles, tags, domains


def _suspicious(word: str, camel_counts: bool) -> bool:
    w = word.lower()
    if any(m in w for m in _STRONG):
        return True
    if _CYR.search(word) and _LAT.search(word):
        return True
    if _SANDWICH_DIGIT.search(word):
        return True
    # "cTpuM", "yBugeTb": case flips inside a Latin word. Brand names like iPhone / YouTube do
    # this too, so it only counts when the message has no ordinary Cyrillic words.
    return camel_counts and bool(_CAMEL.search(word)) and len(word) >= 4


def is_obfuscated(text: str) -> bool:
    words = [w for w in text.split() if any(c.isalnum() for c in w) and not _PROTECTED.search(w)]
    if not words:
        return False
    lowered = text.lower()
    if any(m in lowered for m in ("}|{", ">|<", "/7", "l-0", "|-0", "jl")):
        return True
    clean_cyr = any(_CYR.search(w) and not _LAT.search(w) and sum(c.isalpha() for c in w) >= 3 for w in words)
    sus = sum(_suspicious(w, camel_counts=not clean_cyr) for w in words)
    return sus >= 2 and sus / len(words) >= 0.3


def deobfuscate_word(word: str) -> str:
    if _PROTECTED.search(word):
        return word
    out = []
    i = 0
    low = word.lower()
    while i < len(word):
        for k in _MULTI_KEYS:
            if low.startswith(k, i):
                out.append(_MULTI[k])
                i += len(k)
                break
        else:
            ch = word[i]
            out.append(_SINGLE.get(ch, ch))
            i += 1
    return "".join(out)


def deobfuscate(text: str) -> tuple[str, bool]:
    """Return (text with masked words decoded, whether the message looked masked)."""
    if not is_obfuscated(text):
        return text, False
    words = []
    for w in text.split():
        has_letter = any(c.isalpha() for c in w) or any(m in w for m in ("}|{", ">|<", "|-|"))
        if (has_letter or w.strip(".,!?") == "9") and (_LAT.search(w) or re.search(r"[0-9}|{/\\\-)'`’]", w)):
            w = deobfuscate_word(w)  # numbers, prices and phone numbers are left as they are
        words.append(w)
    return " ".join(words), True


def decode(text: str) -> tuple[str, str | None]:
    """Decode masked or transliterated Russian.

    Returns (text, kind): kind is "obf" for look-alike symbols, "translit" for plain Latin
    transliteration ("Zarabotok bez vlozhenii"), None when the text is left as it is.
    """
    decoded, obf = deobfuscate(text)
    if obf:
        return decoded, "obf"
    from .translit import detranslit

    decoded, tr = detranslit(text)
    return (decoded, "translit") if tr else (text, None)
