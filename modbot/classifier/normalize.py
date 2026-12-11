"""Text normalisation and tokenisation for chat messages.

Goals: make obfuscated spam/rudeness collapse onto the same tokens
("ЗАРАБОТОК", "зaрабoток" with Latin letters, "заработоооок", "д.е.б.и.л"),
optionally reduce words to lemmas (pymorphy3), and turn volatile entities and
message style into meta tokens: <url>, <mention>, <num>, <phone>, <emoji>, <caps>.
"""

from __future__ import annotations

import re
from functools import lru_cache

from .deobfuscate import decode as _decode

URL_TOKEN = "<url>"
MENTION_TOKEN = "<mention>"
NUM_TOKEN = "<num>"
PHONE_TOKEN = "<phone>"
EMOJI_TOKEN = "<emoji>"
CAPS_TOKEN = "<caps>"
OBF_TOKEN = "<obf>"  # message written with look-alike symbols, see deobfuscate.py
TRANSLIT_TOKEN = "<translit>"  # Russian written in plain Latin, see translit.py
META_PREFIX = "<"

_URL_RE = re.compile(
    r"(?:https?://|www\.)\S+"
    r"|\b[\w-]+\.(?:ru|com|org|net|me|io|xyz|info|top|link|site|online|shop|pro|click|рф)\b(?:/\S*)?"
    r"|\b[a-z0-9-]+\.[a-z]{2,6}/\S+",  # any domain followed by a path, e.g. bit.ly/abc
    re.I,
)
_TME_RE = re.compile(r"\bt\.me/\S+", re.I)
_MENTION_RE = re.compile(r"@\w{3,}")
_PHONE_RE = re.compile(r"(?:\+7|\b8)[\s(-]*\d{3}[\s)-]*\d{3}[\s-]*\d{2}[\s-]*\d{2}\b")
_NUM_RE = re.compile(r"\d+(?:[.,]\d+)?")
_REPEAT_RE = re.compile(r"(\w)\1{2,}")
_TOKEN_RE = re.compile(r"<url>|<mention>|<num>|<phone>|<emoji>|\w+", re.U)
_EMOJI_RE = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F2FF\U0001F900-\U0001F9FF]+"
)
# letters split by separators: "д.е.б.и.л", "д-е-б-и-л", "д*е*б*и*л" (3+ letters) or "д е б и л" (5+ letters)
_SPLIT_SEP_RE = re.compile(r"(?<!\w)(?:[^\W\d_][.\-_*·]){2,}[^\W\d_](?!\w)")
_SPLIT_SPACE_RE = re.compile(r"(?<!\w)(?:[^\W\d_] ){4,}[^\W\d_](?!\w)")
# a masking star inside a word: "х*й", "б**ть" -> one token
_STAR_RE = re.compile(r"(?<=[^\W\d_])\*+(?=[^\W\d_])")

# Latin letters that look like Cyrillic ones; applied only inside words that
# already contain Cyrillic, so genuine English text is left alone.
_LAT2CYR = str.maketrans({
    "a": "а", "b": "в", "c": "с", "e": "е", "h": "н", "k": "к", "m": "м",
    "o": "о", "p": "р", "t": "т", "x": "х", "y": "у", "u": "и",
})
_CYR_RE = re.compile(r"[а-яё]")
_LAT_RE = re.compile(r"[a-z]")


def _fix_mixed_script(word: str) -> str:
    if _CYR_RE.search(word) and _LAT_RE.search(word):
        return word.translate(_LAT2CYR)
    return word


def _join(m: re.Match) -> str:
    return re.sub(r"[.\-_*· ]", "", m.group(0))


def is_caps(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    return len(letters) >= 10 and sum(c.isupper() for c in letters) / len(letters) > 0.6


def normalize(text: str) -> str:
    """Lower-case, unify letters, replace entities, collapse repeats and separators."""
    t = text.lower().replace("ё", "е")
    t = _TME_RE.sub(f" {URL_TOKEN} ", t)
    t = _URL_RE.sub(f" {URL_TOKEN} ", t)
    t = _MENTION_RE.sub(f" {MENTION_TOKEN} ", t)
    t = _PHONE_RE.sub(f" {PHONE_TOKEN} ", t)
    t = _EMOJI_RE.sub(f" {EMOJI_TOKEN} ", t)
    t = _SPLIT_SEP_RE.sub(_join, t)
    t = _SPLIT_SPACE_RE.sub(_join, t)
    t = _STAR_RE.sub("", t)
    t = " ".join(_fix_mixed_script(w) for w in t.split())
    t = _NUM_RE.sub(f" {NUM_TOKEN} ", t)
    t = _REPEAT_RE.sub(r"\1", t)
    return t


_morph = None


@lru_cache(maxsize=200_000)
def lemma(word: str) -> str:
    global _morph
    if len(word) < 3 or word.startswith(META_PREFIX) or not _CYR_RE.search(word):
        return word
    if _morph is None:
        try:
            import pymorphy3
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("lemmatize=True needs pymorphy3: pip install pymorphy3") from e
        _morph = pymorphy3.MorphAnalyzer()
    return _morph.parse(word)[0].normal_form.replace("ё", "е")


def tokenize(text: str, lemmatize: bool = False, deobfuscate: bool = True) -> list[str]:
    """Normalise and split into word tokens (punctuation dropped).

    Adds <caps> for shouting, <obf> for text masked with look-alike symbols
    (which is decoded first: "/7poBeguTe" -> "проведите") and <translit> for Russian
    written in Latin ("Zarabotok bez vlozhenii" -> "заработок без вложений").
    """
    obf = False
    kind = None
    if deobfuscate:
        decoded, kind = _decode(text)
        obf = kind is not None
        if obf:
            caps = is_caps(text) and is_caps(decoded)
            text = decoded
    tokens = [tok for tok in _TOKEN_RE.findall(normalize(text)) if tok != "_"]
    if lemmatize:
        tokens = [lemma(t) for t in tokens]
    if (caps if obf else is_caps(text)):
        tokens.append(CAPS_TOKEN)
    if obf:
        tokens.append(OBF_TOKEN if kind == "obf" else TRANSLIT_TOKEN)
    return tokens
