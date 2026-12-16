"""Interpretable incremental N-gram classifier.

Follows Kolonin & Arinicheva, "Interpretable Recognition of Cognitive
Distortions in Natural Language Texts" (arXiv:2511.05969):

* each category is a dictionary of N-grams with weights H_gd;
* H_gd is the FCR metric UF_gd / sum_d UF_gd (feature-to-category relevance),
  where UF_gd counts texts of category d containing N-gram g (once per text);
* a text is scanned from the longest N-grams to the shortest; matched tokens are
  masked so shorter N-grams inside a match are not counted again;
* the raw score C_d = sum n * H_gd over matches, normalised by token count l and
  optionally log-scaled: 1/2 * log10(1 + 100 * C_d / l), clipped to [0, 1].

Additions for moderation:

* incremental learning: ``learn()`` only increments counters, weights are
  derived on the fly, so there is no retraining;
* label weights (weak supervision from admin actions of different reliability);
* a joint ``global`` model plus per-chat counters blended by support for each N-gram;
* manual rules (fixed weight or block) set by the bot admin;
* explanations: every score carries the matched N-grams and their contributions;
* optional lemmatisation (pymorphy3) and character N-grams: a word that matched
  no word N-gram can still match by its best character N-gram (catches
  misspellings and obfuscation), shown as ``слово (~фрагмент)``;
* context tokens supplied by the bot (``first_msg``, ``new_member``) become
  spam features only. Directed abuse also uses a six-token local score.
"""

from __future__ import annotations

import json
import os
import tempfile
import math
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

from .normalize import META_PREFIX, tokenize
from .address import SUPPORT, WEAK_WORDS, directed, protected
import re


def restore_masks(text: str) -> str:
    """Only match complete, narrowly defined masked words."""
    text = re.sub(r"[\u200b\u2060\ufeff\u00ad]", "", text)
    for pattern, word in (
        (r"[хx](?:\s*[уy]\s*|[ *#•]+)й", "хуй"),
        (r"б\s*л(?:\s*я\s*|[*#•]+)[тд]\s*ь", "блядь"),
        (r"п(?:\s*и\s*|[*#•]+)з\s*д\s*[ае]", "пизда"),
        (r"н\s*а\s*[хx](?:\s*[уy]\s*|[*#•]+)й", "нахуй"),
    ):
        text = re.sub(r"(?<!\w)" + pattern + r"(?!\w)", word, text, flags=re.I)
    return text

OK = "ok"
# A partial label "not_<category>" says only "this is not <category>", nothing about the others:
# e.g. a spam dataset's "not spam" message may still be rude. It counts against <category> only.
NOT = "not_"
GLOBAL = "global"

Gram = tuple[str, ...]


@dataclass
class Match:
    ngram: str
    category: str
    contribution: float  # n * weight, before length normalisation
    weight: float
    source: str  # global | chat | global+chat | manual


@dataclass
class CategoryScore:
    category: str
    score: float  # 0..1
    matches: list[Match] = field(default_factory=list)

    def top_reasons(self, k: int = 3) -> list[Match]:
        return sorted(self.matches, key=lambda m: m.contribution, reverse=True)[:k]


@dataclass
class Prediction:
    scores: dict[str, CategoryScore]
    tokens: list[str]

    @property
    def top(self) -> CategoryScore | None:
        if not self.scores:
            return None
        return max(self.scores.values(), key=lambda s: s.score)

    def to_dict(self) -> dict:
        return {
            "scores": {c: round(s.score, 4) for c, s in self.scores.items()},
            "explanation": [asdict(m) for s in self.scores.values() for m in s.top_reasons(5)],
        }


class NgramModel:
    """Incremental, interpretable multi-category N-gram classifier."""

    def __init__(
        self,
        categories: Iterable[str] = ("spam", "rude"),
        max_n: int = 2,
        inclusion_threshold: float = 0.5,
        smoothing: float = 1.0,
        log_scale: bool = True,
        chat_prior: float = 50.0,
        lemmatize: bool = False,
        char_n: int = 0,
        char_weight: float = 0.5,
        meta_weight: float = 0.5,
        deobfuscate: bool = True,
        char_max_known: float = 20.0,
        min_count: float = 0.0,
        global_smoothing: float | None = None,
        category_inclusion: dict[str, float] | None = None,
    ) -> None:
        self.categories: list[str] = [c for c in categories if c != OK and not c.startswith(NOT)]
        self.max_n = max_n
        self.inclusion_threshold = inclusion_threshold
        # per-category IT, e.g. {"spam": 0.7}: in balanced spam data even "в" or "за" lean to spam
        self.category_inclusion: dict[str, float] = dict(category_inclusion or {})
        self.smoothing = smoothing
        self.log_scale = log_scale
        self.chat_prior = chat_prior
        self.lemmatize = lemmatize
        self.char_n = char_n  # 0 = character N-grams off
        self.char_weight = char_weight
        self.deobfuscate = deobfuscate
        # character N-grams stand in only for rare words: a word seen this many times or more is
        # judged by its own counts ("европа" is not rude even though "опа$" usually ends "жопа")
        self.char_max_known = char_max_known
        # The joint (global) model is built from noisy public data, so it may ask for more support
        # than a chat's own counters, which hold few but explicit admin decisions:
        # min_count - a global N-gram seen fewer times than this (all classes together) is ignored;
        # global_smoothing - the smoothing term for global weights (None = same as ``smoothing``).
        self.min_count = min_count
        self.global_smoothing = global_smoothing
        self.meta_weight = meta_weight  # <url>, "<num> <num>", ... alone count this much: weak evidence
        # scope -> gram -> category -> weighted unique frequency (UF)
        self.counts: dict[str, dict[Gram, dict[str, float]]] = defaultdict(dict)
        # scope -> total label weight learned in that scope
        self.experience: dict[str, float] = defaultdict(float)
        # (gram, category) -> fixed weight, or None when blocked
        self.manual: dict[tuple[Gram, str], float | None] = {}

    # ------------------------------------------------------------------ learning
    def add_category(self, name: str) -> None:
        if name != OK and not name.startswith(NOT) and name not in self.categories:
            self.categories.append(name)

    def tokens(self, text: str, context: Iterable[str] = ()) -> list[str]:
        return tokenize(restore_masks(text), self.lemmatize, self.deobfuscate) + [f"<{c}>" for c in context]

    def char_grams(self, token: str) -> list[Gram]:
        if not self.char_n or token.startswith(META_PREFIX) or len(token) < self.char_n - 1:
            return []
        s = f"^{token}$"
        return [("~" + s[i : i + self.char_n],) for i in range(len(s) - self.char_n + 1)]

    def ngrams(self, tokens: list[str]) -> set[Gram]:
        grams: set[Gram] = set()
        for n in range(1, self.max_n + 1):
            for i in range(len(tokens) - n + 1):
                grams.add(tuple(tokens[i : i + n]))
        for tok in tokens:
            grams.update(self.char_grams(tok))
        return grams

    def learn(
        self,
        text: str,
        label: str,
        weight: float = 1.0,
        chat_id: int | str | None = None,
        trust: float = 1.0,
        share: bool = True,
        context: Iterable[str] = (),
    ) -> None:
        """Add one (weakly) labelled example.

        ``weight`` is the reliability of the signal (e.g. 1.0 for an explicit
        admin decision, 0.3 for an observed ban). ``trust`` scales the
        contribution of this chat to the joint model; ``share=False`` keeps the
        example in the chat's own counters only.
        """
        if not math.isfinite(weight) or not math.isfinite(trust) or not math.isfinite(weight * trust):
            raise ValueError("Non-finite feedback weight or trust")
        if weight <= 0:
            return
        self.add_category(label)
        grams = self.ngrams(self.tokens(text, () if label in ("rude", "not_rude") else context))
        if not grams:
            return
        scopes: list[tuple[str, float]] = []
        if share and trust > 0:
            scopes.append((GLOBAL, weight * trust))
        if chat_id is not None:
            scopes.append((str(chat_id), weight))
        for scope, w in scopes:
            table = self.counts[scope]
            for g in grams:
                cell = table.setdefault(g, {})
                cell[label] = cell.get(label, 0.0) + w
            self.experience[scope] += w

    # ------------------------------------------------------------------ weights
    def it(self, category: str) -> float:
        return self.category_inclusion.get(category, self.inclusion_threshold)

    @staticmethod
    def _support(cell: dict[str, float], category: str) -> float:
        return sum(v for label, v in cell.items() if not label.startswith(NOT) or label == NOT + category)

    def _fcr(self, scope: str, gram: Gram, category: str, cut: bool = True) -> float | None:
        cell = self.counts.get(scope, {}).get(gram)
        if not cell:
            return None
        total = self._support(cell, category)
        if total <= 0:  # only partial labels for unrelated categories
            return None
        smoothing = self.smoothing
        if scope == GLOBAL:
            if total < self.min_count:
                return None
            if self.global_smoothing is not None:
                smoothing = self.global_smoothing
        w = cell.get(category, 0.0) / (total + smoothing)
        return w if not cut or w >= self.it(category) else 0.0

    def weight(self, gram: Gram, category: str, chat_id: int | str | None = None) -> tuple[float, str]:
        key = (gram, category)
        if key in self.manual:
            v = self.manual[key]
            return (0.0, "blocked") if v is None else (v, "manual")
        wg = self._fcr(GLOBAL, gram, category)
        wl = self._fcr(str(chat_id), gram, category, cut=False) if chat_id is not None else None
        if wl is None:
            return (wg or 0.0, "global")
        # A chat's own counters hold explicit admin decisions, so they use the base IT, not the stricter
        # per-category one that filters noise out of the joint model.
        # One chat label is weak supervision for every fragment of a sentence.
        # Preserve existing global evidence, and keep negative feedback active.
        if category == "rude" and wl > 0 and not wg:
            local = self.counts[str(chat_id)][gram]
            if local.get(category, 0) < 2:
                return 0.0, "chat"
        if wg is None:  # the joint model has no (or too little) data on it: the chat's own decisions rule
            return (wl if wl >= self.inclusion_threshold else 0.0), "chat"
        # Do not turn a locally confirmed feature off just because its global
        # count reached min_count before it overcame global smoothing.
        global_cell = self.counts[GLOBAL][gram]
        if wl >= self.inclusion_threshold and global_cell.get(category, 0) >= (
            self.it(category) * self._support(global_cell, category)
        ) and wl >= wg:
            return wl, "chat"
        # Unrelated feedback must not change the blend for this feature.
        k = self._support(self.counts[str(chat_id)][gram], category)
        alpha = k / (k + self.chat_prior)
        w = (1 - alpha) * wg + alpha * wl
        if w < self.inclusion_threshold:  # the blend must also pass IT
            w = 0.0
        return w, ("chat" if alpha >= 0.5 else "global+chat")

    # ------------------------------------------------------------------ scoring
    def _score_category(self, tokens: list[str], category: str, chat_id) -> CategoryScore:
        length = len(tokens)
        if length == 0:
            return CategoryScore(category, 0.0)
        masked = [False] * length
        excluded = protected(tokens) if category == "rude" else set()
        raw = 0.0
        addressed = 0.0
        matches: list[Match] = []
        for n in range(min(self.max_n, length), 0, -1):
            for i in range(length - n + 1):
                if any(masked[i : i + n]):
                    continue
                gram = tuple(tokens[i : i + n])
                w, source = self.weight(gram, category, chat_id)
                if category == "rude" and source != "manual" and (
                    all(word in WEAK_WORDS for word in gram)
                    or any(j in excluded for j in range(i, i+n))
                ):
                    continue
                # Targeted training applies only inside a direct address.
                # Explicit rules and negative examples still take precedence.
                direct = (category == "rude" and n == 1 and gram[0] in SUPPORT
                          and directed(tokens, i) and (gram, category) not in self.manual)
                if direct and not w:
                    global_cell = self.counts.get(GLOBAL, {}).get(gram, {})
                    local = self.counts.get(str(chat_id), {}).get(gram, {}) if chat_id is not None else {}
                    hits = SUPPORT[gram[0]]
                    total = self._support(global_cell, category) + self._support(local, category)
                    smooth = self.global_smoothing if self.global_smoothing is not None else self.smoothing
                    positives = hits + global_cell.get(category, 0) + local.get(category, 0)
                    estimate = positives / (hits + total + smooth)
                    if estimate >= self.it(category) and hits + total >= self.min_count:
                        w, source = estimate, "обращение"
                # A global adjective alone is weak evidence. Keep explicit
                # local/manual decisions and more specific contextual matches.
                if (category == "rude" and source == "global" and gram == ("умный",)):
                    continue
                if w <= 0:
                    continue
                for j in range(i, i + n):
                    masked[j] = True
                c = n * w * (self.meta_weight if all(t.startswith(META_PREFIX) for t in gram) else 1.0)
                raw += c
                if direct or (category == "rude" and n == 2 and gram[0] in ("ты", "вы")
                              and gram[1] in SUPPORT):
                    addressed = max(addressed, c)
                matches.append(Match(" ".join(gram), category, c, w, source))
        if self.char_n:
            for i, tok in enumerate(tokens):
                # A manual unigram decision also disables character fallback.
                if ((tok,), category) in self.manual:
                    continue
                if i in excluded or masked[i] or self._seen(tok, chat_id) >= self.char_max_known:
                    continue
                if category == "rude" and (tok == "умный" or tok in WEAK_WORDS):
                    continue
                best = (0.0, "", "global")
                for cg in self.char_grams(tok):
                    w, source = self.weight(cg, category, chat_id)
                    if w > best[0]:
                        best = (w, cg[0][1:], source)
                if best[0] > 0:
                    masked[i] = True
                    c = self.char_weight * best[0]
                    raw += c
                    matches.append(Match(f"{tok} (~{best[1]})", category, c, best[0], best[2]))
        # Only a recognised direct insult can set a local floor. Unrelated
        # words and character fragments never inherit the shorter denominator.
        ratio = max(raw / length, addressed / 6)
        score = 0.5 * math.log10(1 + 100 * ratio) if self.log_scale else ratio
        return CategoryScore(category, min(1.0, score), matches)

    def _known(self, token: str, chat_id) -> bool:
        g = (token,)
        return g in self.counts.get(GLOBAL, {}) or (chat_id is not None and g in self.counts.get(str(chat_id), {}))

    def _seen(self, token: str, chat_id) -> float:
        g = (token,)
        n = sum(self.counts.get(GLOBAL, {}).get(g, {}).values())
        if chat_id is not None:
            n += sum(self.counts.get(str(chat_id), {}).get(g, {}).values())
        return n

    def predict(self, text: str, chat_id: int | str | None = None, context: Iterable[str] = ()) -> Prediction:
        words = self.tokens(text)
        tokens = words + [f"<{c}>" for c in context]
        scores = {c: self._score_category(tokens if c == "spam" else words, c, chat_id)
                  for c in self.categories}
        return Prediction(scores, tokens)

    # ------------------------------------------------------------------ inspection / amendment
    def set_weight(self, ngram: str, category: str, weight: float) -> None:
        if not 0 <= weight <= 1:
            raise ValueError("Weight must be in [0, 1]")
        self.manual[(self._key(ngram), category)] = weight

    def _key(self, ngram: str) -> Gram:
        ngram = ngram.strip()
        if ngram.startswith("~") and len(ngram.split()) == 1:
            return (ngram,)
        parts = ngram.split()
        if parts and all(t in {"<url>", "<num>", "<emoji>", "<mention>", "<phone>", "<caps>",
                               "<obf>", "<translit>", "<first_msg>", "<new_member>"} for t in parts):
            gram = tuple(parts)
        else:
            gram = tuple(self.tokens(ngram))
        if not 1 <= len(gram) <= self.max_n:
            raise ValueError("Invalid N-gram length")
        return gram

    def block(self, ngram: str, category: str) -> None:
        self.manual[(self._key(ngram), category)] = None

    def unblock(self, ngram: str, category: str) -> None:
        self.manual.pop((self._key(ngram), category), None)

    def patterns(
        self, category: str, scope: str = GLOBAL, limit: int = 20, contains: str | None = None
    ) -> list[dict]:
        """Top N-grams of a category with weights and raw counts, for the bot admin."""
        needle = " ".join(self.tokens(contains)) if contains else None
        rows = []
        for gram, cell in self.counts.get(scope, {}).items():
            text = " ".join(gram)
            if needle and needle not in text:
                continue
            if (gram, category) in self.manual:
                continue
            w = self._fcr(scope, gram, category) or 0.0
            if w > 0:
                rows.append({"ngram": text, "weight": round(w, 4), "counts": dict(cell)})
        for (gram, cat), v in self.manual.items():
            if cat == category and (not needle or needle in " ".join(gram)):
                rows.append({"ngram": " ".join(gram), "weight": v, "counts": "manual"})
        rows.sort(key=lambda r: (r["weight"] is not None, r["weight"] or 0), reverse=True)
        return rows[:limit]

    # ------------------------------------------------------------------ persistence
    def params(self) -> dict:
        return {
            "categories": self.categories,
            "max_n": self.max_n,
            "inclusion_threshold": self.inclusion_threshold,
            "category_inclusion": self.category_inclusion,
            "smoothing": self.smoothing,
            "log_scale": self.log_scale,
            "chat_prior": self.chat_prior,
            "lemmatize": self.lemmatize,
            "char_n": self.char_n,
            "char_weight": self.char_weight,
            "meta_weight": self.meta_weight,
            "deobfuscate": self.deobfuscate,
            "char_max_known": self.char_max_known,
            "min_count": self.min_count,
            "global_smoothing": self.global_smoothing,
        }

    def to_dict(self) -> dict:
        return {
            "params": self.params(),
            "feedback_cursor": getattr(self, "feedback_cursor", {}),
            "counts": {
                scope: {" ".join(g): cell for g, cell in table.items()} for scope, table in self.counts.items()
            },
            "experience": dict(self.experience),
            "manual": [[" ".join(g), c, v] for (g, c), v in self.manual.items()],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "NgramModel":
        m = cls(**data["params"])
        m.feedback_cursor = data.get("feedback_cursor", {})
        for scope, table in data["counts"].items():
            m.counts[scope] = {tuple(k.split(" ")): dict(v) for k, v in table.items()}
        m.experience.update(data.get("experience", {}))
        for g, c, v in data.get("manual", []):
            m.manual[(tuple(g.split(" ")), c)] = v
        return m

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=target.parent, prefix=target.name + ".", delete=False
        )
        try:
            with temporary:
                json.dump(self.to_dict(), temporary, ensure_ascii=False)
                temporary.flush()
                os.fsync(temporary.fileno())
            os.replace(temporary.name, target)
        finally:
            Path(temporary.name).unlink(missing_ok=True)

    @classmethod
    def load(cls, path: str | Path) -> "NgramModel":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def export_dictionaries(self, directory: str | Path, scope: str = GLOBAL) -> list[Path]:
        """Write one ``<category>.txt`` per category: ``ngram<TAB>weight``, like pygents dictionaries."""
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        files = []
        for cat in self.categories:
            rows = self.patterns(cat, scope=scope, limit=10**9)
            p = out / f"{cat}.txt"
            p.write_text(
                "".join(f"{r['ngram']}\t{r['weight']}\n" for r in rows if r["weight"] is not None),
                encoding="utf-8",
            )
            files.append(p)
        return files
