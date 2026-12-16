"""Small synthetic training set with annotated targets, independent of chat counts."""
from collections import Counter

# Only annotate the noun in a direct address. Do not label shared words or
# character fragments as insults. These four frames are synthetic priors.
NOUNS = ("бездарь", "тупица", "ничтожество", "болван", "кретин", "придурок",
         "дебил", "идиот", "мудак", "урод", "имбецил", "еблан")
FRAMES = ("ты {}", "вы {}", "ты просто {}", "вы просто {}")
EXAMPLES = [(frame.format(word), word) for frame in FRAMES for word in NOUNS]
NEGATIVES = ("вы не бездарь", "ты не идиот", "ты сказал бездарь", "вы пишете о науке",
             "ты не болван", "вы просто молодец", "вы цитируете слово идиот")


def directed(tokens, index):
    if not index:
        return False
    if tokens[index-1] in ("ты", "вы"):
        return True
    if index >= 2 and tokens[index-2] in ("ты", "вы") and tokens[index-1] in ("просто", "и"):
        return True
    # Coordinated insults. Do not transfer the signal across arbitrary words.
    return (index >= 3 and tokens[index-3] in ("ты", "вы")
            and tokens[index-2] in NOUNS and tokens[index-1] == "и")


def train():
    hits = Counter()
    for text, target in EXAMPLES:
        words = text.split()
        if directed(words, words.index(target)):
            hits[target] += 1
    return hits


SUPPORT = train()


def protected(tokens):
    """Indices of explicitly negated nouns and marked mentions, not entire messages."""
    result = set()
    for i, token in enumerate(tokens):
        if token not in NOUNS or not i:
            continue
        if i >= 2 and tokens[i-1] == "не" and tokens[i-2] in ("я", "ты", "он", "она", "вы"):
            result.add(i)
        if tokens[i-1] in ("слово", "термин", "цитата"):
            result.add(i)
            if i >= 2 and tokens[i-2] in ("цитировать", "цитируете"):
                result.add(i-2)
        if i >= 2 and tokens[i-1] in ("ты", "вы") and tokens[i-2] in (
                "сказать", "сказал", "написать", "написал", "цитата"):
            result.add(i)
    return result


WEAK_WORDS = frozenset(("я", "ты", "вы", "он", "она", "не", "просто", "и", "сказать", "сказал"))
