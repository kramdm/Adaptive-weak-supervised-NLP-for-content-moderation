"""Keep recent explanations without storing clean message bodies in SQLite."""
from collections import OrderedDict
from hashlib import sha256
import time


class RecentScores:
    def __init__(self):
        self.items = OrderedDict()

    def remember(self, key, text, context, explanation):
        self.items.pop(key, None)
        self.items[key] = (time.monotonic(), sha256(text.encode()).digest(), context, explanation)
        while len(self.items) > 512:
            self.items.popitem(last=False)

    def get(self, key, text):
        entry = self.items.get(key)
        if entry and time.monotonic() - entry[0] < 3600 and entry[1] == sha256(text.encode()).digest():
            return entry[2:]
        return None

    def context(self, key):
        entry = self.items.get(key)
        if entry and time.monotonic() - entry[0] < 3600:
            return entry[2]
        return ()
