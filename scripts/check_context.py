"""Run a small diagnostic sample, not a quality estimate for the population."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modbot.classifier import NgramModel

if __name__ == "__main__":
    model = NgramModel.load(ROOT / "models/model.json")
    for text in ("умный дом", "ты самый умный я тебя люблю", "я тебя люблю",
                 "ты че самый умный", "я вам кишки выпущу уёбки", "я вам кишки выпущу"):
        result = model.predict(text).scores["rude"]
        print(f"{result.score:.0%} | {text} | " + ", ".join(r.ngram for r in result.top_reasons(5)))
