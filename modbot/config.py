"""Settings from environment variables (or a .env file next to the project)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


@dataclass
class Settings:
    bot_token: str
    bot_admin_ids: set[int] = field(default_factory=set)
    database_path: str = "data/modbot.sqlite3"
    model_path: str = "models/model.json"
    categories: tuple[str, ...] = ("spam", "rude")
    save_every: int = 20  # save the model after this many learned examples
    moderate_admins: bool = False  # score admins' own messages too (handy for a one-person test)

    emoji_ocr: bool = True
    ocr_model_path: str = str(Path(__file__).with_name("emoji_letters.pt"))
    ocr_threshold: float = .90

    @classmethod
    def from_env(cls, dotenv: str | Path = ".env") -> "Settings":
        env = Path(dotenv)
        if not env.is_absolute():
            env = Path(__file__).resolve().parents[1] / env
        _load_dotenv(env)

        def location(key: str, default: str) -> str:
            value = os.environ.get(key, default)
            if value == ":memory:":
                return value
            return str((env.parent / Path(value).expanduser()).resolve())

        token = os.environ.get("BOT_TOKEN", "")
        if not token:
            raise SystemExit("BOT_TOKEN is not set (see .env.example)")
        ids = {int(x) for x in os.environ.get("BOT_ADMIN_IDS", "").replace(" ", "").split(",") if x}
        cats = tuple(c for c in os.environ.get("CATEGORIES", "spam,rude").replace(" ", "").split(",") if c)
        threshold = float(os.environ.get("OCR_THRESHOLD", "0.90"))
        if not 0 <= threshold <= 1:
            raise ValueError("OCR_THRESHOLD must be between 0 and 1")
        return cls(
            emoji_ocr=os.environ.get("EMOJI_OCR", "1").strip().lower() in ("1","yes","true","on"),
            ocr_threshold=threshold,
            ocr_model_path=location("OCR_MODEL_PATH", str(Path(__file__).with_name("emoji_letters.pt"))),
            bot_token=token,
            bot_admin_ids=ids,
            database_path=location("DATABASE_PATH", "data/modbot.sqlite3"),
            model_path=location("MODEL_PATH", "models/model.json"),
            categories=cats,
            moderate_admins=os.environ.get("MODERATE_ADMINS", "0").strip().lower() in ("1", "true", "yes"),
        )
