"""SQLite storage for development and the pilot.

Mirrors the tables of ``db/schema.sql`` (PostgreSQL) that the bot needs in
stage 2, plus ``alerts`` / ``alert_deliveries`` to track alert messages.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

from .policy import Action, CategorySettings

# Default alert thresholds per category. Spam is 0.7: on the synthetic tests a lone link or
# a message about work scored 0.6-0.7 too often (see scripts/spam_report.py).
DEFAULT_ALERT = {"spam": 0.7, "rude": 0.5}

SCHEMA = """
CREATE TABLE IF NOT EXISTS alert_ocr (
    alert_id INTEGER PRIMARY KEY, recognized TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS emoji_ocr_cache (
    emoji_id TEXT PRIMARY KEY, version TEXT NOT NULL, glyph TEXT NOT NULL, expires INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS chats (
    chat_id INTEGER PRIMARY KEY, title TEXT, username TEXT, admin_chat_id INTEGER,
    share_to_global INTEGER NOT NULL DEFAULT 1, trust REAL NOT NULL DEFAULT 1.0,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS chat_settings (
    chat_id INTEGER NOT NULL, category TEXT NOT NULL,
    alert_threshold REAL NOT NULL, auto_threshold REAL, auto_action TEXT NOT NULL,
    PRIMARY KEY (chat_id, category)
);
CREATE TABLE IF NOT EXISTS users (user_id INTEGER PRIMARY KEY, started_bot INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id INTEGER NOT NULL, message_id INTEGER NOT NULL,
    user_id INTEGER, user_name TEXT, text TEXT, context TEXT NOT NULL DEFAULT '', sent_at REAL NOT NULL,
    UNIQUE (chat_id, message_id)
);
CREATE TABLE IF NOT EXISTS members (
    chat_id INTEGER NOT NULL, user_id INTEGER NOT NULL, joined_at REAL,
    messages INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (chat_id, user_id)
);
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT, message_ref INTEGER NOT NULL,
    scores TEXT NOT NULL, explanation TEXT NOT NULL, bot_action TEXT NOT NULL, created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT, message_ref INTEGER NOT NULL, category TEXT,
    score REAL, bot_action TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'open',
    resolved_by INTEGER, created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS alert_deliveries (
    alert_id INTEGER NOT NULL, to_chat_id INTEGER NOT NULL, to_message_id INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT, message_ref INTEGER, chat_id INTEGER NOT NULL,
    admin_id INTEGER, signal TEXT NOT NULL, label TEXT NOT NULL, weight REAL NOT NULL, created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS training_events (
    feedback_id INTEGER PRIMARY KEY, example TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS training_source (
    singleton INTEGER PRIMARY KEY CHECK (singleton=1), source_id TEXT NOT NULL
);
INSERT OR IGNORE INTO training_source VALUES (1, lower(hex(randomblob(16))));
CREATE TABLE IF NOT EXISTS completed_steps (
    alert_id INTEGER NOT NULL, step TEXT NOT NULL, PRIMARY KEY(alert_id, step)
);
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT, actor_id INTEGER, chat_id INTEGER,
    action TEXT NOT NULL, details TEXT, created_at REAL NOT NULL
);
"""


class Storage:
    def __init__(self, path: str | Path = ":memory:") -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        cols = {r[1] for r in self.db.execute("PRAGMA table_info(messages)")}
        if "context" not in cols:  # databases created before the context column
            self.db.execute("ALTER TABLE messages ADD COLUMN context TEXT NOT NULL DEFAULT ''")
        self.db.commit()

    def _exec(self, sql: str, args: tuple = ()) -> sqlite3.Cursor:
        cur = self.db.execute(sql, args)
        self.db.commit()
        return cur

    # chats and settings ------------------------------------------------------
    def upsert_chat(self, chat_id: int, title: str | None, username: str | None) -> None:
        self._exec(
            "INSERT INTO chats(chat_id, title, username, created_at) VALUES (?,?,?,?) "
            "ON CONFLICT(chat_id) DO UPDATE SET title=excluded.title, username=excluded.username",
            (chat_id, title, username, time.time()),
        )

    def chat(self, chat_id: int) -> sqlite3.Row | None:
        return self.db.execute("SELECT * FROM chats WHERE chat_id=?", (chat_id,)).fetchone()

    def set_chat_field(self, chat_id: int, field: str, value) -> None:
        assert field in {"admin_chat_id", "share_to_global", "trust"}
        self._exec(f"UPDATE chats SET {field}=? WHERE chat_id=?", (value, chat_id))

    def settings(self, chat_id: int, categories: list[str]) -> dict[str, CategorySettings]:
        rows = {
            r["category"]: r
            for r in self.db.execute("SELECT * FROM chat_settings WHERE chat_id=?", (chat_id,))
        }
        out = {}
        for c in categories:
            r = rows.get(c)
            out[c] = (
                CategorySettings(r["alert_threshold"], r["auto_threshold"], Action(r["auto_action"]))
                if r
                else CategorySettings(
                    alert_threshold=DEFAULT_ALERT.get(c, 0.5),
                    auto_action=Action.DELETE_BAN if c == "spam" else Action.DELETE,
                )
            )
        return out

    def save_settings(self, chat_id: int, category: str, s: CategorySettings) -> None:
        self._exec(
            "INSERT INTO chat_settings VALUES (?,?,?,?,?) ON CONFLICT(chat_id, category) DO UPDATE SET "
            "alert_threshold=excluded.alert_threshold, auto_threshold=excluded.auto_threshold, "
            "auto_action=excluded.auto_action",
            (chat_id, category, s.alert_threshold, s.auto_threshold, s.auto_action.value),
        )

    # users -------------------------------------------------------------------
    def mark_started(self, user_id: int) -> None:
        self._exec(
            "INSERT INTO users(user_id, started_bot) VALUES (?,1) ON CONFLICT(user_id) DO UPDATE SET started_bot=1",
            (user_id,),
        )

    def has_started(self, user_id: int) -> bool:
        r = self.db.execute("SELECT started_bot FROM users WHERE user_id=?", (user_id,)).fetchone()
        return bool(r and r[0])

    # messages, predictions, alerts ------------------------------------------
    def save_message(
        self, chat_id: int, message_id: int, user_id: int | None, user_name: str | None, text: str,
        context: tuple[str, ...] = (),
    ) -> int:
        self._exec(
            "INSERT INTO messages(chat_id, message_id, user_id, user_name, text, context, sent_at) VALUES (?,?,?,?,?,?,?) "
            "ON CONFLICT(chat_id, message_id) DO UPDATE SET text=excluded.text, context=excluded.context",
            (chat_id, message_id, user_id, user_name, text, ",".join(context), time.time()),
        )
        return self.db.execute(
            "SELECT id FROM messages WHERE chat_id=? AND message_id=?", (chat_id, message_id)
        ).fetchone()[0]

    def message(self, ref: int) -> sqlite3.Row | None:
        return self.db.execute("SELECT * FROM messages WHERE id=?", (ref,)).fetchone()

    def find_message(self, chat_id: int, message_id: int) -> sqlite3.Row | None:
        return self.db.execute(
            "SELECT * FROM messages WHERE chat_id=? AND message_id=?", (chat_id, message_id)
        ).fetchone()

    def save_prediction(self, ref: int, prediction: dict, action: str) -> None:
        self._exec(
            "INSERT INTO predictions(message_ref, scores, explanation, bot_action, created_at) VALUES (?,?,?,?,?)",
            (ref, json.dumps(prediction["scores"]), json.dumps(prediction["explanation"], ensure_ascii=False),
             action, time.time()),
        )

    def create_alert(self, ref: int, category: str | None, score: float, action: str,
                     *, recognized: str | None = None) -> int:
        with self.db:
            cur = self.db.execute(
                "INSERT INTO alerts(message_ref, category, score, bot_action, created_at) VALUES (?,?,?,?,?)",
                (ref, category, score, action, time.time()),
            )
            if recognized:
                self.db.execute("INSERT INTO alert_ocr VALUES (?,?)", (cur.lastrowid, recognized))
            return cur.lastrowid

    def recognized(self, alert_id: int) -> str | None:
        row = self.db.execute("SELECT recognized FROM alert_ocr WHERE alert_id=?", (alert_id,)).fetchone()
        return row[0] if row else None

    def alert(self, alert_id: int) -> sqlite3.Row | None:
        return self.db.execute("SELECT * FROM alerts WHERE id=?", (alert_id,)).fetchone()

    def supersede(self, chat_id: int, message_id: int) -> None:
        self._exec(
            "UPDATE alerts SET status='superseded' WHERE status='open' AND message_ref IN "
            "(SELECT id FROM messages WHERE chat_id=? AND message_id=?)", (chat_id, message_id)
        )

    def record_fallback(self, alert_id: int, ref: int, action: str) -> None:
        with self.db:
            self.db.execute("UPDATE alerts SET bot_action=? WHERE id=?", (action, alert_id))
            self.db.execute(
                "UPDATE predictions SET bot_action=? WHERE id=(SELECT max(id) FROM predictions WHERE message_ref=?)",
                (action, ref),
            )

    def step_done(self, alert_id: int, step: str) -> bool:
        return self.db.execute("SELECT 1 FROM completed_steps WHERE alert_id=? AND step=?",
                               (alert_id, step)).fetchone() is not None

    def mark_step(self, alert_id: int, step: str) -> None:
        self._exec("INSERT OR IGNORE INTO completed_steps VALUES (?,?)", (alert_id, step))

    def add_delivery(self, alert_id: int, to_chat_id: int, to_message_id: int) -> None:
        self._exec("INSERT INTO alert_deliveries VALUES (?,?,?)", (alert_id, to_chat_id, to_message_id))

    def deliveries(self, alert_id: int) -> list[sqlite3.Row]:
        return self.db.execute("SELECT * FROM alert_deliveries WHERE alert_id=?", (alert_id,)).fetchall()

    # members (for spam context) --------------------------------------------
    def member_joined(self, chat_id: int, user_id: int) -> None:
        self._exec(
            "INSERT INTO members(chat_id, user_id, joined_at) VALUES (?,?,?) "
            "ON CONFLICT(chat_id, user_id) DO UPDATE SET joined_at=excluded.joined_at",
            (chat_id, user_id, time.time()),
        )

    def member_context(self, chat_id: int, user_id: int, new_member_hours: float = 24) -> tuple[str, ...]:
        """Context tokens for a message, then count it: first_msg, new_member."""
        r = self.db.execute("SELECT joined_at, messages FROM members WHERE chat_id=? AND user_id=?", (chat_id, user_id)).fetchone()
        ctx = []
        if r is None or r["messages"] == 0:
            ctx.append("first_msg")
        if r is not None and r["joined_at"] and time.time() - r["joined_at"] < new_member_hours * 3600:
            ctx.append("new_member")
        self._exec(
            "INSERT INTO members(chat_id, user_id, messages) VALUES (?,?,1) "
            "ON CONFLICT(chat_id, user_id) DO UPDATE SET messages=messages+1",
            (chat_id, user_id),
        )
        return tuple(ctx)

    # feedback and audit ------------------------------------------------------
    def training_source(self) -> str:
        return self.db.execute("SELECT source_id FROM training_source").fetchone()[0]

    def pending_examples(self, after: int):
        for row in self.db.execute(
            "SELECT feedback_id, example FROM training_events WHERE feedback_id>? ORDER BY feedback_id", (after,)
        ):
            yield row[0], json.loads(row[1])

    def add_feedback(self, ref, chat_id, admin_id, signal, label, weight, *, example=None, resolution=None) -> int:
        # A button decision and its training event must either both commit or both roll back.
        with self.db:
            if resolution:
                alert_id, verb = resolution
                changed = self.db.execute(
                    "UPDATE alerts SET status=?, resolved_by=? WHERE id=? AND message_ref=? AND status='open'",
                    (verb, admin_id, alert_id, ref),
                )
                if not changed.rowcount:
                    raise ValueError("Alert already resolved or superseded")
            cur = self.db.execute(
                "INSERT INTO feedback(message_ref, chat_id, admin_id, signal, label, weight, created_at) "
                "VALUES (?,?,?,?,?,?,?)", (ref, chat_id, admin_id, signal, label, weight, time.time()),
            )
            if example:
                self.db.execute("INSERT INTO training_events VALUES (?,?)",
                                (cur.lastrowid, json.dumps(example, ensure_ascii=False)))
            return cur.lastrowid

    def feedback_count(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]

    def audit(self, actor_id: int | None, chat_id: int | None, action: str, details: dict | None = None) -> None:
        self._exec(
            "INSERT INTO audit_log(actor_id, chat_id, action, details, created_at) VALUES (?,?,?,?,?)",
            (actor_id, chat_id, action, json.dumps(details or {}, ensure_ascii=False), time.time()),
        )
