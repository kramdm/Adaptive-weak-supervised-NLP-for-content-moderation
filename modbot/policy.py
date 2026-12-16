"""Thresholds, actions and weak-supervision signal weights."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .classifier import OK, Prediction


class Action(str, Enum):
    NONE = "none"
    ALERT = "alert"
    DELETE = "delete"
    DELETE_BAN = "delete_ban"


@dataclass
class CategorySettings:
    alert_threshold: float = 0.50
    auto_threshold: float | None = None  # None = auto actions disabled (cold start)
    auto_action: Action = Action.DELETE


@dataclass
class Decision:
    action: Action
    category: str | None
    score: float


def decide(prediction: Prediction, settings: dict[str, CategorySettings]) -> Decision:
    """Pick the strongest action over categories.

    score >= auto_threshold  -> auto action (+ alert with undo)
    score >= alert_threshold -> alert with a recommendation
    otherwise                -> nothing
    """
    order = [Action.NONE, Action.ALERT, Action.DELETE, Action.DELETE_BAN]
    best = Decision(Action.NONE, None, 0.0)
    for cat, cs in prediction.scores.items():
        # A generic reaction is not spam. Specific emoji campaigns are
        # reviewed separately using the original Telegram entities.
        if cat == "spam" and cs.matches and all(
            token in {"<emoji>", "<first_msg>", "<new_member>"}
            for match in cs.matches for token in match.ngram.split()
        ) and all(match.source != "manual" for match in cs.matches):
            continue
        # Membership alone says nothing about the content of this message.
        if cs.matches and all(
            token in {"<first_msg>", "<new_member>"}
            for match in cs.matches for token in match.ngram.split()
        ):
            continue
        s = settings.get(cat, CategorySettings())
        if s.auto_threshold is not None and cs.score >= s.auto_threshold:
            action = s.auto_action
        elif cs.score >= s.alert_threshold:
            action = Action.ALERT
        else:
            continue
        cand = Decision(action, cat, cs.score)
        if (order.index(cand.action), cand.score) > (order.index(best.action), best.score):
            best = cand
    return best


# Weight of each admin signal when it becomes a training example (design doc, "Слабая разметка").
SIGNAL_WEIGHTS: dict[str, float] = {
    "alert_confirm": 1.0,     # admin pressed Delete/Ban in an alert -> alert category
    "reply_command": 1.0,     # admin replied /spam, /rude, /ban, /del to a message
    "not_violation": 1.0,     # admin pressed "Not a violation" -> OK
    "undo_auto": 1.0,         # admin undid an auto action -> OK
    "observed_ban": 0.3,      # chat_member ban seen, user's recent messages -> violation
    "auto_not_undone": 0.0,   # off by default to avoid self-reinforcement
    "unflagged_sample": 0.1,  # random sample of untouched low-score messages -> OK
}


def label_for(signal: str, category: str | None) -> str:
    if signal in ("not_violation", "undo_auto", "unflagged_sample"):
        return OK
    return category or "violation"
