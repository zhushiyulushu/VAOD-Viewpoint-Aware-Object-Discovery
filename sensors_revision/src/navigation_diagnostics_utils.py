"""Pure, policy-safe action selection helpers for opt-in diagnostic runs."""
from __future__ import annotations

from typing import Sequence


def choose_index(scores: Sequence[float], actions: Sequence[str], recent_actions: Sequence[str], recent_success: Sequence[bool], selection: str = "argmax") -> tuple[int, str | None]:
    """Argmax, optionally excluding only the immediately preceding failed action.

    This method uses history available to the agent, not cached graph validity.
    It is an isolated diagnostic heuristic, not a trained model result.
    """
    if selection not in ("argmax", "suppress_last_failed"):
        raise ValueError(f"Unsupported selection: {selection}")
    if len(scores) != len(actions) or not scores:
        raise ValueError("Scores/actions length mismatch or empty")
    values = [float(x) for x in scores]
    if not all(-float("inf") < x < float("inf") for x in values):
        raise ValueError("Non-finite action score")
    masked_action = None
    if selection == "suppress_last_failed" and recent_actions and recent_success and not recent_success[-1]:
        last = recent_actions[-1]
        if last in actions and len(actions) > 1:
            values[list(actions).index(last)] = -float("inf")
            masked_action = last
    return max(range(len(values)), key=values.__getitem__), masked_action
