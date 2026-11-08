"""Sensor-safe policy observation interfaces for the VAOD revision.

The online policy may only consume current RGB-derived features, the target
category, executed action history, actual action feedback, and budget progress.
Training-only graph fields are intentionally excluded from these dataclasses.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence


ACTIONS: tuple[str, ...] = ("MoveAhead", "RotateLeft", "RotateRight", "LookUp", "LookDown")

FORBIDDEN_POLICY_KEYS: frozenset[str] = frozenset(
    {
        "agent",
        "area_ratio",
        "bbox",
        "bboxes",
        "candidate_next_key",
        "candidate_state_seen",
        "clear_targets",
        "clear_visible",
        "clear_visible_targets_json",
        "current_distance",
        "distances",
        "graph_distance",
        "instance_detections2D",
        "next_distance",
        "next_key",
        "object_id",
        "object_inventory",
        "objectType",
        "position_id",
        "scene_graph",
        "shortest_path",
        "state_id",
        "success_after_action",
        "target_list",
        "target_clear_now",
        "target_visible_now",
        "visible",
        "visible_object_types_json",
        "visible_types",
    }
)


class PrivilegedFieldError(ValueError):
    """Raised when a policy observation contains evaluator-only fields."""


@dataclass(frozen=True)
class ActionFeedback:
    """Executed action and actual simulator feedback available after acting.

    Inputs:
        action: One of the five primitive action names.
        last_action_success: Whether the executed action succeeded.

    Outputs:
        Immutable feedback record suitable for policy history.
    """

    action: str
    last_action_success: bool

    def __post_init__(self) -> None:
        if self.action not in ACTIONS:
            raise ValueError(f"Unknown action {self.action!r}")


@dataclass(frozen=True)
class PolicyObservation:
    """Online observation allowed for the sensor-safe policy.

    Inputs:
        target_type: Goal object category.
        step_index: Current decision step, starting from 1 for the first action.
        max_steps: Evaluation budget.
        current_rgb_feature: Current RGB-derived feature vector.
        action_history: Executed action names.
        action_success_history: Actual success flags for executed actions.
        previous_rgb_feature: Optional previous RGB-derived feature vector.
        safe_metadata: Optional non-privileged metadata for bookkeeping.

    Outputs:
        A validated policy observation that can be converted to model inputs.
    """

    target_type: str
    step_index: int
    max_steps: int
    current_rgb_feature: tuple[float, ...]
    action_history: tuple[str, ...] = ()
    action_success_history: tuple[bool, ...] = ()
    previous_rgb_feature: tuple[float, ...] | None = None
    safe_metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.step_index < 0:
            raise ValueError("step_index must be non-negative")
        if self.max_steps <= 0:
            raise ValueError("max_steps must be positive")
        if len(self.action_history) != len(self.action_success_history):
            raise ValueError("action_history and action_success_history must have the same length")
        for action in self.action_history:
            if action not in ACTIONS:
                raise ValueError(f"Unknown action in history: {action!r}")
        validate_no_privileged_fields(self.safe_metadata)

    @property
    def progress(self) -> float:
        """Return budget progress clipped to [0, 1]."""

        return min(max(float(self.step_index) / float(self.max_steps), 0.0), 1.0)

    def to_model_inputs(self, history_length: int = 8) -> dict[str, Any]:
        """Convert the safe observation to a compact model-input dictionary."""

        if history_length < 0:
            raise ValueError("history_length must be non-negative")
        recent_actions = self.action_history[-history_length:] if history_length else ()
        recent_success = self.action_success_history[-history_length:] if history_length else ()
        return {
            "target_type": self.target_type,
            "progress": self.progress,
            "current_rgb_feature": list(self.current_rgb_feature),
            "previous_rgb_feature": list(self.previous_rgb_feature) if self.previous_rgb_feature is not None else None,
            "recent_actions": list(recent_actions),
            "recent_action_success": [bool(x) for x in recent_success],
        }


def validate_no_privileged_fields(payload: Any, path: str = "observation") -> None:
    """Reject evaluator-only keys in nested mappings or sequences.

    Inputs:
        payload: Arbitrary object to inspect.
        path: Human-readable path used in error messages.

    Outputs:
        None. Raises PrivilegedFieldError if a forbidden key is found.
    """

    if isinstance(payload, Mapping):
        for key, value in payload.items():
            key_str = str(key)
            if key_str in FORBIDDEN_POLICY_KEYS:
                raise PrivilegedFieldError(f"Forbidden policy field {key_str!r} at {path}")
            validate_no_privileged_fields(value, f"{path}.{key_str}")
    elif isinstance(payload, (list, tuple)):
        for index, value in enumerate(payload):
            validate_no_privileged_fields(value, f"{path}[{index}]")


def observation_from_mapping(payload: Mapping[str, Any]) -> PolicyObservation:
    """Build a PolicyObservation from a mapping after privilege checks."""

    validate_no_privileged_fields(payload)
    return PolicyObservation(
        target_type=str(payload["target_type"]),
        step_index=int(payload["step_index"]),
        max_steps=int(payload["max_steps"]),
        current_rgb_feature=tuple(float(x) for x in payload["current_rgb_feature"]),
        action_history=tuple(str(x) for x in payload.get("action_history", ())),
        action_success_history=tuple(bool(x) for x in payload.get("action_success_history", ())),
        previous_rgb_feature=(
            tuple(float(x) for x in payload["previous_rgb_feature"])
            if payload.get("previous_rgb_feature") is not None
            else None
        ),
        safe_metadata=dict(payload.get("safe_metadata", {})),
    )

