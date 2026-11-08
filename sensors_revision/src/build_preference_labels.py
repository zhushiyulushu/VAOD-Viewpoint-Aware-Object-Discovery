"""Build sensor-safe clear-view action preference labels.

This module uses privileged graph distances only for offline supervision. Its
outputs are training labels under ``sensors_revision/outputs`` and must never be
fed to the online policy as observations.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
LEGACY_SRC = REPO_ROOT / "src"
if str(LEGACY_SRC) not in sys.path:
    sys.path.insert(0, str(LEGACY_SRC))

from vaod.teacher.compute_teacher_values import (  # noqa: E402
    INF,
    build_transition_table,
    load_states,
    shortest_distances_to_success,
    state_key,
)
from vaod.utils.io import load_config, read_json, read_split_records, read_target_types  # noqa: E402

try:  # noqa: E402
    from .sensor_policy_interface import ACTIONS
except ImportError:  # pragma: no cover - direct script execution
    from sensor_policy_interface import ACTIONS


REVISION_OUTPUT_ROOT = REPO_ROOT / "sensors_revision" / "outputs"


@dataclass(frozen=True)
class PreferenceConfig:
    """Configuration for soft action preference labels."""

    tau_distance: float = 3.0
    tie_delta: int = 1
    unreachable_policy: str = "uniform_downweighted"
    unreachable_weight: float = 0.1
    absent_weight: float = 0.0
    no_clear_view_weight: float = 0.0


def ensure_revision_output_path(path: str | Path) -> Path:
    """Ensure an output path stays under sensors_revision/outputs."""

    resolved = Path(path).resolve()
    root = REVISION_OUTPUT_ROOT.resolve()
    if root not in resolved.parents and resolved != root:
        raise ValueError(f"Output path must be under {root}: {resolved}")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def parse_json_list(value: Any) -> list[str]:
    """Parse a JSON list stored in a cache table cell."""

    if not isinstance(value, str) or not value:
        return []
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return []
    return [str(x) for x in parsed] if isinstance(parsed, list) else []


def state_metadata(row: Any, target_type: str) -> tuple[bool, bool]:
    """Return target-visible and target-clear labels from cached metadata."""

    visible = set(parse_json_list(getattr(row, "visible_object_types_json", "")))
    clear = set(parse_json_list(getattr(row, "clear_visible_targets_json", "")))
    return target_type in visible, target_type in clear


def scene_target_presence(states: pd.DataFrame, target_types: Iterable[str]) -> set[str]:
    """Return targets observed in any cached view for the current scene.

    This is a training-label eligibility signal only. It must not be included in
    PolicyObservation because a real online agent does not receive the full room
    object inventory.
    """

    target_set = set(target_types)
    present: set[str] = set()
    for row in states.itertuples(index=False):
        present.update(set(parse_json_list(getattr(row, "visible_object_types_json", ""))) & target_set)
        present.update(set(parse_json_list(getattr(row, "clear_visible_targets_json", ""))) & target_set)
    return present


def load_scene_object_inventory(path: str | Path | None) -> dict[str, set[str]]:
    """Load verified scene object inventories for target eligibility.

    Inputs:
        path: Optional JSON file. Supported formats are either
            ``{"FloorPlan1": ["Mug", ...]}`` or
            ``{"scenes": {"FloorPlan1": ["Mug", ...]}}``.

    Outputs:
        Mapping from scene name to object categories present in that room.
    """

    if path is None:
        return {}
    payload = read_json(Path(path))
    scenes = payload.get("scenes", payload) if isinstance(payload, Mapping) else {}
    result: dict[str, set[str]] = {}
    for scene, values in scenes.items():
        if isinstance(values, Mapping):
            values = values.get("target_types", values.get("object_types", []))
        result[str(scene)] = {str(x) for x in values}
    return result


def success_sets_from_states(states: pd.DataFrame, target_types: Iterable[str]) -> dict[str, set[tuple[int, int, int]]]:
    """Map each target to clear-visible graph states from cached state rows."""

    result: dict[str, set[tuple[int, int, int]]] = {target: set() for target in target_types}
    for row in states.itertuples(index=False):
        key = state_key(row)
        for target in parse_json_list(getattr(row, "clear_visible_targets_json", "")):
            if target in result:
                result[target].add(key)
    return result


def success_sets_from_clear_visible(
    states: pd.DataFrame,
    target_types: Iterable[str],
    clear_visible: Mapping[str, list[str]],
) -> tuple[dict[str, set[tuple[int, int, int]]], dict[str, int]]:
    """Map each target to clear-visible graph states using clear_visible.json."""

    id_to_key = {str(row.state_id): state_key(row) for row in states.itertuples(index=False)}
    result: dict[str, set[tuple[int, int, int]]] = {}
    missing_counts: dict[str, int] = {}
    for target in target_types:
        state_ids = [str(state_id) for state_id in clear_visible.get(target, [])]
        result[target] = {id_to_key[state_id] for state_id in state_ids if state_id in id_to_key}
        missing_counts[target] = sum(1 for state_id in state_ids if state_id not in id_to_key)
    return result, missing_counts


def soft_preferences_from_distances(
    key: tuple[int, int, int],
    transitions: Mapping[tuple[int, int, int], Mapping[str, tuple[tuple[int, int, int], bool]]],
    distances: Mapping[tuple[int, int, int], int],
    cfg: PreferenceConfig,
    actions: Iterable[str] = ACTIONS,
    target_reason: str = "eligible",
) -> tuple[dict[str, float], dict[str, Any]]:
    """Create a soft action preference distribution for one graph state.

    Inputs:
        key: Current graph state.
        transitions: Cached transition table.
        distances: Shortest distances to any clear-visible target state.
        cfg: Preference-label configuration.
        actions: Candidate action names.

    Outputs:
        A preference dictionary and diagnostic metadata.
    """

    action_list = tuple(actions)
    if target_reason == "target_absent":
        return {action: 0.0 for action in action_list}, {
            "status": "target_absent",
            "label_weight": float(cfg.absent_weight),
            "next_distances": {action: -1 for action in action_list},
            "failed_actions": [],
            "approx_optimal_actions": [],
            "unreachable_reason": "target_absent",
        }
    if target_reason == "target_present_no_clear_view":
        return {action: 0.0 for action in action_list}, {
            "status": "target_present_no_clear_view",
            "label_weight": float(cfg.no_clear_view_weight),
            "next_distances": {action: -1 for action in action_list},
            "failed_actions": [],
            "approx_optimal_actions": [],
            "unreachable_reason": "target_present_no_clear_view",
        }
    if target_reason == "metadata_mismatch":
        return {action: 0.0 for action in action_list}, {
            "status": "metadata_mismatch",
            "label_weight": 0.0,
            "next_distances": {action: -1 for action in action_list},
            "failed_actions": [],
            "approx_optimal_actions": [],
            "unreachable_reason": "metadata_mismatch",
        }

    utilities: dict[str, float] = {}
    next_distances: dict[str, int] = {}
    failed_actions: list[str] = []
    for action in action_list:
        next_key, failed = transitions[key][action]
        next_distance = int(distances.get(next_key, INF))
        next_distances[action] = -1 if next_distance >= INF else next_distance
        if failed:
            failed_actions.append(action)
            utilities[action] = 0.0
        elif next_distance >= INF:
            utilities[action] = 0.0
        else:
            utilities[action] = math.exp(-float(next_distance) / float(cfg.tau_distance))

    total = sum(utilities.values())
    finite_distances = [d for d in next_distances.values() if d >= 0]
    if total <= 0.0:
        preference = {action: 1.0 / len(action_list) for action in action_list}
        status = "graph_unreachable"
        label_weight = float(cfg.unreachable_weight)
        approx_optimal = []
    else:
        preference = {action: utilities[action] / total for action in action_list}
        status = "valid"
        label_weight = 1.0
        best_distance = min(finite_distances)
        approx_optimal = [
            action for action, distance in next_distances.items() if distance >= 0 and distance <= best_distance + cfg.tie_delta
        ]

    unreachable_reason = "none" if status == "valid" else status
    return preference, {
        "status": status,
        "label_weight": label_weight,
        "next_distances": next_distances,
        "failed_actions": failed_actions,
        "approx_optimal_actions": approx_optimal,
        "unreachable_reason": unreachable_reason,
    }


def build_scene_preference_records(
    *,
    scene: str,
    states: pd.DataFrame,
    cfg: dict[str, Any],
    target_types: list[str],
    split_name: str,
    preference_cfg: PreferenceConfig,
    clear_visible: Mapping[str, list[str]] | None = None,
    present_targets_override: set[str] | None = None,
    max_states: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build action preference records for one scene."""

    if max_states is not None and max_states > 0:
        states = states.head(max_states).copy()
    transitions = build_transition_table(states, cfg)
    state_rows = {state_key(row): row for row in states.itertuples(index=False)}
    if clear_visible is not None:
        success_sets, missing_clear_ids = success_sets_from_clear_visible(states, target_types, clear_visible)
    else:
        success_sets = success_sets_from_states(states, target_types)
        missing_clear_ids = {target: 0 for target in target_types}
    present_targets = (
        set(present_targets_override) & set(target_types)
        if present_targets_override is not None
        else scene_target_presence(states, target_types)
    )
    presence_source = "verified_object_inventory" if present_targets_override is not None else "visible_union_fallback"
    records: list[dict[str, Any]] = []
    status_counts: Counter[str] = Counter()
    failed_action_counts: Counter[str] = Counter()
    approx_counts: Counter[int] = Counter()
    target_status: dict[str, Counter[str]] = defaultdict(Counter)
    unreachable_reason_counts: Counter[str] = Counter()

    for target in target_types:
        success_states = success_sets.get(target, set())
        if missing_clear_ids.get(target, 0) > 0 and target in present_targets and not success_states:
            target_reason = "metadata_mismatch"
        elif target not in present_targets:
            target_reason = "target_absent"
        elif not success_states:
            target_reason = "target_present_no_clear_view"
        else:
            target_reason = "eligible"
        distances = shortest_distances_to_success(transitions, success_states) if success_states else {key: INF for key in transitions}
        for key, row in state_rows.items():
            preference, meta = soft_preferences_from_distances(key, transitions, distances, preference_cfg, target_reason=target_reason)
            target_visible, target_clear = state_metadata(row, target)
            status_counts[meta["status"]] += 1
            target_status[target][meta["status"]] += 1
            unreachable_reason_counts[meta["unreachable_reason"]] += 1
            approx_counts[len(meta["approx_optimal_actions"])] += 1
            failed_action_counts.update(meta["failed_actions"])
            record = {
                "split": split_name,
                "scene": scene,
                "state_id": str(row.state_id),
                "offline_state_key": list(key),
                "target_type": target,
                "current_distance": int(distances.get(key, INF)) if distances.get(key, INF) < INF else -1,
                "preference_status": meta["status"],
                "unreachable_reason": meta["unreachable_reason"],
                "label_weight": meta["label_weight"],
                "target_visible_label": bool(target_visible),
                "target_clear_visible_label": bool(target_clear),
                "label_source": "training_graph_shortest_distance",
                "approx_optimal_actions_json": json.dumps(meta["approx_optimal_actions"]),
                "next_distances_json": json.dumps(meta["next_distances"]),
                "failed_actions_json": json.dumps(meta["failed_actions"]),
            }
            for action, value in preference.items():
                record[f"pref_{action}"] = float(value)
            records.append(record)

    stats = {
        "scene": scene,
        "split": split_name,
        "num_records": len(records),
        "status_counts": dict(status_counts),
        "failed_action_counts": dict(failed_action_counts),
        "unreachable_reason_counts": dict(unreachable_reason_counts),
        "approx_optimal_action_count_histogram": {str(k): int(v) for k, v in sorted(approx_counts.items())},
        "target_status": {target: dict(counts) for target, counts in target_status.items()},
        "present_targets": sorted(present_targets),
        "presence_source": presence_source,
        "missing_clear_visible_state_ids": {target: count for target, count in missing_clear_ids.items() if count},
    }
    return records, stats


def write_jsonl(records: Iterable[dict[str, Any]], path: Path) -> None:
    """Write records as JSONL."""

    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def scene_names_for_split(split_path: Path, split_name: str, requested_scenes: list[str] | None) -> list[str]:
    """Resolve scenes for a non-test split."""

    if split_name == "test":
        raise ValueError("Refusing to build training labels from the test split")
    if requested_scenes:
        return requested_scenes
    return [record["scene"] for record in read_split_records(split_path, [split_name])]


def build_labels_from_cache(args: argparse.Namespace) -> dict[str, Any]:
    """Build preference labels from cached states and write revision outputs."""

    split_name = str(args.split_name)
    out_path = ensure_revision_output_path(args.out)
    stats_path = ensure_revision_output_path(args.stats_out)
    cfg = load_config(args.config)
    targets = read_target_types(args.targets)
    scenes = scene_names_for_split(Path(args.split), split_name, args.scenes)
    scene_inventories = load_scene_object_inventory(args.scene_object_inventory)
    preference_cfg = PreferenceConfig(
        tau_distance=float(args.tau_distance),
        tie_delta=int(args.tie_delta),
        unreachable_weight=float(args.unreachable_weight),
        absent_weight=float(args.absent_weight),
        no_clear_view_weight=float(args.no_clear_view_weight),
    )

    all_records: list[dict[str, Any]] = []
    scene_stats: list[dict[str, Any]] = []
    for scene in scenes:
        scene_dir = Path(args.viewpoint_dir) / scene
        states = load_states(scene_dir)
        clear_path = scene_dir / "clear_visible.json"
        clear_visible = read_json(clear_path) if clear_path.exists() else None
        records, stats = build_scene_preference_records(
            scene=scene,
            states=states,
            cfg=cfg,
            target_types=targets,
            split_name=split_name,
            preference_cfg=preference_cfg,
            clear_visible=clear_visible,
            present_targets_override=scene_inventories.get(scene),
            max_states=args.max_states_per_scene,
        )
        all_records.extend(records)
        scene_stats.append(stats)

    write_jsonl(all_records, out_path)
    manifest = {
        "command": sys.argv,
        "seed": int(cfg["project"].get("seed", 42)),
        "split_name": split_name,
        "input_fields": ["scene", "state_id", "target_type", "offline_state_key"],
        "label_source": "training_graph_shortest_distance_and_cached_training_visibility",
        "num_records": len(all_records),
        "scene_stats": scene_stats,
        "unity_rerendering_risk": (
            "Historical RGB/features are missing locally; labels from recovered graph caches may not perfectly "
            "match RGB regenerated with a newer AI2-THOR Unity build."
        ),
        "target_presence_source": (
            "verified object inventory JSON" if scene_inventories else "visible-union fallback; not sufficient for final training"
        ),
    }
    stats_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build sensor-safe VAOD preference labels from training graph caches.")
    parser.add_argument("--config", default="configs/vaod.yaml")
    parser.add_argument("--split", default="data/splits/scene_split.json")
    parser.add_argument("--split_name", default="train")
    parser.add_argument("--scenes", nargs="*", default=None)
    parser.add_argument("--viewpoint_dir", default="data/viewpoints")
    parser.add_argument("--targets", default="data/raw/target_types.json")
    parser.add_argument("--scene_object_inventory", default=None)
    parser.add_argument("--tau_distance", type=float, default=3.0)
    parser.add_argument("--tie_delta", type=int, default=1)
    parser.add_argument("--unreachable_weight", type=float, default=0.1)
    parser.add_argument("--absent_weight", type=float, default=0.0)
    parser.add_argument("--no_clear_view_weight", type=float, default=0.0)
    parser.add_argument("--max_states_per_scene", type=int, default=None)
    parser.add_argument("--out", default="sensors_revision/outputs/labels/preference_labels_train.jsonl")
    parser.add_argument("--stats_out", default="sensors_revision/outputs/labels/preference_labels_train_stats.json")
    args = parser.parse_args()
    manifest = build_labels_from_cache(args)
    print(json.dumps({"out": args.out, "stats_out": args.stats_out, "num_records": manifest["num_records"]}, indent=2))


if __name__ == "__main__":
    main()

