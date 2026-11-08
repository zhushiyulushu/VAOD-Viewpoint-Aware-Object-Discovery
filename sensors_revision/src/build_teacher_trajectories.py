"""Build offline teacher trajectories from training viewpoint graphs.

The generated trajectories are training artifacts only. They may include graph
state identifiers for auditability, but online policy observations must not.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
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
from vaod.thor.controller import normalize_yaw  # noqa: E402
from vaod.utils.io import iter_jsonl, load_config, read_json, read_target_types  # noqa: E402

try:  # noqa: E402
    from .build_preference_labels import ensure_revision_output_path, success_sets_from_clear_visible
    from .sensor_policy_interface import ACTIONS
except ImportError:  # pragma: no cover - direct script execution
    from build_preference_labels import ensure_revision_output_path, success_sets_from_clear_visible
    from sensor_policy_interface import ACTIONS


@dataclass(frozen=True)
class TrajectoryConfig:
    """Configuration for graph-planned teacher trajectories."""

    max_steps: int = 300
    tie_delta: int = 1
    max_recovery_per_episode: int = 1
    max_recovery_steps: int = 30
    max_path_extra: int = 5
    max_repeated_states: int = 3
    max_failed_actions: int = 0
    max_failure_negatives_per_episode: int = 3
    seed: int = 42


def build_position_lookup(states: pd.DataFrame) -> dict[tuple[float, float], int]:
    """Build rounded x/z to position_id lookup from cached states."""

    return {
        (round(float(row.x), 3), round(float(row.z), 3)): int(row.position_id)
        for row in states.drop_duplicates("position_id").itertuples(index=False)
    }


def start_key_from_episode(episode: Mapping[str, Any], states: pd.DataFrame) -> tuple[int, int, int]:
    """Resolve an episode start pose into a cached graph state key."""

    lookup = build_position_lookup(states)
    pos = episode["initial_position"]
    xz = (round(float(pos["x"]), 3), round(float(pos["z"]), 3))
    position_id = lookup.get(xz)
    if position_id is None:
        positions = np.array(list(lookup.keys()), dtype=np.float32)
        distances = np.square(positions[:, 0] - xz[0]) + np.square(positions[:, 1] - xz[1])
        nearest = tuple(positions[int(np.argmin(distances))].round(3).tolist())
        position_id = lookup[(float(nearest[0]), float(nearest[1]))]
    return (
        int(position_id),
        int(normalize_yaw(float(episode["initial_rotation_y"]))),
        int(round(float(episode["initial_camera_horizon"]))),
    )


def best_actions(
    key: tuple[int, int, int],
    transitions: Mapping[tuple[int, int, int], Mapping[str, tuple[tuple[int, int, int], bool]]],
    distances: Mapping[tuple[int, int, int], int],
    tie_delta: int,
) -> list[str]:
    """Return all non-failed actions within tie_delta of the best next distance."""

    scored: list[tuple[int, str]] = []
    for action in ACTIONS:
        next_key, failed = transitions[key][action]
        if failed:
            continue
        distance = int(distances.get(next_key, INF))
        if distance < INF:
            scored.append((distance, action))
    if not scored:
        return []
    best = min(distance for distance, _action in scored)
    return [action for distance, action in scored if distance <= best + tie_delta]


def plan_recovery_or_success_path(
    *,
    start_key: tuple[int, int, int],
    transitions: Mapping[tuple[int, int, int], Mapping[str, tuple[tuple[int, int, int], bool]]],
    distances: Mapping[tuple[int, int, int], int],
    cfg: TrajectoryConfig,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], bool, tuple[int, int, int]]:
    """Plan a path by sampling among equivalent shortest-recovery actions."""

    steps: list[dict[str, Any]] = []
    key = start_key
    seen_counts: dict[tuple[int, int, int], int] = {key: 1}
    for step_index in range(1, cfg.max_steps + 1):
        if int(distances.get(key, INF)) == 0:
            return steps, True, key
        candidates = best_actions(key, transitions, distances, cfg.tie_delta)
        if not candidates:
            return steps, False, key
        action = rng.choice(candidates)
        next_key, failed = transitions[key][action]
        steps.append(
            {
                "step": step_index,
                "state_key": list(key),
                "action": action,
                "action_success": not failed,
                "next_state_key": list(next_key),
                "candidate_actions": candidates,
                "distance_before": int(distances.get(key, INF)) if distances.get(key, INF) < INF else -1,
                "distance_after": int(distances.get(next_key, INF)) if distances.get(next_key, INF) < INF else -1,
            }
        )
        key = next_key
        seen_counts[key] = seen_counts.get(key, 0) + 1
        if seen_counts[key] > cfg.max_repeated_states + 1:
            return steps, False, key
    return steps, int(distances.get(key, INF)) == 0, key


def trajectory_quality(
    steps: list[dict[str, Any]],
    start_key: tuple[int, int, int],
    distances: Mapping[tuple[int, int, int], int],
    success: bool,
) -> dict[str, Any]:
    """Compute path-quality diagnostics for a planned trajectory.

    Inputs:
        steps: Executed graph steps in the planned demonstration.
        start_key: Offline graph state where the demonstration starts.
        distances: Shortest graph distances to the clear-visible target.
        success: Whether the trajectory reaches a clear-visible target state.

    Outputs:
        Quality metrics used for training-data filtering and audit summaries.
    """

    visited = [tuple(step["state_key"]) for step in steps]
    if steps:
        visited.append(tuple(steps[-1]["next_state_key"]))
    unique_count = len(set(visited))
    repeated_state_count = max(0, len(visited) - unique_count)
    failed_action_count = sum(1 for step in steps if not bool(step.get("action_success", True)))
    shortest = int(distances.get(start_key, INF))
    shortest = -1 if shortest >= INF else shortest
    path_length = len(steps)
    path_extra = path_length - shortest if success and shortest >= 0 else None
    return {
        "path_length": path_length,
        "shortest_path_length": shortest,
        "path_length_minus_shortest": path_extra,
        "repeated_state_count": repeated_state_count,
        "failed_action_count": failed_action_count,
    }


def should_retain_for_training(record: Mapping[str, Any], cfg: TrajectoryConfig) -> bool:
    """Return whether a generated sample is suitable for training use."""

    sample_type = record.get("sample_type")
    if sample_type == "unreachable_state":
        return True
    if sample_type == "action_failure_negative":
        return True
    if not record.get("success", False):
        return False
    quality = record.get("quality", {})
    path_extra = quality.get("path_length_minus_shortest")
    if path_extra is not None and int(path_extra) > cfg.max_path_extra:
        return False
    if int(quality.get("repeated_state_count", 0)) > cfg.max_repeated_states:
        return False
    if int(quality.get("failed_action_count", 0)) > cfg.max_failed_actions:
        return False
    if sample_type == "recovery_demonstration" and int(quality.get("path_length", 0)) > cfg.max_recovery_steps:
        return False
    return True


def failed_action_negatives(
    *,
    episode: Mapping[str, Any],
    states: list[tuple[int, int, int]],
    transitions: Mapping[tuple[int, int, int], Mapping[str, tuple[tuple[int, int, int], bool]]],
    max_records: int,
) -> list[dict[str, Any]]:
    """Create bounded one-step negative samples for failed actions."""

    records: list[dict[str, Any]] = []
    seen: set[tuple[tuple[int, int, int], str]] = set()
    for key in states:
        for action in ACTIONS:
            next_key, failed = transitions[key][action]
            if not failed or (key, action) in seen:
                continue
            seen.add((key, action))
            records.append(
                {
                    "trajectory_id": f"{episode['episode_id']}|failed_action{len(records)}",
                    "episode_id": episode["episode_id"],
                    "split": episode["split"],
                    "scene": episode["scene"],
                    "target_type": episode["target_type"],
                    "source": "graph_failed_action_negative",
                    "sample_type": "action_failure_negative",
                    "status": "action_failure_negative",
                    "start_state_key": list(key),
                    "end_state_key": list(next_key),
                    "success": False,
                    "retained_for_training": True,
                    "quality": {
                        "path_length": 1,
                        "shortest_path_length": None,
                        "path_length_minus_shortest": None,
                        "repeated_state_count": int(next_key == key),
                        "failed_action_count": 1,
                    },
                    "steps": [
                        {
                            "step": 1,
                            "state_key": list(key),
                            "action": action,
                            "action_success": False,
                            "next_state_key": list(next_key),
                            "is_failed_action_negative": True,
                        }
                    ],
                }
            )
            if len(records) >= max_records:
                return records
    return records


def choose_deviation_action(
    key: tuple[int, int, int],
    transitions: Mapping[tuple[int, int, int], Mapping[str, tuple[tuple[int, int, int], bool]]],
    distances: Mapping[tuple[int, int, int], int],
    optimal_actions: list[str],
    rng: random.Random,
) -> str | None:
    """Choose a non-optimal executable action for recovery-sample generation."""

    choices: list[str] = []
    for action in ACTIONS:
        next_key, failed = transitions[key][action]
        if failed or action in optimal_actions:
            continue
        if int(distances.get(next_key, INF)) < INF:
            choices.append(action)
    return rng.choice(choices) if choices else None


def build_episode_trajectories(
    *,
    episode: Mapping[str, Any],
    states: pd.DataFrame,
    transitions: Mapping[tuple[int, int, int], Mapping[str, tuple[tuple[int, int, int], bool]]],
    distances: Mapping[tuple[int, int, int], int],
    cfg: TrajectoryConfig,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Build main and optional off-path recovery trajectories for one episode."""

    start_key = start_key_from_episode(episode, states)
    if int(distances.get(start_key, INF)) >= INF:
        quality = trajectory_quality([], start_key, distances, False)
        return [
            {
                "trajectory_id": f"{episode['episode_id']}|main",
                "episode_id": episode["episode_id"],
                "split": episode["split"],
                "scene": episode["scene"],
                "target_type": episode["target_type"],
                "source": "graph_planned_training_path",
                "sample_type": "unreachable_state",
                "status": "unreachable",
                "start_state_key": list(start_key),
                "end_state_key": list(start_key),
                "success": False,
                "retained_for_training": True,
                "quality": quality,
                "steps": [],
            }
        ]

    main_steps, success, end_key = plan_recovery_or_success_path(
        start_key=start_key,
        transitions=transitions,
        distances=distances,
        cfg=cfg,
        rng=rng,
    )
    main_record = {
        "trajectory_id": f"{episode['episode_id']}|main",
        "episode_id": episode["episode_id"],
        "split": episode["split"],
        "scene": episode["scene"],
        "target_type": episode["target_type"],
        "source": "graph_planned_training_path",
        "sample_type": "high_quality_success" if success else "blocked_success_plan",
        "status": "success" if success else "truncated_or_blocked",
        "start_state_key": list(start_key),
        "end_state_key": list(end_key),
        "success": bool(success),
        "quality": trajectory_quality(main_steps, start_key, distances, success),
        "steps": main_steps,
    }
    main_record["retained_for_training"] = should_retain_for_training(main_record, cfg)
    records = [main_record]

    recovery_count = 0
    for main_step in main_steps:
        if recovery_count >= cfg.max_recovery_per_episode:
            break
        key = tuple(main_step["state_key"])
        deviation = choose_deviation_action(key, transitions, distances, main_step["candidate_actions"], rng)
        if deviation is None:
            continue
        deviated_key, failed = transitions[key][deviation]
        if failed:
            continue
        recovery_steps, recovery_success, recovery_end = plan_recovery_or_success_path(
            start_key=deviated_key,
            transitions=transitions,
            distances=distances,
            cfg=cfg,
            rng=rng,
        )
        if len(recovery_steps) + 1 > cfg.max_recovery_steps:
            continue
        first_step = {
            "step": 1,
            "state_key": list(key),
            "action": deviation,
            "action_success": True,
            "next_state_key": list(deviated_key),
            "candidate_actions": main_step["candidate_actions"],
            "distance_before": int(distances.get(key, INF)),
            "distance_after": int(distances.get(deviated_key, INF)),
            "is_deviation": True,
        }
        adjusted = [first_step]
        for offset, step in enumerate(recovery_steps, start=2):
            item = dict(step)
            item["step"] = offset
            item["is_recovery"] = True
            adjusted.append(item)
        recovery_record = {
            "trajectory_id": f"{episode['episode_id']}|recovery{recovery_count}",
            "episode_id": episode["episode_id"],
            "split": episode["split"],
            "scene": episode["scene"],
            "target_type": episode["target_type"],
            "source": "graph_planned_off_path_recovery",
            "sample_type": "recovery_demonstration",
            "status": "success" if recovery_success else "truncated_or_blocked",
            "start_state_key": list(key),
            "end_state_key": list(recovery_end),
            "success": bool(recovery_success),
            "quality": trajectory_quality(adjusted, key, distances, recovery_success),
            "steps": adjusted,
        }
        recovery_record["retained_for_training"] = should_retain_for_training(recovery_record, cfg)
        records.append(recovery_record)
        recovery_count += 1
    path_states = [start_key] + [tuple(step["next_state_key"]) for step in main_steps]
    records.extend(
        failed_action_negatives(
            episode=episode,
            states=path_states,
            transitions=transitions,
            max_records=cfg.max_failure_negatives_per_episode,
        )
    )
    return records


def select_episodes(path: str | Path, split_name: str) -> list[dict[str, Any]]:
    """Read an episode subset and keep records for the requested split.

    Custom pilot episode files may contain only one split and omit the split
    field. In that case the requested split is attached for downstream
    manifests instead of dropping every episode.
    """

    selected: list[dict[str, Any]] = []
    for episode in iter_jsonl(path):
        item = dict(episode)
        record_split = item.get("split")
        if record_split is None:
            item["split"] = split_name
            selected.append(item)
        elif record_split == split_name:
            selected.append(item)
    return selected


def write_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    """Write trajectory records as JSONL."""

    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_trajectories(args: argparse.Namespace) -> dict[str, Any]:
    """Build graph-planned trajectories for train or validation episodes."""

    if "test" in str(args.episodes).lower() or args.split_name == "test":
        raise ValueError("Refusing to build training trajectories from test episodes")
    out_path = ensure_revision_output_path(args.out)
    stats_path = ensure_revision_output_path(args.stats_out)
    cfg = load_config(args.config)
    target_types = read_target_types(args.targets)
    rng = random.Random(int(args.seed))
    traj_cfg = TrajectoryConfig(
        max_steps=int(args.max_steps),
        tie_delta=int(args.tie_delta),
        max_recovery_per_episode=int(args.max_recovery_per_episode),
        max_recovery_steps=int(args.max_recovery_steps),
        max_path_extra=int(args.max_path_extra),
        max_repeated_states=int(args.max_repeated_states),
        max_failed_actions=int(args.max_failed_actions),
        max_failure_negatives_per_episode=int(args.max_failure_negatives_per_episode),
        seed=int(args.seed),
    )
    episodes = select_episodes(args.episodes, args.split_name)
    if args.max_episodes is not None and args.max_episodes > 0:
        episodes = episodes[: args.max_episodes]
    by_scene: dict[str, list[dict[str, Any]]] = {}
    for ep in episodes:
        by_scene.setdefault(ep["scene"], []).append(ep)

    all_records: list[dict[str, Any]] = []
    status_counts: dict[str, int] = {}
    sample_type_counts: dict[str, int] = {}
    retained_counts: dict[str, int] = {}
    path_extra_values: list[int] = []
    path_lengths: list[int] = []
    repeated_state_values: list[int] = []
    failed_action_values: list[int] = []
    recovery_total = 0
    recovery_success = 0
    for scene, scene_episodes in by_scene.items():
        scene_dir = Path(args.viewpoint_dir) / scene
        states = load_states(scene_dir)
        transitions = build_transition_table(states, cfg)
        clear_visible = read_json(scene_dir / "clear_visible.json")
        success_sets, _missing_clear_ids = success_sets_from_clear_visible(states, target_types, clear_visible)
        for ep in scene_episodes:
            distances = shortest_distances_to_success(transitions, success_sets.get(ep["target_type"], set()))
            records = build_episode_trajectories(
                episode=ep,
                states=states,
                transitions=transitions,
                distances=distances,
                cfg=traj_cfg,
                rng=rng,
            )
            for record in records:
                status_counts[record["status"]] = status_counts.get(record["status"], 0) + 1
                sample_type = str(record.get("sample_type", "unknown"))
                sample_type_counts[sample_type] = sample_type_counts.get(sample_type, 0) + 1
                if record.get("retained_for_training", False):
                    retained_counts[sample_type] = retained_counts.get(sample_type, 0) + 1
                quality = record.get("quality", {})
                if quality.get("path_length_minus_shortest") is not None:
                    path_extra_values.append(int(quality["path_length_minus_shortest"]))
                if quality.get("path_length") is not None:
                    path_lengths.append(int(quality["path_length"]))
                repeated_state_values.append(int(quality.get("repeated_state_count", 0)))
                failed_action_values.append(int(quality.get("failed_action_count", 0)))
                if sample_type == "recovery_demonstration":
                    recovery_total += 1
                    if record.get("success", False):
                        recovery_success += 1
            all_records.extend(records)

    write_jsonl(all_records, out_path)
    manifest = {
        "command": sys.argv,
        "seed": int(args.seed),
        "split_name": args.split_name,
        "episodes": args.episodes,
        "label_source": "training_graph_shortest_distance_planner",
        "num_trajectories": len(all_records),
        "status_counts": status_counts,
        "sample_type_counts": sample_type_counts,
        "retained_sample_type_counts": retained_counts,
        "quality_stats": {
            "path_length_min": min(path_lengths) if path_lengths else None,
            "path_length_max": max(path_lengths) if path_lengths else None,
            "path_length_minus_shortest_min": min(path_extra_values) if path_extra_values else None,
            "path_length_minus_shortest_max": max(path_extra_values) if path_extra_values else None,
            "repeated_state_count_max": max(repeated_state_values) if repeated_state_values else None,
            "failed_action_count_max": max(failed_action_values) if failed_action_values else None,
            "recovery_success_rate": (float(recovery_success) / float(recovery_total)) if recovery_total else None,
        },
        "training_quality_filters": {
            "max_recovery_steps": traj_cfg.max_recovery_steps,
            "max_path_extra": traj_cfg.max_path_extra,
            "max_repeated_states": traj_cfg.max_repeated_states,
            "max_failed_actions": traj_cfg.max_failed_actions,
            "note": "Quality retention flags are for training data construction only; validation/test tasks must not be removed.",
        },
        "contains_offline_state_keys": True,
        "policy_observation_boundary": "offline state keys are for label generation only and must not enter PolicyObservation",
        "unity_rerendering_risk": (
            "Historical RGB/features are missing locally; graph trajectories from recovered caches may not perfectly "
            "align with RGB regenerated under AI2-THOR 5.0.0."
        ),
    }
    stats_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build graph-planned teacher trajectories for sensor-safe VAOD training.")
    parser.add_argument("--config", default="configs/vaod.yaml")
    parser.add_argument("--episodes", default="data/episodes/train_episodes.jsonl")
    parser.add_argument("--split_name", default="train")
    parser.add_argument("--viewpoint_dir", default="data/viewpoints")
    parser.add_argument("--targets", default="data/raw/target_types.json")
    parser.add_argument("--max_steps", type=int, default=300)
    parser.add_argument("--tie_delta", type=int, default=1)
    parser.add_argument("--max_recovery_per_episode", type=int, default=1)
    parser.add_argument("--max_recovery_steps", type=int, default=30)
    parser.add_argument("--max_path_extra", type=int, default=5)
    parser.add_argument("--max_repeated_states", type=int, default=3)
    parser.add_argument("--max_failed_actions", type=int, default=0)
    parser.add_argument("--max_failure_negatives_per_episode", type=int, default=3)
    parser.add_argument("--max_episodes", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="sensors_revision/outputs/labels/teacher_trajectories_train.jsonl")
    parser.add_argument("--stats_out", default="sensors_revision/outputs/labels/teacher_trajectories_train_stats.json")
    args = parser.parse_args()
    manifest = build_trajectories(args)
    print(json.dumps({"out": args.out, "stats_out": args.stats_out, "num_trajectories": manifest["num_trajectories"]}, indent=2))


if __name__ == "__main__":
    main()

