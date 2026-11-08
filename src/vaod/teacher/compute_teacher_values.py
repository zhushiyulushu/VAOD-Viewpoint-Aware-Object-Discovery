import argparse
import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Iterable

import pandas as pd

from vaod.thor.controller import normalize_yaw
from vaod.utils.io import load_config, read_json, read_split_records, read_target_types, str_to_bool


INF = 10**9


def value_from_distance(distance: int) -> float:
    """Convert Eq. (7) graph distance into Eq. (8)'s discrete teacher value."""
    if distance <= 1:
        return 1.0
    if distance <= 3:
        return 0.8
    if distance <= 5:
        return 0.6
    if distance <= 10:
        return 0.4
    if distance <= 20:
        return 0.2
    return 0.0


def state_key(row) -> tuple[int, int, int]:
    return (int(row.position_id), int(row.yaw), int(row.horizon))


def move_delta(yaw: int, grid_size: float) -> tuple[float, float]:
    yaw = normalize_yaw(yaw)
    if yaw == 0:
        return 0.0, grid_size
    if yaw == 90:
        return grid_size, 0.0
    if yaw == 180:
        return 0.0, -grid_size
    if yaw == 270:
        return -grid_size, 0.0
    raise ValueError(f"Unsupported yaw {yaw}; use 90-degree headings.")


def load_states(scene_dir: Path) -> pd.DataFrame:
    parquet_path = scene_dir / "states.parquet"
    if parquet_path.exists():
        return pd.read_parquet(parquet_path)
    return pd.read_csv(scene_dir / "states.csv")


def build_transition_table(states: pd.DataFrame, cfg: dict) -> dict[tuple, dict[str, tuple[tuple, bool]]]:
    """Build the directed viewpoint graph of Eq. (6) from cached states."""
    grid_size = float(cfg["thor"]["grid_size"])
    rotate_step = int(cfg["thor"]["rotate_step_degrees"])
    horizons = sorted(int(x) for x in cfg["viewpoints"]["camera_horizons"])

    state_set = {state_key(row) for row in states.itertuples(index=False)}
    pos_lookup = {
        (round(float(row.x), 3), round(float(row.z), 3)): int(row.position_id)
        for row in states.drop_duplicates("position_id").itertuples(index=False)
    }

    transitions = {}
    for row in states.itertuples(index=False):
        key = state_key(row)
        position = (round(float(row.x), 3), round(float(row.z), 3))
        action_to_next = {}
        for action in cfg["task"]["actions"]:
            next_key = key
            failed = False
            if action == "RotateLeft":
                candidate = (key[0], normalize_yaw(key[1] - rotate_step), key[2])
                next_key = candidate if candidate in state_set else key
                failed = next_key == key
            elif action == "RotateRight":
                candidate = (key[0], normalize_yaw(key[1] + rotate_step), key[2])
                next_key = candidate if candidate in state_set else key
                failed = next_key == key
            elif action == "LookUp":
                candidate_horizon = key[2] - 30
                candidate = (key[0], key[1], candidate_horizon)
                next_key = candidate if candidate_horizon in horizons and candidate in state_set else key
                failed = next_key == key
            elif action == "LookDown":
                candidate_horizon = key[2] + 30
                candidate = (key[0], key[1], candidate_horizon)
                next_key = candidate if candidate_horizon in horizons and candidate in state_set else key
                failed = next_key == key
            elif action == "MoveAhead":
                dx, dz = move_delta(key[1], grid_size)
                next_pos = (round(position[0] + dx, 3), round(position[1] + dz, 3))
                next_position_id = pos_lookup.get(next_pos)
                candidate = (next_position_id, key[1], key[2]) if next_position_id is not None else None
                next_key = candidate if candidate in state_set else key
                failed = next_key == key
            else:
                failed = True
            action_to_next[action] = (next_key, failed)
        transitions[key] = action_to_next
    return transitions


def shortest_distances_to_success(transitions: dict, success_states: set[tuple]) -> dict[tuple, int]:
    """Compute Eq. (7) distances by reverse graph search.

    These privileged distances are training labels only; test inference never
    queries them.
    """
    reverse = defaultdict(list)
    for src, action_map in transitions.items():
        for next_state, _failed in action_map.values():
            reverse[next_state].append(src)
    distances = {state: INF for state in transitions}
    queue = deque()
    for state in success_states:
        if state in distances:
            distances[state] = 0
            queue.append(state)
    while queue:
        current = queue.popleft()
        for prev in reverse[current]:
            if distances[prev] > distances[current] + 1:
                distances[prev] = distances[current] + 1
                queue.append(prev)
    return distances


def parse_target_list(raw: str) -> list[str]:
    if not isinstance(raw, str) or not raw:
        return []
    return list(json.loads(raw))


def scene_names_for_split(args) -> Iterable[str]:
    if args.scenes:
        yield from args.scenes
        return
    records = read_split_records(args.split, [args.split_name])
    for record in records:
        yield record["scene"]


def main():
    parser = argparse.ArgumentParser(description="Compute multi-step viewpoint teacher values from viewpoint caches.")
    parser.add_argument("--config", default="configs/vaod.yaml")
    parser.add_argument("--split", default="data/splits/scene_split.json")
    parser.add_argument("--split_name", default="val")
    parser.add_argument("--scenes", nargs="*", default=None)
    parser.add_argument("--viewpoint_dir", default="data/viewpoints")
    parser.add_argument("--targets", default="data/raw/target_types.json")
    parser.add_argument("--out_dir", default="data/teacher")
    parser.add_argument("--resume", type=str_to_bool, default=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    target_types = read_target_types(args.targets)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    teacher_path = out_dir / f"{args.split_name}_teacher_values.parquet"
    coverage_path = out_dir / f"{args.split_name}_oracle_coverage.csv"
    if args.resume and teacher_path.exists() and coverage_path.exists():
        print(f"skip existing {teacher_path}")
        return

    all_samples = []
    coverage_rows = []
    for scene in scene_names_for_split(args):
        scene_dir = Path(args.viewpoint_dir) / scene
        if not (scene_dir / "states.parquet").exists() and not (scene_dir / "states.csv").exists():
            print(f"skip {scene}: no viewpoint cache", flush=True)
            continue
        print(f"teacher {scene}", flush=True)
        states = load_states(scene_dir)
        transitions = build_transition_table(states, cfg)
        key_to_state_id = {state_key(row): row.state_id for row in states.itertuples(index=False)}
        state_id_to_key = {v: k for k, v in key_to_state_id.items()}
        clear_visible = read_json(scene_dir / "clear_visible.json")
        clear_target_sets = {
            target: {state_id_to_key[sid] for sid in state_ids if sid in state_id_to_key}
            for target, state_ids in clear_visible.items()
        }

        for target_type in target_types:
            success_states = clear_target_sets.get(target_type, set())
            if not success_states:
                continue
            distances = shortest_distances_to_success(transitions, success_states)
            for horizon in cfg["task"]["horizons"]:
                reachable = sum(1 for d in distances.values() if d <= int(horizon))
                coverage_rows.append({
                    "split": args.split_name,
                    "scene": scene,
                    "target_type": target_type,
                    "horizon": int(horizon),
                    "oracle_success_rate": reachable / max(1, len(distances)),
                    "num_states": len(distances),
                    "num_success_states": len(success_states),
                })
            for row in states.itertuples(index=False):
                key = state_key(row)
                current_distance = distances.get(key, INF)
                for action, (next_key, failed) in transitions[key].items():
                    next_distance = distances.get(next_key, INF)
                    label_value = 0.0 if failed else value_from_distance(next_distance)
                    all_samples.append({
                        "split": args.split_name,
                        "scene": scene,
                        "state_id": row.state_id,
                        "target_type": target_type,
                        "candidate_action": action,
                        "label_value": label_value,
                        "current_distance": int(current_distance) if current_distance < INF else -1,
                        "next_distance": int(next_distance) if next_distance < INF else -1,
                        "success_after_action": bool((not failed) and next_distance == 0),
                        "failed_action": bool(failed),
                        "position_id": int(row.position_id),
                        "yaw": int(row.yaw),
                        "horizon": int(row.horizon),
                    })

    teacher_df = pd.DataFrame(all_samples)
    teacher_df.to_parquet(teacher_path, index=False)
    teacher_df.to_csv(out_dir / f"{args.split_name}_teacher_values.csv", index=False)
    coverage_df = pd.DataFrame(coverage_rows)
    coverage_df.to_csv(coverage_path, index=False)
    print(f"wrote {teacher_path} ({len(teacher_df)} rows)")
    print(f"wrote {coverage_path}")


if __name__ == "__main__":
    main()
