import argparse
from collections import defaultdict
from pathlib import Path

import pandas as pd

from vaod.eval.cache_env import CachedScene, load_episodes
from vaod.teacher.compute_teacher_values import INF, shortest_distances_to_success, value_from_distance
from vaod.utils.io import load_config, str_to_bool


def best_oracle_action(transitions: dict, distances: dict, key: tuple[int, int, int], actions: list[str]) -> tuple[str | None, tuple[int, int, int] | None]:
    best_action = None
    best_key = None
    best_distance = INF
    for action in actions:
        next_key, failed = transitions[key][action]
        if failed:
            continue
        distance = distances.get(next_key, INF)
        if distance < best_distance:
            best_action = action
            best_key = next_key
            best_distance = distance
    return best_action, best_key


def main():
    parser = argparse.ArgumentParser(description="Compute teacher values on oracle trajectories from sampled episodes.")
    parser.add_argument("--config", default="configs/vaod.yaml")
    parser.add_argument("--episodes", required=True)
    parser.add_argument("--viewpoint_dir", required=True)
    parser.add_argument("--features", required=True, help="Only scene/state_id columns are needed; keeps CachedScene construction shared.")
    parser.add_argument("--out_parquet", required=True)
    parser.add_argument("--out_csv", default=None)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--resume", type=str_to_bool, default=False)
    args = parser.parse_args()

    out_path = Path(args.out_parquet)
    if args.resume and out_path.exists():
        print(f"skip existing {out_path}")
        return

    cfg = load_config(args.config)
    actions = list(cfg["task"]["actions"])
    max_steps = args.max_steps or int(cfg["task"].get("max_steps", 30))
    features = pd.read_parquet(args.features, columns=["scene", "state_id"])
    episodes = load_episodes(args.episodes)
    by_scene = defaultdict(list)
    for episode in episodes:
        by_scene[episode["scene"]].append(episode)

    rows = []
    for scene_index, (scene, scene_episodes) in enumerate(by_scene.items(), start=1):
        print(f"episode teacher {scene} ({scene_index}/{len(by_scene)})", flush=True)
        scene_cache = CachedScene(scene, Path(args.viewpoint_dir), features, cfg)
        distance_cache: dict[str, dict] = {}
        for ep_index, episode in enumerate(scene_episodes, start=1):
            target_type = episode["target_type"]
            if target_type not in distance_cache:
                success_states = {
                    scene_cache.state_id_to_key[state_id]
                    for state_id, targets in scene_cache.clear_targets.items()
                    if target_type in targets and state_id in scene_cache.state_id_to_key
                }
                distance_cache[target_type] = shortest_distances_to_success(scene_cache.transitions, success_states) if success_states else {}
            distances = distance_cache[target_type]
            key = scene_cache.start_key(episode)
            visited = {key}
            for step in range(max_steps):
                state_id = scene_cache.key_to_state_id[key]
                current_distance = distances.get(key, INF)
                if current_distance == 0:
                    break
                for action in actions:
                    next_key, failed = scene_cache.transitions[key][action]
                    next_distance = distances.get(next_key, INF)
                    rows.append({
                        "split": episode.get("split", "train"),
                        "episode_id": episode["episode_id"],
                        "scene": scene,
                        "state_id": state_id,
                        "target_type": target_type,
                        "candidate_action": action,
                        "label_value": 0.0 if failed else value_from_distance(next_distance),
                        "current_distance": int(current_distance) if current_distance < INF else -1,
                        "next_distance": int(next_distance) if next_distance < INF else -1,
                        "success_after_action": bool((not failed) and next_distance == 0),
                        "failed_action": bool(failed),
                        "step_index": int(step),
                        "position_id": int(key[0]),
                        "yaw": int(key[1]),
                        "horizon": int(key[2]),
                    })
                action, next_key = best_oracle_action(scene_cache.transitions, distances, key, actions)
                if action is None or next_key is None or next_key in visited:
                    break
                key = next_key
                visited.add(key)
            if ep_index % 50 == 0:
                print(f"  {scene}: {ep_index}/{len(scene_episodes)} episodes", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_parquet(out_path, index=False)
    if args.out_csv:
        df.to_csv(args.out_csv, index=False)
    print(f"wrote {out_path} ({len(df)} rows)")


if __name__ == "__main__":
    main()
