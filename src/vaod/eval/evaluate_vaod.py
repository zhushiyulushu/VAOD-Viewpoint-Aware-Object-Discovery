import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from vaod.eval.cache_env import CachedScene, load_episodes, score_learned_scores
from vaod.models.train_sequence_policy import ACTION_ORDER, failure_probability, row_features, score_sequence_actions
from vaod.utils.io import append_jsonl, load_config, refuse_nonempty_jsonl_outputs, str_to_bool
from vaod.utils.seeding import seed_everything


def existing_episode_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                ids.add(json.loads(line)["episode_id"])
    return ids


def choose_action(policy_package: dict, ranker_package: dict, scene_cache: CachedScene, key, state: dict, target_type: str, step: int, max_steps: int, visited: set, visited_positions: set, history: list[str]):
    scored = score_sequence_actions(policy_package, ranker_package, policy_package["failure_model"], scene_cache, key, state, target_type, step, max_steps, visited, visited_positions, history)
    return max(scored, key=scored.get), scored


def run(args):
    """Run frozen VAOD evaluation under the paper protocol.

    Success uses the cached clear-visible criterion from Eq. (2). The episode
    denominator is never filtered during evaluation; fixed test episodes without
    a qualifying clear-view state remain failures within Success@K/PMean@K.
    """
    cfg = load_config(args.config)
    cfg["project"]["name"] = "VAOD"
    seed = int(cfg["project"].get("seed", 42))
    seed_everything(seed)
    episodes = load_episodes(args.episodes)
    features = pd.read_parquet(args.features)
    ranker_package = joblib.load(args.ranker_model)
    policy_package = joblib.load(args.policy_model)
    out_dir = Path(args.out_dir)
    policy_dir = out_dir / "vaod"
    policy_dir.mkdir(parents=True, exist_ok=True)
    episode_path = policy_dir / "episode_results.jsonl"
    step_path = policy_dir / "step_results.jsonl"
    score_path = policy_dir / "candidate_scores.jsonl"
    refuse_nonempty_jsonl_outputs([episode_path, step_path, score_path], resume=args.resume)
    done = existing_episode_ids(episode_path) if args.resume else set()
    by_scene = defaultdict(list)
    for ep in episodes:
        if ep["episode_id"] not in done:
            by_scene[ep["scene"]].append(ep)
    random.seed(seed)
    for scene_idx, (scene, scene_eps) in enumerate(by_scene.items(), start=1):
        print(f"VAOD eval scene={scene} ({scene_idx}/{len(by_scene)}) episodes={len(scene_eps)}", flush=True)
        scene_cache = CachedScene(scene, Path(args.viewpoint_dir), features, cfg)
        for ep_idx, episode in enumerate(scene_eps, start=1):
            key = scene_cache.start_key(episode)
            visited = {key}
            visited_positions = {key[0]}
            history = []
            first_discovery_step = None
            target_type = episode["target_type"]
            state = scene_cache.state_record(key)
            ok, object_id, bbox, area_ratio, reason = scene_cache.is_success(key, target_type)
            append_jsonl({
                "policy": "vaod",
                "episode_id": episode["episode_id"],
                "scene": episode["scene"],
                "room_type": episode["room_type"],
                "target_type": target_type,
                "step": 0,
                "action": "START",
                "lastActionSuccess": True,
                "agent": state["agent"],
                "clear_visible": bool(ok),
                "object_id": object_id,
                "bbox": bbox,
                "area_ratio": area_ratio,
                "reason": reason,
                "rgb_path": state["rgb_path"],
                "state_id": state["state_id"],
            }, step_path)
            if ok:
                first_discovery_step = 0
            for step in range(1, args.max_steps + 1):
                if first_discovery_step is not None:
                    break
                state = scene_cache.state_record(key)
                action, scores = choose_action(policy_package, ranker_package, scene_cache, key, state, target_type, step, args.max_steps, visited, visited_positions, history)
                append_jsonl({
                    "episode_id": episode["episode_id"],
                    "step": step,
                    "scene": episode["scene"],
                    "target_type": target_type,
                    "state_id": state["state_id"],
                    "scores": scores,
                }, score_path)
                key, action_success = scene_cache.step(key, action)
                visited.add(key)
                visited_positions.add(key[0])
                history.append(action)
                state = scene_cache.state_record(key)
                ok, object_id, bbox, area_ratio, reason = scene_cache.is_success(key, target_type)
                append_jsonl({
                    "policy": "vaod",
                    "episode_id": episode["episode_id"],
                    "scene": episode["scene"],
                    "room_type": episode["room_type"],
                    "target_type": target_type,
                    "step": step,
                    "action": action,
                    "lastActionSuccess": bool(action_success),
                    "agent": state["agent"],
                    "clear_visible": bool(ok),
                    "object_id": object_id,
                    "bbox": bbox,
                    "area_ratio": area_ratio,
                    "reason": reason,
                    "rgb_path": state["rgb_path"],
                    "state_id": state["state_id"],
                }, step_path)
                if ok:
                    first_discovery_step = step
            success = first_discovery_step is not None and first_discovery_step <= args.max_steps
            append_jsonl({
                "policy": "vaod",
                "episode_id": episode["episode_id"],
                "scene": episode["scene"],
                "room_type": episode["room_type"],
                "target_type": target_type,
                "success": bool(success),
                "first_discovery_step": first_discovery_step,
                "max_steps": args.max_steps,
                "failure_reason": None if success else "not_clear_visible_within_budget",
            }, episode_path)
            if ep_idx % 50 == 0:
                print(f"  {scene}: {ep_idx}/{len(scene_eps)}", flush=True)
    (out_dir / "vaod_eval_config.json").write_text(json.dumps({
        "method": "VAOD",
        "episodes": args.episodes,
        "policy_model": args.policy_model,
        "ranker_model": args.ranker_model,
        "max_steps": args.max_steps,
    }, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Evaluate learned VAOD sequence policy on cached viewpoint graphs.")
    parser.add_argument("--config", default="configs/vaod.yaml")
    parser.add_argument("--episodes", required=True)
    parser.add_argument("--viewpoint_dir", default="data/viewpoints")
    parser.add_argument("--features", required=True)
    parser.add_argument("--ranker_model", default="models/vaod_base/multistep/vaod_lgbm_h10.pkl")
    parser.add_argument("--policy_model", default="models/final_3seed/seed_42/vaod/vaod_policy.pkl")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--max_steps", type=int, default=300)
    parser.add_argument("--resume", type=str_to_bool, default=True)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
