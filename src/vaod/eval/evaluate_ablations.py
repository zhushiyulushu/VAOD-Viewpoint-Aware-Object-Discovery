import argparse
import json
from collections import defaultdict
from pathlib import Path

import joblib
import pandas as pd

from vaod.eval.cache_env import CachedScene, load_episodes, score_learned_scores
from vaod.models.train_sequence_policy import ACTION_ORDER, failure_probability, row_features
from vaod.utils.io import append_jsonl, load_config, refuse_nonempty_jsonl_outputs, str_to_bool
from vaod.utils.seeding import seed_everything


SEQUENCE_STATE_COLUMNS = {
    "step_norm",
    "same_as_last",
    "recent2_action_count",
    "recent4_action_count",
    "inverse_look",
    "candidate_state_seen",
    "candidate_position_seen",
    "visited_state_count_norm",
    "visited_position_count_norm",
}


def existing_episode_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(line)["episode_id"] for line in path.open("r", encoding="utf-8") if line.strip()}


def score_sequence_variant(
    variant: str,
    policy_package: dict,
    ranker_package: dict,
    one_step_package: dict,
    scene_cache: CachedScene,
    key,
    state: dict,
    target_type: str,
    step: int,
    max_steps: int,
    visited: set,
    visited_positions: set,
    history: list[str],
) -> dict[str, float]:
    # Table 3 diagnostic interventions are inference-time masks/replacements
    # applied to frozen models, not fully retrained component-removal studies.
    if variant == "no_graph_teacher_value":
        return score_learned_scores(one_step_package, state, target_type, ACTION_ORDER)
    if variant == "no_self_rollout_scorer":
        return score_learned_scores(ranker_package, state, target_type, ACTION_ORDER)

    if variant == "no_multistep_ranker":
        ranker_scores = {action: 0.0 for action in ACTION_ORDER}
    else:
        ranker_scores = score_learned_scores(ranker_package, state, target_type, ACTION_ORDER)
    rows = []
    for action in ACTION_ORDER:
        next_key, _action_success = scene_cache.step(key, action)
        fail_prob = 0.0 if variant == "vaod_no_failure" else failure_probability(policy_package["failure_model"], state, action)
        row = row_features(
            state=state,
            target_type=target_type,
            action=action,
            ranker_score=ranker_scores[action],
            fail_prob=fail_prob,
            step_index=step,
            max_steps=max_steps,
            visited=visited,
            visited_positions=visited_positions,
            action_history=history,
            candidate_next_key=next_key,
            target_vocab=policy_package.get("target_types", []),
            ranker_scores=ranker_scores,
        )
        if variant == "vaod_no_sequence_state":
            for col in SEQUENCE_STATE_COLUMNS:
                row[col] = 0.0
        rows.append(row)
    x = pd.DataFrame(rows, columns=policy_package["feature_columns"])
    pred = policy_package["model"].predict(x)
    return {action: float(score) for action, score in zip(ACTION_ORDER, pred)}


def run_variant(variant: str, args, cfg: dict, episodes: list[dict], features: pd.DataFrame, packages: dict):
    out_dir = Path(args.out_dir) / variant
    out_dir.mkdir(parents=True, exist_ok=True)
    episode_path = out_dir / "episode_results.jsonl"
    step_path = out_dir / "step_results.jsonl"
    score_path = out_dir / "candidate_scores.jsonl"
    refuse_nonempty_jsonl_outputs([episode_path, step_path, score_path], resume=args.resume)
    done = existing_episode_ids(episode_path) if args.resume else set()
    by_scene = defaultdict(list)
    for ep in episodes:
        if ep["episode_id"] not in done:
            by_scene[ep["scene"]].append(ep)

    for scene_idx, (scene, scene_eps) in enumerate(by_scene.items(), start=1):
        print(f"{variant} scene={scene} ({scene_idx}/{len(by_scene)}) episodes={len(scene_eps)}", flush=True)
        scene_cache = CachedScene(scene, Path(args.viewpoint_dir), features, cfg)
        for episode in scene_eps:
            key = scene_cache.start_key(episode)
            visited = {key}
            visited_positions = {key[0]}
            history = []
            target_type = episode["target_type"]
            first_discovery_step = None

            state = scene_cache.state_record(key)
            ok, object_id, bbox, area_ratio, reason = scene_cache.is_success(key, target_type)
            append_jsonl({
                "policy": variant,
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
                scores = score_sequence_variant(
                    variant,
                    packages["policy_package"],
                    packages["ranker_package"],
                    packages["one_step_package"],
                    scene_cache,
                    key,
                    state,
                    target_type,
                    step,
                    args.max_steps,
                    visited,
                    visited_positions,
                    history,
                )
                action = max(scores, key=scores.get)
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
                    "policy": variant,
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
                "policy": variant,
                "episode_id": episode["episode_id"],
                "scene": episode["scene"],
                "room_type": episode["room_type"],
                "target_type": target_type,
                "success": bool(success),
                "first_discovery_step": first_discovery_step,
                "max_steps": args.max_steps,
                "failure_reason": None if success else "not_clear_visible_within_budget",
            }, episode_path)


def main():
    parser = argparse.ArgumentParser(description="Evaluate VAOD component ablations.")
    parser.add_argument("--config", default="configs/vaod.yaml")
    parser.add_argument("--episodes", default="data/episodes/test_episodes.jsonl")
    parser.add_argument("--viewpoint_dir", default="data/viewpoints")
    parser.add_argument("--features", default="data/features_test/viewpoint_rgb_features_resnet18.parquet")
    parser.add_argument("--policy_model", default="models/final_3seed/seed_42/vaod/vaod_policy.pkl")
    parser.add_argument("--ranker_model", default="models/vaod_base/multistep/vaod_lgbm_h10.pkl")
    parser.add_argument("--one_step_model", default="models/vaod_base/onestep/onestep_lgbm.pkl")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=[
            "no_graph_teacher_value",
            "no_self_rollout_scorer",
            "no_multistep_ranker",
            "vaod_no_failure",
            "vaod_no_sequence_state",
        ],
    )
    parser.add_argument("--out_dir", default="runs/reproduced/ablations/manual_run")
    parser.add_argument("--max_steps", type=int, default=300)
    parser.add_argument("--resume", type=str_to_bool, default=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(int(cfg["project"].get("seed", 42)))
    episodes = load_episodes(args.episodes)
    features = pd.read_parquet(args.features)
    packages = {
        "policy_package": joblib.load(args.policy_model),
        "ranker_package": joblib.load(args.ranker_model),
        "one_step_package": joblib.load(args.one_step_model),
    }
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.out_dir) / "ablation_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    for variant in args.variants:
        run_variant(variant, args, cfg, episodes, features, packages)


if __name__ == "__main__":
    main()
