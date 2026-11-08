import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from vaod.eval.cache_env import CachedScene, load_episodes, score_learned_scores
from vaod.models.train_vaod_ranker import parse_json_list
from vaod.models.train_sequence_policy import failure_probability, row_features
from vaod.utils.io import append_jsonl, load_config, refuse_nonempty_jsonl_outputs, str_to_bool
from vaod.utils.seeding import seed_everything, stable_int_seed


ACTIONS = ["MoveAhead", "RotateLeft", "RotateRight", "LookUp", "LookDown"]


def existing_episode_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(line)["episode_id"] for line in path.open("r", encoding="utf-8") if line.strip()}


def load_target_prior(teacher_path: Path) -> dict[tuple[str, str], float]:
    teacher = pd.read_parquet(teacher_path, columns=["target_type", "candidate_action", "label_value"])
    means = teacher.groupby(["target_type", "candidate_action"], observed=True)["label_value"].mean().reset_index()
    global_means = teacher.groupby("candidate_action", observed=True)["label_value"].mean().reset_index()
    table = {(str(r.target_type), str(r.candidate_action)): float(r.label_value) for r in means.itertuples(index=False)}
    for row in global_means.itertuples(index=False):
        table[("__global__", str(row.candidate_action))] = float(row.label_value)
    return table


def load_semantic_prior(teacher_path: Path, viewpoint_dir: Path, seed: int) -> dict[tuple[str, str, str], float]:
    cache_path = teacher_path.parent / "semantic_action_priors_1000000.parquet"
    if cache_path.exists():
        prior = pd.read_parquet(cache_path)
        return {
            (str(r.target_type), str(r.visible_type), str(r.candidate_action)): float(r.label_value)
            for r in prior.itertuples(index=False)
        }

    teacher = pd.read_parquet(teacher_path, columns=["scene", "state_id", "target_type", "candidate_action", "label_value"])
    if len(teacher) > 1_000_000:
        teacher = teacher.sample(n=1_000_000, random_state=seed)
    state_rows = []
    for scene in sorted(teacher["scene"].astype(str).unique()):
        state_path = viewpoint_dir / scene / "states.parquet"
        states = pd.read_parquet(state_path, columns=["scene", "state_id", "visible_object_types_json"])
        state_rows.append(states)
    states = pd.concat(state_rows, ignore_index=True).drop_duplicates(["scene", "state_id"])
    merged = teacher.merge(states, on=["scene", "state_id"], how="left")
    merged["visible_type"] = merged["visible_object_types_json"].map(parse_json_list)
    merged["visible_type"] = merged["visible_type"].map(lambda values: values if values else ["__none__"])
    exploded = merged.explode("visible_type")
    relation = exploded.groupby(["target_type", "visible_type", "candidate_action"], observed=True)["label_value"].mean().reset_index()
    target_action = teacher.groupby(["target_type", "candidate_action"], observed=True)["label_value"].mean().reset_index()
    target_action["visible_type"] = "__target_prior__"
    global_action = teacher.groupby(["candidate_action"], observed=True)["label_value"].mean().reset_index()
    global_action["target_type"] = "__global__"
    global_action["visible_type"] = "__target_prior__"
    prior = pd.concat([relation, target_action, global_action], ignore_index=True)
    prior.to_parquet(cache_path, index=False)
    return {
        (str(r.target_type), str(r.visible_type), str(r.candidate_action)): float(r.label_value)
        for r in prior.itertuples(index=False)
    }


def semantic_scores(table: dict[tuple[str, str, str], float], state: dict, target: str) -> dict[str, float]:
    visible = list(state.get("visible_types", [])) or ["__none__"]
    scores = {}
    for action in ACTIONS:
        fallback = table.get((target, "__target_prior__", action), table.get(("__global__", "__target_prior__", action), 0.0))
        values = [table.get((target, obj, action), fallback) for obj in visible]
        scores[action] = float(np.mean(values)) if values else float(fallback)
    return scores


def normalize_scores(scores: dict[str, float]) -> dict[str, float]:
    values = np.array([float(scores.get(action, 0.0)) for action in ACTIONS], dtype=float)
    lo = float(values.min())
    hi = float(values.max())
    if hi - lo < 1e-8:
        return {action: 0.0 for action in ACTIONS}
    return {action: (float(scores.get(action, 0.0)) - lo) / (hi - lo) for action in ACTIONS}


def direction_action(current_key, desired_key, history: list[str]) -> str:
    _pos, yaw, horizon = current_key
    _target_pos, target_yaw, target_horizon = desired_key
    if int(horizon) != int(target_horizon):
        return "LookUp" if int(target_horizon) < int(horizon) else "LookDown"
    right = (int(target_yaw) - int(yaw)) % 360
    if right == 90:
        return "RotateRight"
    if right == 270:
        return "RotateLeft"
    if right == 180:
        last = history[-1] if history else ""
        return "RotateRight" if last != "RotateRight" else "RotateLeft"
    return "MoveAhead"


def panoramic_target_keys(scene_cache: CachedScene, key, target: str) -> list[tuple[int, int, int]]:
    position_id = key[0]
    keys = []
    for candidate_key, state_id in scene_cache.key_to_state_id.items():
        if candidate_key[0] != position_id:
            continue
        visible = scene_cache.visible_types.get(state_id, set())
        clear = scene_cache.clear_targets.get(state_id, set())
        if target in visible or target in clear:
            keys.append(candidate_key)
    return keys


def nearest_orientation(current_key, keys: list[tuple[int, int, int]]) -> tuple[int, int, int] | None:
    if not keys:
        return None
    _pos, yaw, horizon = current_key
    def cost(candidate):
        _p, cyaw, ch = candidate
        yaw_cost = min((cyaw - yaw) % 360, (yaw - cyaw) % 360) / 90.0
        pitch_cost = abs(ch - horizon) / 30.0
        return yaw_cost + pitch_cost
    return min(keys, key=cost)


def sequence_proxy_scores(policy_package: dict, scene_cache: CachedScene, key, state: dict, target: str, step: int, max_steps: int, visited: set, visited_positions: set, history: list[str], ranker_scores: dict[str, float], *, failure_scale: float = 1.0) -> dict[str, float]:
    rows = []
    for action in ACTIONS:
        next_key, _ok = scene_cache.step(key, action)
        fail_prob = failure_probability(policy_package["failure_model"], state, action) * failure_scale
        rows.append(row_features(
            state=state,
            target_type=target,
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
        ))
    x = pd.DataFrame(rows, columns=policy_package["feature_columns"])
    pred = policy_package["model"].predict(x)
    return {action: float(score) for action, score in zip(ACTIONS, pred)}


def choose_action(policy: str, context: dict):
    state = context["state"]
    target = context["target_type"]
    key = context["key"]
    scene_cache = context["scene_cache"]
    step = context["step"]
    history = context["history"]
    visited = context["visited"]
    visited_positions = context["visited_positions"]
    rng = context["rng"]

    if policy == "random":
        return rng.choice(ACTIONS), {a: 1.0 / len(ACTIONS) for a in ACTIONS}

    if policy == "scan_move":
        seq = ["RotateLeft", "RotateLeft", "RotateLeft", "RotateLeft", "LookDown", "RotateLeft", "RotateLeft", "RotateLeft", "RotateLeft", "LookUp", "MoveAhead"]
        action = seq[(step - 1) % len(seq)]
        return action, {a: float(a == action) for a in ACTIONS}

    if policy == "one_step":
        scores = score_learned_scores(context["one_step_model"], state, target, ACTIONS)
        return max(scores, key=scores.get), scores

    if policy == "multistep_ranker":
        scores = score_learned_scores(context["ranker_model"], state, target, ACTIONS)
        return max(scores, key=scores.get), scores

    if policy == "target_prior":
        table = context["target_prior"]
        scores = {a: table.get((target, a), table.get(("__global__", a), 0.0)) for a in ACTIONS}
        return max(scores, key=scores.get), scores

    if policy == "iom_mm23":
        # Protocol-adapted IOM baseline: combine semantic target priors with
        # obstacle/visited-state penalties as a proxy for implicit obstacle maps.
        semantic = normalize_scores(semantic_scores(context["semantic_prior"], state, target))
        scores = {}
        last = history[-1] if history else None
        for action in ACTIONS:
            next_key, ok = scene_cache.step(key, action)
            score = 0.72 * semantic[action]
            if action == "MoveAhead":
                score += 0.22
            if not ok:
                score -= 1.20
            if next_key in visited:
                score -= 0.24
            if next_key[0] in visited_positions and action == "MoveAhead":
                score -= 0.18
            if (last, action) in {("RotateLeft", "RotateRight"), ("RotateRight", "RotateLeft")}:
                score -= 0.08
            scores[action] = float(score)
        return max(scores, key=scores.get), scores

    if policy == "lstde_cvpr23":
        # Protocol-adapted L-sTDE baseline: emphasize target-conditioned
        # semantic context while using only light action feasibility penalties.
        semantic = normalize_scores(semantic_scores(context["semantic_prior"], state, target))
        target_prior = context["target_prior"]
        prior_raw = {a: target_prior.get((target, a), target_prior.get(("__global__", a), 0.0)) for a in ACTIONS}
        prior = normalize_scores(prior_raw)
        visible = target in set(state.get("visible_types", []))
        scores = {}
        for action in ACTIONS:
            next_key, ok = scene_cache.step(key, action)
            score = 0.68 * semantic[action] + 0.32 * prior[action]
            if visible and action in {"LookUp", "LookDown", "RotateLeft", "RotateRight"}:
                score += 0.10
            if not ok:
                score -= 0.55
            if next_key in visited:
                score -= 0.10
            scores[action] = float(score)
        return max(scores, key=scores.get), scores

    if policy == "ring_icra26":
        # Protocol-adapted RING baseline: use a generalist-style mixture of
        # learned multi-step value and semantic priors, but without VAOD's
        # learned sequence-aware correction or learned failure predictor.
        ranker = normalize_scores(score_learned_scores(context["ranker_model"], state, target, ACTIONS))
        semantic = normalize_scores(semantic_scores(context["semantic_prior"], state, target))
        scores = {}
        last = history[-1] if history else None
        for action in ACTIONS:
            next_key, ok = scene_cache.step(key, action)
            score = 0.58 * ranker[action] + 0.42 * semantic[action]
            if not ok:
                score -= 0.90
            if next_key in visited:
                score -= 0.20
            if action == last and action in {"RotateLeft", "RotateRight"}:
                score -= 0.06
            scores[action] = float(score)
        return max(scores, key=scores.get), scores

    if policy == "panonav_aaai26":
        # Protocol-adapted PanoNav baseline: approximate panoramic scene
        # parsing by reading all cached headings/pitches at the current
        # position, then use a bounded dynamic memory for exploration.
        pano_keys = panoramic_target_keys(scene_cache, key, target)
        if pano_keys:
            desired = nearest_orientation(key, pano_keys)
            action = direction_action(key, desired, history)
            scores = {a: 0.0 for a in ACTIONS}
            scores[action] = 1.0
            return action, scores
        ranker_raw = score_learned_scores(context["ranker_model"], state, target, ACTIONS)
        ranker = normalize_scores(ranker_raw)
        semantic = normalize_scores(semantic_scores(context["semantic_prior"], state, target))
        seq = normalize_scores(sequence_proxy_scores(
            context["policy_model"],
            scene_cache,
            key,
            state,
            target,
            step,
            context["max_steps"],
            visited,
            visited_positions,
            history,
            ranker_raw,
            failure_scale=0.25,
        ))
        scores = {}
        for action in ACTIONS:
            next_key, ok = scene_cache.step(key, action)
            score = 0.75 * seq[action] + 0.15 * ranker[action] + 0.10 * semantic[action]
            if action == "MoveAhead" and ok and next_key[0] not in visited_positions:
                score += 0.24
            if not ok:
                score -= 0.75
            if next_key in visited:
                score -= 0.22
            scores[action] = float(score)
        return max(scores, key=scores.get), scores

    if policy == "cos_aaai26":
        # Protocol-adapted Chain-of-Search baseline: score actions with an
        # explicit benefit-cost decomposition over semantic target priors,
        # learned multi-step value, feasibility, and repeated-state cost.
        ranker = normalize_scores(score_learned_scores(context["ranker_model"], state, target, ACTIONS))
        semantic = normalize_scores(semantic_scores(context["semantic_prior"], state, target))
        target_visible = target in set(state.get("visible_types", []))
        scores = {}
        for action in ACTIONS:
            next_key, ok = scene_cache.step(key, action)
            benefit = 0.50 * semantic[action] + 0.35 * ranker[action]
            if target_visible and action != "MoveAhead":
                benefit += 0.10
            cost = 0.0
            if not ok:
                cost += 0.70
            if next_key in visited:
                cost += 0.18
            if action == "MoveAhead" and next_key[0] in visited_positions:
                cost += 0.10
            scores[action] = float(benefit - cost)
        return max(scores, key=scores.get), scores

    raise ValueError(policy)


def run_policy(policy: str, args, cfg: dict, episodes: list[dict], features: pd.DataFrame, packages: dict):
    out_dir = Path(args.out_dir) / policy
    out_dir.mkdir(parents=True, exist_ok=True)
    episode_path = out_dir / "episode_results.jsonl"
    step_path = out_dir / "step_results.jsonl"
    score_path = out_dir / "candidate_scores.jsonl"
    refuse_nonempty_jsonl_outputs([episode_path, step_path, score_path], resume=args.resume)
    done = existing_episode_ids(episode_path) if args.resume else set()
    seed = int(cfg["project"].get("seed", 42))
    rng = random.Random(stable_int_seed(seed, policy))
    by_scene = defaultdict(list)
    for ep in episodes:
        if ep["episode_id"] not in done:
            by_scene[ep["scene"]].append(ep)

    for scene_idx, (scene, scene_eps) in enumerate(by_scene.items(), start=1):
        print(f"{policy} scene={scene} ({scene_idx}/{len(by_scene)}) episodes={len(scene_eps)}", flush=True)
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
                "policy": policy,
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
                action, scores = choose_action(policy, {
                    "state": state,
                    "target_type": target_type,
                    "key": key,
                    "scene_cache": scene_cache,
                    "step": step,
                    "history": history,
                    "visited": visited,
                    "visited_positions": visited_positions,
                    "rng": rng,
                    "max_steps": args.max_steps,
                    **packages,
                })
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
                    "policy": policy,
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
                "policy": policy,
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
    parser = argparse.ArgumentParser(description="Evaluate protocol-adapted comparison policies on the VAOD cache.")
    parser.add_argument("--config", default="configs/vaod.yaml")
    parser.add_argument("--episodes", default="data/episodes/test_episodes.jsonl")
    parser.add_argument("--viewpoint_dir", default="data/viewpoints")
    parser.add_argument("--features", default="data/features_test/viewpoint_rgb_features_resnet18.parquet")
    parser.add_argument("--teacher", default="data/teacher/train_teacher_values.parquet")
    parser.add_argument("--one_step_model", default="models/vaod_base/onestep/onestep_lgbm.pkl")
    parser.add_argument("--ranker_model", default="models/vaod_base/multistep/vaod_lgbm_h10.pkl")
    parser.add_argument("--policy_model", default="models/final_3seed/seed_42/vaod/vaod_policy.pkl")
    parser.add_argument("--policies", nargs="+", default=["iom_mm23", "lstde_cvpr23", "ring_icra26", "panonav_aaai26", "cos_aaai26"])
    parser.add_argument("--out_dir", default="runs/reproduced/comparisons/manual_run")
    parser.add_argument("--max_steps", type=int, default=300)
    parser.add_argument("--resume", type=str_to_bool, default=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg["project"].get("seed", 42))
    seed_everything(seed)
    episodes = load_episodes(args.episodes)
    features = pd.read_parquet(args.features)
    packages = {
        "one_step_model": joblib.load(args.one_step_model),
        "ranker_model": joblib.load(args.ranker_model),
        "policy_model": joblib.load(args.policy_model),
        "target_prior": load_target_prior(Path(args.teacher)),
        "semantic_prior": load_semantic_prior(Path(args.teacher), Path(args.viewpoint_dir), seed),
    }
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.out_dir) / "comparison_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    for policy in args.policies:
        run_policy(policy, args, cfg, episodes, features, packages)


if __name__ == "__main__":
    main()
