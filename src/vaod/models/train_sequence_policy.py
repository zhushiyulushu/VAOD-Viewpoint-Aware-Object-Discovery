import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import train_test_split

from vaod.eval.cache_env import CachedScene, load_episodes, load_model_package, score_learned_scores
from vaod.models.train_vaod_ranker import parse_json_list
from vaod.utils.io import load_config, refuse_existing_model_outputs
from vaod.utils.seeding import seed_everything


ACTION_ORDER = ["MoveAhead", "RotateLeft", "RotateRight", "LookUp", "LookDown"]


def continuous_value(next_distance: int, failed: bool, horizon: int) -> float:
    if failed or next_distance < 0 or next_distance > horizon:
        return 0.0
    return float(horizon + 1 - next_distance) / float(horizon + 1)


def action_type_features(action: str) -> dict[str, float]:
    return {
        "is_move": float(action == "MoveAhead"),
        "is_rotate": float(action in {"RotateLeft", "RotateRight"}),
        "is_look": float(action in {"LookUp", "LookDown"}),
        "is_rotate_left": float(action == "RotateLeft"),
        "is_rotate_right": float(action == "RotateRight"),
        "is_look_up": float(action == "LookUp"),
        "is_look_down": float(action == "LookDown"),
    }


def make_tabular_model(kind: str, task: str, seed: int):
    if kind == "lightgbm":
        # Eq. (10) uses a LightGBM failure classifier; Eqs. (11)-(12) use a
        # LightGBM sequence-aware action scorer. ExtraTrees is allowed only when
        # requested explicitly as a non-paper diagnostic mode.
        try:
            if task == "classification":
                from lightgbm import LGBMClassifier

                return LGBMClassifier(
                    n_estimators=500,
                    learning_rate=0.04,
                    num_leaves=63,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    random_state=seed,
                    deterministic=True,
                    n_jobs=-1,
                    force_col_wise=True,
                )
            from lightgbm import LGBMRegressor
        except Exception as exc:  # pragma: no cover - environment dependent
            raise RuntimeError("LightGBM is required for the paper VAOD sequence-policy path") from exc
        return LGBMRegressor(
            n_estimators=800,
            learning_rate=0.035,
            num_leaves=63,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=seed,
            deterministic=True,
            n_jobs=-1,
            force_col_wise=True,
        )
    if kind != "extra_trees":
        raise ValueError(f"Unknown model kind {kind}")
    if task == "classification":
        return ExtraTreesClassifier(n_estimators=300, random_state=seed, n_jobs=-1, min_samples_leaf=2)
    return ExtraTreesRegressor(n_estimators=300, random_state=seed, n_jobs=-1, min_samples_leaf=2)


def load_state_semantics(viewpoint_dir: Path, scenes: list[str]) -> pd.DataFrame:
    rows = []
    for scene in sorted(set(scenes)):
        p = viewpoint_dir / scene / "states.parquet"
        df = pd.read_parquet(p, columns=["scene", "state_id", "visible_object_types_json", "clear_visible_targets_json"])
        rows.append(df)
    return pd.concat(rows, ignore_index=True).drop_duplicates(["scene", "state_id"])


def build_failure_training_frame(teacher: pd.DataFrame, features: pd.DataFrame, viewpoint_dir: Path, seed: int, max_rows: int):
    base = teacher[["scene", "state_id", "candidate_action", "failed_action", "position_id", "yaw", "horizon"]].drop_duplicates()
    if max_rows > 0 and len(base) > max_rows:
        base = base.sample(n=max_rows, random_state=seed)
    merged = base.merge(features, on=["scene", "state_id"], how="inner")
    state_sem = load_state_semantics(viewpoint_dir, merged["scene"].astype(str).unique().tolist())
    merged = merged.merge(state_sem, on=["scene", "state_id"], how="left")
    visible_lists = merged["visible_object_types_json"].fillna("[]").map(parse_json_list)
    x = pd.DataFrame({
        "yaw_sin": np.sin(np.deg2rad(merged["yaw"].astype(float))),
        "yaw_cos": np.cos(np.deg2rad(merged["yaw"].astype(float))),
        "horizon_norm": merged["horizon"].astype(float) / 90.0,
        "num_visible_types_norm": visible_lists.map(len).astype(float) / 40.0,
    })
    for action in ACTION_ORDER:
        x[f"action_{action}"] = (merged["candidate_action"].astype(str) == action).astype(float)
    rgb_cols = [c for c in merged.columns if c.startswith("f") and c[1:].isdigit()]
    # Keep failure learning lightweight; the first 64 ResNet dimensions are enough
    # to provide visual context without making this module dominate training cost.
    x = pd.concat([merged[rgb_cols[:64]].reset_index(drop=True), x.reset_index(drop=True)], axis=1)
    y = merged["failed_action"].astype(int)
    return x, y


def train_failure_model(args, cfg, teacher: pd.DataFrame, features: pd.DataFrame):
    seed = int(cfg["project"].get("seed", 42))
    x, y = build_failure_training_frame(teacher, features, Path(args.viewpoint_dir), seed, args.max_failure_rows)
    x_train, x_dev, y_train, y_dev = train_test_split(x, y, test_size=0.1, random_state=seed, stratify=y)
    model = make_tabular_model(args.model, "classification", seed)
    model.fit(x_train, y_train)
    prob = model.predict_proba(x_dev)[:, 1] if hasattr(model, "predict_proba") else model.predict(x_dev)
    report = {
        "module": "learned_collision_predictor",
        "model": args.model,
        "seed": seed,
        "num_rows": int(len(x)),
        "num_features": int(x.shape[1]),
        "dev_auc": float(roc_auc_score(y_dev, prob)) if y_dev.nunique() > 1 else None,
        "positive_rate": float(y.mean()),
    }
    return {"model": model, "feature_columns": list(x.columns), "report": report}, report


def failure_probability(package: dict, state: dict, action: str) -> float:
    feature_row = state["feature"]
    visible_types = set(state.get("visible_types", []))
    row = {col: 0.0 for col in package["feature_columns"]}
    for col in row:
        if col.startswith("f") and col in feature_row:
            row[col] = float(feature_row[col])
    row["yaw_sin"] = float(np.sin(np.deg2rad(int(state["yaw"]))))
    row["yaw_cos"] = float(np.cos(np.deg2rad(int(state["yaw"]))))
    row["horizon_norm"] = float(int(state["horizon"])) / 90.0
    row["num_visible_types_norm"] = float(len(visible_types)) / 40.0
    for a in ACTION_ORDER:
        key = f"action_{a}"
        if key in row:
            row[key] = float(action == a)
    x = pd.DataFrame([row], columns=package["feature_columns"])
    model = package["model"]
    return float(model.predict_proba(x)[0, 1]) if hasattr(model, "predict_proba") else float(model.predict(x)[0])


def row_features(
    *,
    state: dict,
    target_type: str,
    action: str,
    ranker_score: float,
    fail_prob: float,
    step_index: int,
    max_steps: int,
    visited: set[tuple[int, int, int]],
    visited_positions: set[int],
    action_history: list[str],
    candidate_next_key: tuple[int, int, int],
    target_vocab: list[str] | None = None,
    ranker_scores: dict[str, float] | None = None,
):
    visible_types = set(state.get("visible_types", []))
    clear_targets = set(state.get("clear_targets", []))
    recent2 = action_history[-2:]
    recent4 = action_history[-4:]
    last_action = action_history[-1] if action_history else ""
    inverse_look = (last_action, action) in {("LookDown", "LookUp"), ("LookUp", "LookDown")}
    if ranker_scores:
        score_values = np.array([float(ranker_scores.get(a, 0.0)) for a in ACTION_ORDER], dtype=float)
        sorted_scores = sorted(score_values, reverse=True)
        ranker_max = float(score_values.max())
        ranker_mean = float(score_values.mean())
        ranker_std = float(score_values.std())
        ranker_gap_to_best = ranker_max - float(ranker_score)
        ranker_top_gap = float(sorted_scores[0] - sorted_scores[1]) if len(sorted_scores) > 1 else 0.0
        rank_position = sorted(ACTION_ORDER, key=lambda a: float(ranker_scores.get(a, 0.0)), reverse=True).index(action)
    else:
        ranker_max = float(ranker_score)
        ranker_mean = float(ranker_score)
        ranker_std = 0.0
        ranker_gap_to_best = 0.0
        ranker_top_gap = 0.0
        rank_position = 0
    # Candidate successor keys are used only for visited-state/position
    # features. The scorer does not read successor RGB, top-down maps, target
    # coordinates, teacher distances, or oracle shortest paths at test time.
    data = {
        "ranker_score": float(ranker_score),
        "ranker_gap_to_best": float(ranker_gap_to_best),
        "ranker_top_gap": float(ranker_top_gap),
        "ranker_score_minus_mean": float(ranker_score) - float(ranker_mean),
        "ranker_score_std": float(ranker_std),
        "ranker_rank_norm": float(rank_position) / float(max(1, len(ACTION_ORDER) - 1)),
        "failure_probability": float(fail_prob),
        "step_norm": float(step_index) / float(max(1, max_steps)),
        "yaw_sin": float(np.sin(np.deg2rad(int(state["yaw"])))),
        "yaw_cos": float(np.cos(np.deg2rad(int(state["yaw"])))),
        "horizon_norm": float(int(state["horizon"])) / 90.0,
        "num_visible_types_norm": float(len(visible_types)) / 40.0,
        "target_visible_now": float(target_type in visible_types),
        "target_clear_now": float(target_type in clear_targets),
        "same_as_last": float(action == last_action),
        "recent2_action_count": float(recent2.count(action)) / 2.0,
        "recent4_action_count": float(recent4.count(action)) / 4.0,
        "inverse_look": float(inverse_look),
        "candidate_state_seen": float(candidate_next_key in visited),
        "candidate_position_seen": float(candidate_next_key[0] in visited_positions),
        "visited_state_count_norm": min(float(len(visited)) / 120.0, 1.0),
        "visited_position_count_norm": min(float(len(visited_positions)) / 40.0, 1.0),
    }
    for target in target_vocab or []:
        data[f"target__{target}"] = float(target_type == target)
    data.update(action_type_features(action))
    return data


def score_sequence_actions(policy_package: dict, ranker_package: dict, failure_package: dict, scene_cache: CachedScene, key, state: dict, target_type: str, step: int, max_steps: int, visited: set, visited_positions: set, history: list[str]) -> dict[str, float]:
    ranker_scores = score_learned_scores(ranker_package, state, target_type, ACTION_ORDER)
    rows = []
    for action in ACTION_ORDER:
        next_key, _action_success = scene_cache.step(key, action)
        fail_prob = failure_probability(failure_package, state, action)
        rows.append(row_features(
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
        ))
    x = pd.DataFrame(rows, columns=policy_package["feature_columns"])
    pred = policy_package["model"].predict(x)
    return {action: float(score) for action, score in zip(ACTION_ORDER, pred)}


def teacher_lookup_table(teacher: pd.DataFrame) -> dict[tuple[str, str, str], tuple[int, bool]]:
    return {
        (str(r.scene), str(r.state_id), str(r.target_type), str(r.candidate_action)): (int(r.next_distance), bool(r.failed_action))
        for r in teacher[["scene", "state_id", "target_type", "candidate_action", "next_distance", "failed_action"]].itertuples(index=False)
    }


def generate_sequence_rows(args, cfg, teacher: pd.DataFrame, features: pd.DataFrame, ranker_package: dict, failure_package: dict):
    """Generate training rows for Eqs. (11)-(12) with DAgger-like self-rollout.

    With `--oracle_action_mixture 0.08`, most rollout actions come from the
    behavior policy while a small fraction samples teacher-best actions. The
    final paper seeds are 7, 42, and 99; the base ranker is shared, while the
    sequence scorer and embedded failure predictor are seed-specific.
    """
    rng = random.Random(int(cfg["project"].get("seed", 42)))
    episodes = load_episodes(args.train_episodes)
    if args.max_train_episodes > 0:
        episodes = rng.sample(episodes, min(args.max_train_episodes, len(episodes)))
    lookup = teacher_lookup_table(teacher)
    behavior_package = joblib.load(args.behavior_policy_model) if args.behavior_policy_model else None
    rows = []
    labels = []
    target_vocab = sorted(teacher["target_type"].astype(str).unique().tolist())
    by_scene = defaultdict(list)
    for ep in episodes:
        by_scene[ep["scene"]].append(ep)

    for scene_idx, (scene, scene_eps) in enumerate(by_scene.items(), start=1):
        print(f"sequence data scene={scene} ({scene_idx}/{len(by_scene)}) episodes={len(scene_eps)}", flush=True)
        scene_cache = CachedScene(scene, Path(args.viewpoint_dir), features, cfg)
        for ep in scene_eps:
            key = scene_cache.start_key(ep)
            visited = {key}
            visited_positions = {key[0]}
            history = []
            target_type = ep["target_type"]
            for step in range(1, args.train_rollout_steps + 1):
                ok, *_ = scene_cache.is_success(key, target_type)
                if ok:
                    break
                state = scene_cache.state_record(key)
                ranker_scores = score_learned_scores(ranker_package, state, target_type, ACTION_ORDER)
                action_values = {}
                for action in ACTION_ORDER:
                    next_key, action_success = scene_cache.step(key, action)
                    fail_prob = failure_probability(failure_package, state, action)
                    rows.append(row_features(
                        state=state,
                        target_type=target_type,
                        action=action,
                        ranker_score=ranker_scores[action],
                        fail_prob=fail_prob,
                        step_index=step,
                        max_steps=args.eval_budget,
                        visited=visited,
                        visited_positions=visited_positions,
                        action_history=history,
                        candidate_next_key=next_key,
                        target_vocab=target_vocab,
                        ranker_scores=ranker_scores,
                    ))
                    next_distance, failed = lookup.get((scene, state["state_id"], target_type, action), (-1, True))
                    label = continuous_value(next_distance, failed, args.teacher_horizon)
                    if next_key in visited and next_distance != 0:
                        label = 0.0
                    labels.append(label)
                    action_values[action] = label
                best_value = max(action_values.values())
                best_actions = [a for a, v in action_values.items() if v == best_value]
                if best_value <= 0.0:
                    break
                if behavior_package is not None and rng.random() >= args.oracle_action_mixture:
                    policy_scores = score_sequence_actions(
                        behavior_package,
                        ranker_package,
                        failure_package,
                        scene_cache,
                        key,
                        state,
                        target_type,
                        step,
                        args.eval_budget,
                        visited,
                        visited_positions,
                        history,
                    )
                    action = max(policy_scores, key=policy_scores.get)
                else:
                    action = rng.choice(best_actions)
                key, _success = scene_cache.step(key, action)
                visited.add(key)
                visited_positions.add(key[0])
                history.append(action)
    frame = pd.DataFrame(rows)
    y = pd.Series(labels, dtype=float)
    return frame, y


def train_sequence_model(args):
    refuse_existing_model_outputs([args.out_model, args.out_report], input_paths=[args.ranker_model, args.behavior_policy_model])
    cfg = load_config(args.config)
    cfg["project"]["name"] = "VAOD"
    seed = int(cfg["project"].get("seed", 42))
    seed_everything(seed)
    teacher = pd.read_parquet(args.teacher, columns=[
        "scene", "state_id", "target_type", "candidate_action", "next_distance",
        "failed_action", "position_id", "yaw", "horizon",
    ])
    features = pd.read_parquet(args.features)
    ranker_package = load_model_package(Path(args.ranker_model))
    failure_package, failure_report = train_failure_model(args, cfg, teacher, features)
    target_vocab = sorted(teacher["target_type"].astype(str).unique().tolist())
    x, y = generate_sequence_rows(args, cfg, teacher, features, ranker_package, failure_package)
    x_train, x_dev, y_train, y_dev = train_test_split(x, y, test_size=0.1, random_state=seed)
    model = make_tabular_model(args.model, "regression", seed)
    model.fit(x_train, y_train)
    pred = model.predict(x_dev)
    report = {
        "method": "VAOD",
        "module": "learned_sequence_action_scorer",
        "model": args.model,
        "seed": seed,
        "num_rows": int(len(x)),
        "num_features": int(x.shape[1]),
        "num_train_episodes": int(args.max_train_episodes if args.max_train_episodes > 0 else len(load_episodes(args.train_episodes))),
        "teacher_horizon": int(args.teacher_horizon),
        "eval_budget": int(args.eval_budget),
        "dev_mae": float(mean_absolute_error(y_dev, pred)),
        "dev_rmse": float(mean_squared_error(y_dev, pred) ** 0.5),
        "dev_r2": float(r2_score(y_dev, pred)),
        "failure_model": failure_report,
        "learned_policy_inputs": list(x.columns),
        "target_types": target_vocab,
        "note": "No fixed rollout coefficients are used by this model; action-score weights are fitted from train scenes.",
    }
    package = {
        "method": "VAOD",
        "model": model,
        "feature_columns": list(x.columns),
        "seed": seed,
        "target_types": target_vocab,
        "report": report,
        "failure_model": failure_package,
        "ranker_model": str(args.ranker_model),
    }
    out_model = Path(args.out_model)
    out_model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(package, out_model)
    out_report = Path(args.out_report)
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Train the fully learnable VAOD sequence-aware action scorer.")
    parser.add_argument("--config", default="configs/vaod.yaml")
    parser.add_argument("--teacher", default="data/teacher/train_teacher_values.parquet")
    parser.add_argument("--features", default="data/features/viewpoint_rgb_features_resnet18.parquet")
    parser.add_argument("--viewpoint_dir", default="data/viewpoints")
    parser.add_argument("--train_episodes", default="data/episodes/train_episodes.jsonl")
    parser.add_argument("--ranker_model", default="models/vaod_base/multistep/vaod_lgbm_h10.pkl")
    parser.add_argument("--out_model", default="models/seeds/seed_42/manual_run/vaod_policy.pkl")
    parser.add_argument("--out_report", default="models/seeds/seed_42/manual_run/vaod_policy_report.json")
    parser.add_argument("--model", choices=["lightgbm", "extra_trees"], default="lightgbm", help="Use lightgbm for the paper path; extra_trees is an explicit non-paper diagnostic mode.")
    parser.add_argument("--max_failure_rows", type=int, default=400000)
    parser.add_argument("--max_train_episodes", type=int, default=3200)
    parser.add_argument("--train_rollout_steps", type=int, default=120)
    parser.add_argument("--teacher_horizon", type=int, default=300)
    parser.add_argument("--eval_budget", type=int, default=300)
    parser.add_argument("--behavior_policy_model", default=None)
    parser.add_argument("--oracle_action_mixture", type=float, default=1.0)
    args = parser.parse_args()
    train_sequence_model(args)


if __name__ == "__main__":
    main()
