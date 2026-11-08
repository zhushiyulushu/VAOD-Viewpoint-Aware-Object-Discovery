import argparse
import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import train_test_split

from vaod.utils.io import load_config, refuse_existing_model_outputs
from vaod.utils.seeding import seed_everything


def load_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def sample_teacher_rows(teacher: pd.DataFrame, label_column: str, max_rows: int | None, seed: int) -> pd.DataFrame:
    if max_rows is None or max_rows <= 0 or len(teacher) <= max_rows:
        return teacher
    teacher = teacher.reset_index(drop=True).copy()
    teacher["_orig_index"] = np.arange(len(teacher), dtype=np.int64)
    group_cols = ["target_type", "candidate_action"]
    if label_column in teacher.columns:
        if label_column == "label_value":
            teacher = teacher.copy()
            teacher["_label_bucket"] = teacher[label_column].round(2).astype(str)
            group_cols.append("_label_bucket")
        elif teacher[label_column].nunique(dropna=False) <= 10:
            group_cols.append(label_column)
    per_group = max(1, max_rows // max(1, teacher.groupby(group_cols).ngroups))
    sampled_indices = []
    for _group, group in teacher.groupby(group_cols, dropna=False):
        sampled_indices.extend(group["_orig_index"].sample(n=min(len(group), per_group), random_state=seed).tolist())
    sampled_indices = pd.Index(sampled_indices).drop_duplicates()
    sampled = teacher.loc[sampled_indices]
    if len(sampled) < max_rows:
        remaining = teacher.drop(index=sampled_indices, errors="ignore")
        if len(remaining) > 0:
            add_n = min(max_rows - len(sampled), len(remaining))
            sampled = pd.concat([sampled, remaining.sample(n=add_n, random_state=seed)], axis=0)
    if len(sampled) > max_rows:
        sampled = sampled.sample(n=max_rows, random_state=seed)
    return sampled.drop(columns=["_label_bucket", "_orig_index"], errors="ignore").reset_index(drop=True)


def parse_json_list(value: Any) -> list[str]:
    if not isinstance(value, str) or not value:
        return []
    try:
        payload = json.loads(value)
    except json.JSONDecodeError:
        return []
    if not isinstance(payload, list):
        return []
    return [str(x) for x in payload]


def collect_state_features(viewpoint_dir: str | Path | None, scenes: list[str]) -> pd.DataFrame | None:
    if not viewpoint_dir:
        return None
    rows = []
    root = Path(viewpoint_dir)
    for scene in sorted(set(str(s) for s in scenes)):
        path = root / scene / "states.parquet"
        if not path.exists():
            path = root / scene / "states.csv"
        if not path.exists():
            continue
        df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
        keep = ["scene", "state_id", "visible_object_types_json", "clear_visible_targets_json"]
        rows.append(df[[c for c in keep if c in df.columns]])
    if not rows:
        return None
    return pd.concat(rows, ignore_index=True).drop_duplicates(["scene", "state_id"])


def build_semantic_frame(df: pd.DataFrame, semantic_columns: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    visible_lists = df["visible_object_types_json"].map(parse_json_list) if "visible_object_types_json" in df else pd.Series([[]] * len(df))
    clear_lists = df["clear_visible_targets_json"].map(parse_json_list) if "clear_visible_targets_json" in df else pd.Series([[]] * len(df))
    visible_sets = visible_lists.map(set)
    clear_sets = clear_lists.map(set)
    target_values = df["target_type"].astype(str).tolist()

    data = {
        "num_visible_types_norm": visible_lists.map(len).astype(float) / 40.0,
        "target_visible_now": [1.0 if target in visible else 0.0 for target, visible in zip(target_values, visible_sets)],
        "target_clear_now": [1.0 if target in clear else 0.0 for target, clear in zip(target_values, clear_sets)],
    }
    if semantic_columns is None:
        object_types = sorted({obj for values in visible_lists for obj in values})
        semantic_columns = ["num_visible_types_norm", "target_visible_now", "target_clear_now"] + [f"visible_type_{obj}" for obj in object_types]
    else:
        object_types = [col.removeprefix("visible_type_") for col in semantic_columns if col.startswith("visible_type_")]

    for obj in object_types:
        col = f"visible_type_{obj}"
        if col in semantic_columns:
            data[col] = [1.0 if obj in visible else 0.0 for visible in visible_sets]
    base = pd.DataFrame(data)
    for col in semantic_columns:
        if col not in base.columns:
            base[col] = 0.0
    return base[semantic_columns], semantic_columns


def prepare_label(teacher: pd.DataFrame, label_column: str, label_mode: str, max_steps: int) -> tuple[pd.DataFrame, str]:
    if label_mode == "value":
        return teacher, label_column
    teacher = teacher.copy()
    next_distance = teacher["next_distance"].astype(float)
    failed = teacher.get("failed_action", False)
    if not isinstance(failed, pd.Series):
        failed = pd.Series([False] * len(teacher), index=teacher.index)
    valid = (next_distance >= 0) & (~failed.astype(bool))
    if label_mode == "linear_distance":
        y = np.where(valid & (next_distance <= max_steps), (max_steps + 1.0 - next_distance) / (max_steps + 1.0), 0.0)
    elif label_mode == "inverse_distance":
        y = np.where(valid, 1.0 / (1.0 + next_distance), 0.0)
    elif label_mode == "success30":
        y = np.where(valid & (next_distance <= max_steps), 1.0, 0.0)
    else:
        raise ValueError(f"Unknown label mode {label_mode}")
    teacher["_train_label"] = y.astype(float)
    return teacher, "_train_label"


def build_xy(
    teacher: pd.DataFrame,
    features: pd.DataFrame,
    label_column: str,
    feature_columns: list[str] | None = None,
    state_features: pd.DataFrame | None = None,
    semantic_columns: list[str] | None = None,
):
    teacher = teacher.dropna(subset=["scene", "state_id", "target_type", "candidate_action", label_column]).copy()
    df = teacher.merge(features, on=["scene", "state_id"], how="inner")
    if state_features is not None:
        df = df.merge(state_features, on=["scene", "state_id"], how="left")
        for col in ["visible_object_types_json", "clear_visible_targets_json"]:
            if col in df:
                df[col] = df[col].fillna("[]")
    df = df.dropna(subset=["target_type", "candidate_action", label_column]).copy()
    if df.empty:
        raise RuntimeError("Teacher/features merge is empty; check scene/state_id alignment.")
    df["yaw_rad"] = np.deg2rad(df["yaw"].astype(float))
    base = pd.DataFrame({
        "yaw_sin": np.sin(df["yaw_rad"]),
        "yaw_cos": np.cos(df["yaw_rad"]),
        "horizon_norm": df["horizon"].astype(float) / 90.0,
    })
    rgb_cols = [c for c in df.columns if c.startswith("f") and c[1:].isdigit()]
    cat = pd.get_dummies(df[["target_type", "candidate_action"]], columns=["target_type", "candidate_action"])
    pieces = [df[rgb_cols].reset_index(drop=True), base.reset_index(drop=True), cat.reset_index(drop=True)]
    if state_features is not None:
        semantic, semantic_columns = build_semantic_frame(df, semantic_columns)
        pieces.append(semantic.reset_index(drop=True))
    x = pd.concat(pieces, axis=1)
    if feature_columns is not None:
        for col in feature_columns:
            if col not in x.columns:
                x[col] = 0.0
        x = x[feature_columns]
    y = df[label_column].astype(float)
    return x, y, df


def make_model(kind: str, seed: int):
    if kind == "lightgbm":
        # Eq. (9): the paper's fixed base viewpoint-value ranker is LightGBM.
        # Missing LightGBM is a reproduction error, not permission to substitute
        # ExtraTrees silently.
        try:
            from lightgbm import LGBMRegressor
        except Exception as exc:  # pragma: no cover - environment dependent
            raise RuntimeError("LightGBM is required for the paper VAOD ranker path") from exc
        return LGBMRegressor(
            n_estimators=700,
            learning_rate=0.035,
            num_leaves=63,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed,
            deterministic=True,
            n_jobs=-1,
            force_col_wise=True,
        )
    if kind == "xgboost":
        try:
            from xgboost import XGBRegressor
        except Exception as exc:  # pragma: no cover - optional non-paper path
            raise RuntimeError("XGBoost was requested explicitly but is unavailable") from exc
        return XGBRegressor(
            n_estimators=700,
            max_depth=6,
            learning_rate=0.035,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="reg:squarederror",
            random_state=seed,
            n_jobs=-1,
        )
    if kind == "random_forest":
        return RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=-1, min_samples_leaf=2)
    if kind == "extra_trees":
        # Explicit non-paper diagnostic mode only.
        return ExtraTreesRegressor(n_estimators=300, random_state=seed, n_jobs=-1, min_samples_leaf=2)
    raise ValueError(f"Unknown model kind {kind}")


def train(args, label_column: str = "label_value"):
    """Train Eq. (9)'s base action-value ranker from teacher rows.

    Inputs are candidate-action rows derived from graph distances and RGB/state
    features; outputs are scalar viewpoint values. The default output path is a
    seed workspace so reruns do not overwrite frozen paper models.
    """
    refuse_existing_model_outputs([args.out_model, args.out_report], input_paths=[getattr(args, "teacher", ""), getattr(args, "features", "")])
    cfg = load_config(args.config)
    seed = int(cfg["project"].get("seed", 42))
    seed_everything(seed)
    teacher = load_table(args.teacher)
    max_steps = int(getattr(args, "label_max_steps", 0) or cfg["task"].get("max_steps", 30))
    label_mode = getattr(args, "label_mode", "value")
    teacher, label_column = prepare_label(teacher, label_column, label_mode, max_steps)
    teacher = sample_teacher_rows(teacher, label_column, args.max_rows, seed)
    features = load_table(args.features)
    state_features = collect_state_features(getattr(args, "viewpoint_dir", None), teacher["scene"].astype(str).unique().tolist())
    print(f"loaded teacher rows={len(teacher)}, feature rows={len(features)}", flush=True)
    if state_features is not None:
        print(f"loaded state semantic rows={len(state_features)}", flush=True)
    x, y, merged = build_xy(teacher, features, label_column, state_features=state_features)
    print(f"merged rows={len(merged)}, num_features={x.shape[1]}, fitting {args.model}", flush=True)
    x_train, x_dev, y_train, y_dev = train_test_split(x, y, test_size=args.dev_fraction, random_state=seed)
    model = make_model(args.model, seed)
    model.fit(x_train, y_train)
    print("model fit complete; evaluating dev split", flush=True)
    pred = model.predict(x_dev)

    report = {
        "label_column": label_column,
        "label_mode": label_mode,
        "label_max_steps": max_steps,
        "model": args.model,
        "seed": seed,
        "num_rows": int(len(x)),
        "num_train_rows": int(len(x_train)),
        "num_dev_rows": int(len(x_dev)),
        "num_features": int(x.shape[1]),
        "mae": float(mean_absolute_error(y_dev, pred)),
        "rmse": float(math.sqrt(mean_squared_error(y_dev, pred))),
        "r2": float(r2_score(y_dev, pred)),
        "target_types": sorted(merged["target_type"].dropna().astype(str).unique().tolist()),
        "candidate_actions": sorted(merged["candidate_action"].dropna().astype(str).unique().tolist()),
        "uses_state_semantics": bool(state_features is not None),
    }
    if label_column == "success_after_action" and len(set(y_dev.astype(int))) > 1:
        report["auc"] = float(roc_auc_score(y_dev, pred))

    package = {
        "model": model,
        "feature_columns": list(x.columns),
        "label_column": label_column,
        "label_mode": label_mode,
        "seed": seed,
        "report": report,
    }
    out_model = Path(args.out_model)
    out_model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(package, out_model)
    if args.out_report:
        out_report = Path(args.out_report)
        out_report.parent.mkdir(parents=True, exist_ok=True)
        with out_report.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description="Train VAOD multi-step action value ranker.")
    parser.add_argument("--config", default="configs/vaod.yaml")
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--features", required=True)
    parser.add_argument("--out_model", default="models/seeds/base_ranker/vaod_lgbm_h10.pkl")
    parser.add_argument("--out_report", default="models/seeds/base_ranker/vaod_lgbm_h10_report.json")
    parser.add_argument("--model", choices=["lightgbm", "xgboost", "random_forest", "extra_trees"], default="lightgbm")
    parser.add_argument("--dev_fraction", type=float, default=0.1)
    parser.add_argument("--max_rows", type=int, default=1500000)
    parser.add_argument("--viewpoint_dir", default=None)
    parser.add_argument("--label_mode", choices=["value", "linear_distance", "inverse_distance", "success30"], default="value")
    parser.add_argument("--label_max_steps", type=int, default=0)
    args = parser.parse_args()
    train(args, "label_value")


if __name__ == "__main__":
    main()
