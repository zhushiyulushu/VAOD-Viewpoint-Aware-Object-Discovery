import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from vaod.models.train_vaod_ranker import parse_json_list
from vaod.teacher.compute_teacher_values import build_transition_table, state_key
from vaod.thor.controller import normalize_yaw
from vaod.utils.io import iter_jsonl


def load_episodes(path: str | Path) -> list[dict]:
    return list(iter_jsonl(path))


def load_model_package(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)
    return joblib.load(path)


def parse_targets(raw: str) -> set[str]:
    if not isinstance(raw, str) or raw == "" or raw == "nan":
        return set()
    return set(json.loads(raw))


def score_learned_scores(package: dict, state: dict, target_type: str, actions: list[str]) -> dict[str, float]:
    feature_columns = package["feature_columns"]
    feature_row = state["feature"]
    yaw = int(state["yaw"])
    horizon = int(state["horizon"])
    visible_types = set(state.get("visible_types", []))
    clear_targets = set(state.get("clear_targets", []))
    base = {col: 0.0 for col in feature_columns}
    for col in feature_columns:
        if col.startswith("f") and col in feature_row:
            base[col] = float(feature_row[col])
    if "yaw_sin" in base:
        base["yaw_sin"] = float(np.sin(np.deg2rad(yaw)))
    if "yaw_cos" in base:
        base["yaw_cos"] = float(np.cos(np.deg2rad(yaw)))
    if "horizon_norm" in base:
        base["horizon_norm"] = float(horizon) / 90.0
    if "num_visible_types_norm" in base:
        base["num_visible_types_norm"] = float(len(visible_types)) / 40.0
    if "target_visible_now" in base:
        base["target_visible_now"] = 1.0 if target_type in visible_types else 0.0
    if "target_clear_now" in base:
        base["target_clear_now"] = 1.0 if target_type in clear_targets else 0.0
    for col in feature_columns:
        if col.startswith("visible_type_"):
            object_type = col.removeprefix("visible_type_")
            base[col] = 1.0 if object_type in visible_types else 0.0

    rows = []
    for action in actions:
        row = dict(base)
        target_col = f"target_type_{target_type}"
        action_col = f"candidate_action_{action}"
        if target_col in row:
            row[target_col] = 1.0
        if action_col in row:
            row[action_col] = 1.0
        rows.append(row)
    x = pd.DataFrame(rows, columns=feature_columns)
    pred = package["model"].predict(x)
    return {action: float(score) for action, score in zip(actions, pred)}


class CachedScene:
    """Cached map-free evaluation helper.

    The cache stores discrete local transition identities and current-state RGB
    features produced before evaluation. Candidate successor identities are used
    for visited-state features only. The online VAOD scorer is not given a
    global map, target coordinate, top-down view, teacher distance, shortest
    path, or successor RGB observation.
    """

    def __init__(self, scene: str, viewpoint_dir: Path, features: pd.DataFrame, cfg: dict):
        self.scene = scene
        scene_dir = viewpoint_dir / scene
        states_path = scene_dir / "states.parquet"
        self.states = pd.read_parquet(states_path)
        self.transitions = build_transition_table(self.states, cfg)
        self.key_to_state_id = {state_key(row): row.state_id for row in self.states.itertuples(index=False)}
        self.state_id_to_key = {v: k for k, v in self.key_to_state_id.items()}
        self.row_by_key = {state_key(row): row for row in self.states.itertuples(index=False)}
        self.position_lookup = {
            (round(float(row.x), 3), round(float(row.z), 3)): int(row.position_id)
            for row in self.states.drop_duplicates("position_id").itertuples(index=False)
        }
        self.clear_targets = {
            row.state_id: parse_targets(row.clear_visible_targets_json)
            for row in self.states[["state_id", "clear_visible_targets_json"]].itertuples(index=False)
        }
        self.visible_types = {
            row.state_id: set(parse_json_list(row.visible_object_types_json))
            for row in self.states[["state_id", "visible_object_types_json"]].itertuples(index=False)
        }
        bbox_path = scene_dir / "bboxes.json"
        self.bboxes = json.load(bbox_path.open("r", encoding="utf-8")) if bbox_path.exists() else {}
        scene_features = features[features["scene"] == scene].copy()
        self.feature_by_state_id = scene_features.set_index("state_id")

    def start_key(self, episode: dict) -> tuple[int, int, int]:
        pos = episode["initial_position"]
        xz = (round(float(pos["x"]), 3), round(float(pos["z"]), 3))
        position_id = self.position_lookup.get(xz)
        if position_id is None:
            positions = np.array(list(self.position_lookup.keys()), dtype=np.float32)
            distances = np.square(positions[:, 0] - xz[0]) + np.square(positions[:, 1] - xz[1])
            nearest = tuple(positions[int(np.argmin(distances))].round(3).tolist())
            position_id = self.position_lookup[(float(nearest[0]), float(nearest[1]))]
        yaw = normalize_yaw(float(episode["initial_rotation_y"]))
        horizon = int(round(float(episode["initial_camera_horizon"])))
        return (int(position_id), int(yaw), int(horizon))

    def is_success(self, key: tuple[int, int, int], target_type: str):
        state_id = self.key_to_state_id[key]
        ok = target_type in self.clear_targets.get(state_id, set())
        if not ok:
            return False, None, None, 0.0, "not_clear_visible"
        info = self.bboxes.get(state_id, {}).get(target_type, {})
        return True, info.get("object_id"), info.get("bbox"), float(info.get("area_ratio", 0.0)), "clear_visible"

    def step(self, key: tuple[int, int, int], action: str):
        next_key, failed = self.transitions[key][action]
        return next_key, not failed

    def state_record(self, key: tuple[int, int, int]):
        row = self.row_by_key[key]
        return {
            "state_id": row.state_id,
            "rgb_path": row.rgb_path,
            "agent": {
                "position": {"x": float(row.x), "y": float(row.y), "z": float(row.z)},
                "rotation": {"x": 0.0, "y": float(row.yaw), "z": 0.0},
                "cameraHorizon": float(row.horizon),
            },
            "feature": self.feature_by_state_id.loc[row.state_id],
            "yaw": int(row.yaw),
            "horizon": int(row.horizon),
            "visible_types": sorted(self.visible_types.get(row.state_id, set())),
            "clear_targets": sorted(self.clear_targets.get(row.state_id, set())),
        }
