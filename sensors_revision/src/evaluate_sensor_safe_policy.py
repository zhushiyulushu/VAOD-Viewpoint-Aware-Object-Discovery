"""Evaluate a sensor-safe policy on cached validation episodes.

The cached evaluator uses graph transitions to execute actions and clear-visible
labels only to score success. The policy receives only PolicyObservation fields.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
LEGACY_SRC = REPO_ROOT / "src"
if str(LEGACY_SRC) not in sys.path:
    sys.path.insert(0, str(LEGACY_SRC))

from vaod.teacher.compute_teacher_values import build_transition_table, load_states, state_key  # noqa: E402
from vaod.thor.controller import normalize_yaw  # noqa: E402
from vaod.utils.io import iter_jsonl, load_config  # noqa: E402

try:
    from .build_preference_labels import ensure_revision_output_path, parse_json_list
    from .sensor_policy_interface import ACTIONS, PolicyObservation
    from .train_clear_view_preference import feature_columns, history_vector, make_model_class, require_torch
except ImportError:  # pragma: no cover - direct script execution
    from build_preference_labels import ensure_revision_output_path, parse_json_list
    from sensor_policy_interface import ACTIONS, PolicyObservation
    from train_clear_view_preference import feature_columns, history_vector, make_model_class, require_torch


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read JSONL records."""

    return [row for row in iter_jsonl(path)]


def select_episodes(path: str | Path, split_name: str) -> list[dict[str, Any]]:
    """Read a validation episode subset for the requested split."""

    selected: list[dict[str, Any]] = []
    for episode in read_jsonl(path):
        item = dict(episode)
        record_split = item.get("split")
        if record_split is None:
            item["split"] = split_name
            selected.append(item)
        elif record_split == split_name:
            selected.append(item)
    return selected


def start_key_from_episode(episode: dict[str, Any], states: pd.DataFrame) -> tuple[int, int, int]:
    """Resolve episode start pose to cached graph key."""

    lookup = {
        (round(float(row.x), 3), round(float(row.z), 3)): int(row.position_id)
        for row in states.drop_duplicates("position_id").itertuples(index=False)
    }
    pos = episode["initial_position"]
    xz = (round(float(pos["x"]), 3), round(float(pos["z"]), 3))
    if xz not in lookup:
        raise KeyError(f"Episode start pose {xz} is not in the cached state table for scene {episode.get('scene')}")
    return (lookup[xz], int(normalize_yaw(episode["initial_rotation_y"])), int(episode["initial_camera_horizon"]))


def clear_targets_by_key(states: pd.DataFrame) -> dict[tuple[int, int, int], set[str]]:
    """Build evaluator-only clear-visible target lookup."""

    return {state_key(row): set(parse_json_list(row.clear_visible_targets_json)) for row in states.itertuples(index=False)}


def feature_by_key(features: pd.DataFrame) -> dict[tuple[str, str], Any]:
    """Map scene/state_id to feature row."""

    return {(str(row.scene), str(row.state_id)): row for row in features.itertuples(index=False)}


def state_id_by_pose(features: pd.DataFrame) -> dict[tuple[str, str], str]:
    """Map scene/offline graph key to feature state_id using pose metadata."""

    required = {"scene", "state_id", "position_id", "yaw", "horizon"}
    missing = required - set(features.columns)
    if missing:
        raise ValueError(f"Feature table is missing pose columns: {sorted(missing)}")
    mapping: dict[tuple[str, str], str] = {}
    for row in features.itertuples(index=False):
        key = json.dumps([int(row.position_id), int(row.yaw), int(row.horizon)])
        mapping[(str(row.scene), key)] = str(row.state_id)
    return mapping


def state_id_by_key(states: pd.DataFrame) -> dict[tuple[int, int, int], str]:
    """Map graph key to state_id."""

    return {state_key(row): str(row.state_id) for row in states.itertuples(index=False)}


def load_policy(checkpoint: str | Path, features: pd.DataFrame, history_length: int, device: str):
    """Load a trained policy checkpoint."""

    torch, _DataLoader, _Dataset = require_torch()
    payload = torch.load(checkpoint, map_location="cpu")
    feature_dim = len(feature_columns(features))
    target_vocab = payload["target_vocab"]
    history_dim = history_length * (len(ACTIONS) + 1)
    args = payload.get("args", {})
    model = make_model_class()(feature_dim, len(target_vocab), history_dim, int(args.get("hidden_dim", 128)), args.get("model_type", "preference_aux"))
    model.load_state_dict(payload["model_state"])
    dev = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else device)
    if str(dev) == "auto":
        dev = torch.device("cpu")
    model.to(dev).eval()
    return torch, model, target_vocab, dev


def choose_action(torch, model, target_vocab, device, obs: PolicyObservation, feature_vector, history_length: int) -> str:
    """Choose an action from a safe observation and current RGB feature vector."""

    if obs.target_type not in target_vocab:
        return "RotateLeft"
    inputs = obs.to_model_inputs(history_length=history_length)
    feature = torch.tensor([feature_vector], dtype=torch.float32, device=device)
    target = torch.tensor([target_vocab.index(inputs["target_type"])], dtype=torch.long, device=device)
    hist = torch.tensor([history_vector(inputs["recent_actions"], inputs["recent_action_success"], history_length)], dtype=torch.float32, device=device)
    progress = torch.tensor([[inputs["progress"]]], dtype=torch.float32, device=device)
    with torch.no_grad():
        logits, _evidence = model(feature, target, hist, progress)
    return ACTIONS[int(torch.argmax(logits, dim=1).item())]


def summarize(episodes: list[dict[str, Any]], steps: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute validation metrics without dropping failed episodes."""

    horizons = [50, 100, 200, 300]
    out = {"num_episodes": len(episodes)}
    for horizon in horizons:
        successes = [ep["success"] and ep["first_discovery_step"] <= horizon for ep in episodes]
        first = [ep["first_discovery_step"] if ok else horizon + 1 for ep, ok in zip(episodes, successes)]
        out[f"S@{horizon}"] = sum(successes) / max(1, len(successes))
        out[f"PMean@{horizon}"] = sum(first) / max(1, len(first))
    successful = [ep["first_discovery_step"] for ep in episodes if ep["success"]]
    out["mean_discovery_step_success_only"] = sum(successful) / len(successful) if successful else None
    action_steps = [s for s in steps if s["action"] != "START"]
    out["failed_action_rate"] = (
        sum(1 for s in action_steps if not s["lastActionSuccess"]) / len(action_steps) if action_steps else None
    )
    return out


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    """Run cached validation episodes with a sensor-safe policy."""

    if "test" in str(args.episodes).lower() or args.split_name == "test":
        raise ValueError("Refusing to use test episodes for model selection")
    cfg = load_config(args.config)
    features = pd.read_parquet(args.features)
    fcols = feature_columns(features)
    f_lookup = feature_by_key(features)
    feature_state_by_pose = state_id_by_pose(features)
    torch, model, target_vocab, device = load_policy(args.checkpoint, features, args.history_length, args.device)
    episodes = select_episodes(args.episodes, args.split_name)
    if args.max_episodes:
        episodes = episodes[: args.max_episodes]
    by_scene: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ep in episodes:
        by_scene[ep["scene"]].append(ep)
    episode_results = []
    step_results = []
    for scene, scene_eps in by_scene.items():
        states = load_states(Path(args.viewpoint_dir) / scene)
        transitions = build_transition_table(states, cfg)
        clears = clear_targets_by_key(states)
        id_by_key = state_id_by_key(states)
        for ep in scene_eps:
            key = start_key_from_episode(ep, states)
            actions: list[str] = []
            successes: list[bool] = []
            first = None
            for step in range(0, args.max_steps + 1):
                cache_state_id = id_by_key[key]
                pose_key = json.dumps(list(key))
                feature_state_id = feature_state_by_pose.get((scene, pose_key))
                if feature_state_id is None:
                    raise KeyError(f"No feature row matches pose key {pose_key} in scene {scene}")
                feature_row = f_lookup[(scene, feature_state_id)]
                feature_vector = [float(getattr(feature_row, col)) for col in fcols]
                ok = ep["target_type"] in clears.get(key, set())
                if step == 0:
                    step_results.append({"episode_id": ep["episode_id"], "step": 0, "action": "START", "lastActionSuccess": True, "clear_visible": ok})
                    if ok:
                        first = 0
                        break
                    continue
                obs = PolicyObservation(
                    target_type=ep["target_type"],
                    step_index=step,
                    max_steps=args.max_steps,
                    current_rgb_feature=tuple(feature_vector),
                    action_history=tuple(actions),
                    action_success_history=tuple(successes),
                    safe_metadata={"source": "cached_rgb_feature"},
                )
                action = choose_action(torch, model, target_vocab, device, obs, feature_vector, args.history_length)
                next_key, failed = transitions[key][action]
                key = next_key
                action_success = not failed
                actions.append(action)
                successes.append(action_success)
                ok = ep["target_type"] in clears.get(key, set())
                step_results.append({"episode_id": ep["episode_id"], "step": step, "action": action, "lastActionSuccess": action_success, "clear_visible": ok})
                if ok:
                    first = step
                    break
            episode_results.append(
                {
                    "episode_id": ep["episode_id"],
                    "scene": ep["scene"],
                    "target_type": ep["target_type"],
                    "success": first is not None and first <= args.max_steps,
                    "first_discovery_step": first,
                    "max_steps": args.max_steps,
                }
            )
    out_dir = ensure_revision_output_path(Path(args.out_dir) / "dummy").parent
    (out_dir / "episode_results.jsonl").write_text("\n".join(json.dumps(x) for x in episode_results) + "\n", encoding="utf-8")
    (out_dir / "step_results.jsonl").write_text("\n".join(json.dumps(x) for x in step_results) + "\n", encoding="utf-8")
    summary = summarize(episode_results, step_results)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate sensor-safe VAOD policy on cached validation episodes.")
    parser.add_argument("--config", default="configs/vaod.yaml")
    parser.add_argument("--episodes", default="data/episodes/val_episodes.jsonl")
    parser.add_argument("--split_name", default="val")
    parser.add_argument("--viewpoint_dir", default="data/viewpoints")
    parser.add_argument("--features", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out_dir", default="sensors_revision/outputs/runs_val/clear_view_preference")
    parser.add_argument("--history_length", type=int, default=8)
    parser.add_argument("--max_steps", type=int, default=300)
    parser.add_argument("--max_episodes", type=int, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    print(json.dumps(evaluate(args), indent=2))


if __name__ == "__main__":
    main()

