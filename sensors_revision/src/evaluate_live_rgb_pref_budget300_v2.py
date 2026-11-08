"""Validation-only, 100/200/300-step live AI2-THOR RGB rollout; 30-step learned horizon.

Policy inputs: fresh event.frame -> frozen ResNet18, goal category, executed action
history/success feedback, budget progress. NO cached features/graph, poses, objects,
instance detections, or oracle labels reach the policy. Simulator metadata is used
only for start-pose initialization, evaluator-private scoring, and output logs.

Validation-only until independently frozen/tested; does not modify existing runs.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from vaod.utils.io import load_config, iter_jsonl  # noqa: E402
from vaod.thor.controller import make_controller, teleport_full  # noqa: E402
from vaod.thor.visibility import is_clear_visible  # noqa: E402
from sensors_revision.src.sensor_policy_interface import ACTIONS, PolicyObservation  # noqa: E402
from sensors_revision.src.train_clear_view_preference_v40 import history_vector, make_model_class  # noqa: E402
from sensors_revision.src.navigation_diagnostics_utils import choose_index  # noqa: E402
from sensors_revision.src.vaod_multibudget_metrics_v2 import validate_val_scene_split
from sensors_revision.src.vaod_budget300_metrics_v2 import extended_metrics  # noqa: E402


def result_summary(episodes: list[dict[str, Any]], steps: list[dict[str, Any]], budget: int) -> dict[str, Any]:
    if not episodes:
        raise ValueError("Empty episode set")
    n = len(episodes)
    scores = [bool(ep["success"]) for ep in episodes]
    first = [int(ep["first_discovery_step"]) if ok else budget + 1 for ep, ok in zip(episodes, scores)]
    actual = [int(ep["first_discovery_step"]) for ep in episodes if ep["success"]]
    actions = [step for step in steps if step["action"] != "START"]
    return {
        "num_episodes": n,
        f"S@{budget}": sum(scores) / n,
        f"PMean@{budget}": sum(first) / n,
        "successes": sum(scores),
        "mean_discovery_step_success_only": sum(actual) / len(actual) if actual else None,
        "failed_action_rate": sum(not x["lastActionSuccess"] for x in actions) / len(actions) if actions else None,
        "total_executed_actions": len(actions),
    }


def load_model(checkpoint: str, device: str, max_steps: int, history_length: int):
    import torch
    # Checkpoint is generated locally by the known train40_v1 trainer.
    try:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except TypeError as exc:
        raise RuntimeError("PyTorch with weights_only=True support is required") from exc
    vocab = [str(x) for x in payload["target_vocab"]]
    args = payload["args"]
    ckpt_actions = tuple(payload.get("actions", ()))
    if ckpt_actions != ACTIONS:
        raise ValueError(f"Checkpoint action order mismatch: {ckpt_actions!r} != {ACTIONS!r}")
    if int(args.get("history_length", -1)) != history_length:
        raise ValueError("Checkpoint history_length mismatch")
    if int(args.get("progress_denominator", -1)) != max_steps:
        raise ValueError("Checkpoint progress_denominator does not match requested training progress scale")
    if len(vocab) != len(set(vocab)):
        raise ValueError("Duplicate target categories in checkpoint")
    feature_dim = 512
    model = make_model_class()(feature_dim, len(vocab), history_length * (len(ACTIONS) + 1),
                               int(args.get("hidden_dim", 128)), str(args["model_type"]))
    model.load_state_dict(payload["model_state"], strict=True)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA but torch.cuda.is_available() is False")
    dev = torch.device(device)
    return torch, model.to(dev).eval(), vocab, dev, args


def load_encoder(device, torch):
    from sensors_revision.src.extract_rgb_features import resolve_resnet18
    model, transform, dimension, weights = resolve_resnet18("IMAGENET1K_V1")
    if dimension != 512:
        raise ValueError("Unexpected ResNet18 output dimension")
    return model.to(device).eval(), transform, str(weights)


def encode_live_frame(event, encoder, transform, device, torch) -> np.ndarray:
    # Explicitly use the current live simulator event; no stored JPG or parquet.
    frame = np.asarray(event.frame)
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise RuntimeError(f"Invalid live RGB frame shape/type: {frame.shape}, {frame.dtype}")
    if float(frame.std()) < 0.5:
        raise RuntimeError("Live RGB frame appears constant; refusing to evaluate")
    img = Image.fromarray(frame, mode="RGB")
    with torch.inference_mode():
        v = encoder(transform(img).unsqueeze(0).to(device)).squeeze(0).cpu().numpy()
    if v.shape != (512,) or not np.isfinite(v).all():
        raise RuntimeError("Invalid live RGB ResNet18 feature vector")
    return v.astype(np.float32, copy=False)


def choose_live_action(torch, model, vocab, dev, goal: str, feature: np.ndarray,
                       step_index: int, budget: int, history: list[str], success_history: list[bool],
                       history_length: int, selection: str) -> tuple[str, dict[str, Any]]:
    obs = PolicyObservation(target_type=goal, step_index=step_index, max_steps=budget,
        current_rgb_feature=tuple(float(x) for x in feature),
        action_history=tuple(history), action_success_history=tuple(success_history),
        safe_metadata={"sensor_source": "LIVE_RGB_ONLY"})
    if goal not in vocab:
        raise ValueError(f"Target {goal!r} not in trained checkpoint vocabulary")
    inputs = obs.to_model_inputs(history_length=history_length)
    with torch.inference_mode():
        logits, _ = model(
            torch.from_numpy(feature.reshape(1, -1)).to(dev),
            torch.tensor([vocab.index(goal)], dtype=torch.long, device=dev),
            torch.from_numpy(history_vector(inputs["recent_actions"], inputs["recent_action_success"], history_length).reshape(1, -1)).to(dev),
            torch.tensor([[float(inputs["progress"])]], dtype=torch.float32, device=dev),
        )
        raw = logits[0].cpu().tolist()
        probs = torch.softmax(logits, dim=1)[0].cpu().tolist()
    index, suppressed = choose_index(raw, ACTIONS, history, success_history, selection)
    return ACTIONS[index], {
        "logits": [round(float(x), 6) for x in raw],
        "probabilities": [round(float(x), 6) for x in probs],
        "suppressed_last_failed_action": suppressed,
    }


def evaluator_pose(event) -> dict[str, float]:
    agent = event.metadata["agent"]
    p = agent["position"]
    return {"x": float(p["x"]), "y": float(p["y"]), "z": float(p["z"]),
            "yaw": float(agent["rotation"]["y"]), "horizon": float(agent["cameraHorizon"])}


def verify_start(event, ep, position_tol: float = 0.02, angle_tol: float = 1.0) -> None:
    pose = evaluator_pose(event)
    target = ep["initial_position"]
    dist = math.hypot(pose["x"] - float(target["x"]), pose["z"] - float(target["z"]))
    yaw = abs((pose["yaw"] - float(ep["initial_rotation_y"]) + 180.0) % 360.0 - 180.0)
    tilt = abs(pose["horizon"] - float(ep["initial_camera_horizon"]))
    if dist > position_tol or yaw > angle_tol or tilt > angle_tol:
        raise RuntimeError(f"Live start pose mismatch: {ep['episode_id']} {pose=} {dist=} {yaw=} {tilt=}")


def run(args):
    if args.split_name != "val" or "test" in args.episodes.lower() or "test" in args.out_dir.lower():
        raise ValueError("This development runner is validation-only; test use requires a frozen, separate protocol")
    out = Path(args.out_dir)
    if out.exists():
        raise FileExistsError(f"Output exists, refusing overwrite: {out}")
    episodes = [dict(ep) for ep in iter_jsonl(args.episodes) if ep.get("split", args.split_name) == args.split_name]
    if args.max_episodes:
        episodes = episodes[:args.max_episodes]
    if not episodes:
        raise RuntimeError("No validation episodes found")
    # This is a deliberately *new* horizon experiment. Episode files are frozen at 30.
    # A changed episode file would make direct comparison invalid.
    if any(int(ep.get("max_steps", -1)) != args.progress_denominator for ep in episodes):
        raise ValueError("Frozen episode max_steps must equal checkpoint training progress denominator (30)")
    if args.max_steps not in (100, 200, 300):
        raise ValueError("This evaluation runner supports 100/200/300 step extensions")
    if args.progress_denominator != 30:
        raise ValueError("Training progress denominator is frozen at 30 for current checkpoints")
    validate_val_scene_split(episodes, Path(args.scene_split))
    cfg = load_config(args.config)
    if tuple(cfg["task"]["actions"]) != ACTIONS:
        raise ValueError("Action set/order does not match trained checkpoint")
    torch, model, vocab, dev, ckpt_args = load_model(args.checkpoint, args.device, args.progress_denominator, args.history_length)
    encoder, transform, weights = load_encoder(dev, torch)
    out.mkdir(parents=True, exist_ok=False)
    step_path = out / "step_results.jsonl"
    episode_path = out / "episode_results.jsonl"
    steps: list[dict[str, Any]] = []
    epi_results: list[dict[str, Any]] = []
    active_controller = None
    active_scene = None
    try:
        with step_path.open("w", encoding="utf-8") as step_f, episode_path.open("w", encoding="utf-8") as epi_f:
            for ei, ep in enumerate(episodes, 1):
                scene = str(ep["scene"])
                goal = str(ep["target_type"])
                if scene != active_scene:
                    if active_controller is not None:
                        active_controller.stop()
                    active_controller = None
                    active_controller = make_controller(cfg, scene)
                    active_scene = scene
                init_event = teleport_full(active_controller, ep["initial_position"], float(ep["initial_rotation_y"]), float(ep["initial_camera_horizon"]))
                if not init_event.metadata.get("lastActionSuccess", False):
                    raise RuntimeError(f"TeleportFull failed for {ep['episode_id']}: {init_event.metadata.get('errorMessage')}")
                verify_start(init_event, ep)
                action_history: list[str] = []
                success_history: list[bool] = []
                event = init_event
                first = None
                # Metadata and boxes belong ONLY to evaluator-private success scoring.
                clear, _, _, _, _ = is_clear_visible(event, goal, cfg)
                if clear:
                    first = 0
                rec = {"episode_id": ep["episode_id"], "step": 0, "action": "START",
                    "lastActionSuccess": True, "clear_visible": bool(clear),
                    "evaluator_only_pose": evaluator_pose(event)}
                step_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                steps.append(rec)
                if first is None:
                    for step in range(1, args.max_steps + 1):
                        feature = encode_live_frame(event, encoder, transform, dev, torch)
                        action, dbg = choose_live_action(torch, model, vocab, dev, goal, feature, step,
                            args.progress_denominator, action_history, success_history, args.history_length, args.selection)
                        # The action is chosen before receiving any future observation/metadata.
                        event = active_controller.step(action=action)
                        ok = bool(event.metadata.get("lastActionSuccess", False))
                        action_history.append(action)
                        success_history.append(ok)
                        clear, _, _, _, reason = is_clear_visible(event, goal, cfg)
                        rec = {"episode_id": ep["episode_id"], "step": step,
                            "action": action, "lastActionSuccess": ok, "clear_visible": bool(clear),
                            "evaluator_only_pose": evaluator_pose(event),
                            "evaluator_only_clear_reason": reason, **dbg}
                        step_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        steps.append(rec)
                        if clear:
                            first = step
                            break
                epi = {"episode_id": ep["episode_id"], "scene": scene, "target_type": goal,
                       "success": first is not None, "first_discovery_step": first,
                       "max_steps": args.max_steps, "executed_actions": len(action_history),
                       "failed_actions": sum(not ok for ok in success_history)}
                epi_f.write(json.dumps(epi, ensure_ascii=False) + "\n")
                epi_f.flush()
                step_f.flush()
                epi_results.append(epi)
                print(f"[{ei}/{len(episodes)}] {scene} {goal} success={epi['success']} "
                      f"step={first} failures={epi['failed_actions']}", flush=True)
    finally:
        if active_controller is not None:
            active_controller.stop()
    summary = result_summary(epi_results, steps, args.max_steps)
    summary.update(extended_metrics(epi_results, args.max_steps))
    summary.update({"protocol": "LIVE_AI2THOR_FRESH_RGB_ONLY", "evaluation_split": "val",
        "selection": args.selection, "executed_max_steps": args.max_steps, "checkpoint": args.checkpoint,
        "training_progress_denominator": args.progress_denominator,
        "progress_after_step_30": "clamp_at_one",
        "episode_file_budget": args.progress_denominator,
        "note": "Same 30-step-trained policy; progress capped at 1; extra action allowance is not retraining",
        "rgb_backbone": "torchvision_resnet18_IMAGENET1K_V1", "rgb_weights": weights,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "policy_inputs": ["current_live_rgb_resnet18", "target_type", "executed_actions_and_success", "step_over_training_horizon_clamped"],
        "privileged_simulator_metadata_to_policy": False,
        "status": "COMPLETE"})
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main():
    p = argparse.ArgumentParser(description="AI2THOR live RGB policy validation, no cached observations")
    p.add_argument("--config", default="sensors_revision/configs/vaod_cloud_pilot.yaml")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--episodes", required=True)
    p.add_argument("--split_name", default="val", choices=("val",))
    p.add_argument("--out_dir", required=True)
    p.add_argument("--max_steps", type=int, default=100)
    p.add_argument("--progress_denominator", type=int, default=30)
    p.add_argument("--scene_split", default="data/splits/scene_split.json")
    p.add_argument("--history_length", type=int, default=8)
    p.add_argument("--max_episodes", type=int, default=None)
    p.add_argument("--selection", choices=("argmax", "suppress_last_failed"), default="argmax")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    args = p.parse_args()
    run(args)


if __name__ == "__main__":
    main()
