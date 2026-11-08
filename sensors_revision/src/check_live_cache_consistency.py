"""Compare a few cached transitions against live AI2-THOR execution.

This diagnostic is intentionally small-scale. It samples cached graph states,
teleports the agent to the recorded pose, executes one primitive action, and
compares live action success with the cached transition table.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
LEGACY_SRC = REPO_ROOT / "src"
if str(LEGACY_SRC) not in sys.path:
    sys.path.insert(0, str(LEGACY_SRC))

from vaod.teacher.compute_teacher_values import build_transition_table, load_states, state_key  # noqa: E402
from vaod.utils.io import load_config  # noqa: E402

try:
    from .build_preference_labels import ensure_revision_output_path
    from .sensor_policy_interface import ACTIONS
except ImportError:  # pragma: no cover - direct script execution
    from build_preference_labels import ensure_revision_output_path
    from sensor_policy_interface import ACTIONS


def require_ai2thor():
    """Import AI2-THOR only when the live diagnostic is requested."""

    try:
        from ai2thor.controller import Controller
    except ModuleNotFoundError as exc:  # pragma: no cover - environment dependent
        raise ModuleNotFoundError("ai2thor is required for live cache consistency checks.") from exc
    return Controller


def event_pose(event: Any) -> dict[str, float]:
    """Extract rounded agent pose from a live AI2-THOR event."""

    agent = event.metadata["agent"]
    pos = agent["position"]
    rot = agent["rotation"]
    return {
        "x": round(float(pos["x"]), 4),
        "y": round(float(pos["y"]), 4),
        "z": round(float(pos["z"]), 4),
        "yaw": round(float(rot["y"]) % 360.0, 4),
        "horizon": round(float(agent["cameraHorizon"]), 4),
    }


def run_check(args: argparse.Namespace) -> dict[str, Any]:
    """Run sampled live-vs-cache transition comparisons."""

    Controller = require_ai2thor()
    cfg = load_config(args.config)
    states = load_states(Path(args.viewpoint_dir) / args.scene)
    transitions = build_transition_table(states, cfg)
    rng = random.Random(int(args.seed))
    rows = list(states.itertuples(index=False))
    rng.shuffle(rows)
    controller = Controller(
        scene=args.scene,
        gridSize=float(cfg["thor"].get("grid_size", 0.25)),
        renderInstanceSegmentation=False,
        renderDepthImage=False,
        width=int(args.width),
        height=int(args.height),
        platform=args.platform,
    )
    records = []
    try:
        for row in rows[: int(args.num_states)]:
            key = state_key(row)
            teleport = controller.step(
                action="TeleportFull",
                x=float(row.x),
                y=float(row.y),
                z=float(row.z),
                rotation={"x": 0.0, "y": float(row.yaw), "z": 0.0},
                horizon=float(row.horizon),
                standing=True,
            )
            if not teleport.metadata.get("lastActionSuccess", False):
                records.append(
                    {
                        "state_id": str(row.state_id),
                        "state_key": list(key),
                        "action": "TeleportFull",
                        "teleport_success": False,
                        "errorMessage": teleport.metadata.get("errorMessage", ""),
                    }
                )
                continue
            for action in ACTIONS:
                if len(records) >= int(args.max_checks):
                    break
                cached_next, cached_failed = transitions[key][action]
                event = controller.step(action=action)
                live_failed = not bool(event.metadata.get("lastActionSuccess", False))
                records.append(
                    {
                        "state_id": str(row.state_id),
                        "state_key": list(key),
                        "action": action,
                        "cached_failed": bool(cached_failed),
                        "live_failed": bool(live_failed),
                        "success_match": bool(cached_failed) == bool(live_failed),
                        "cached_next_key": list(cached_next),
                        "live_pose": event_pose(event),
                        "errorMessage": event.metadata.get("errorMessage", ""),
                    }
                )
                break
            if len(records) >= int(args.max_checks):
                break
    finally:
        controller.stop()
    summary = {
        "scene": args.scene,
        "num_checks": len(records),
        "success_match_rate": (
            sum(1 for row in records if row.get("success_match", False)) / len(records) if records else None
        ),
        "teleport_failures": sum(1 for row in records if row.get("action") == "TeleportFull"),
        "records": records,
        "warning": "Do not use cached validation success rates as paper results if live/cache mismatch is non-trivial.",
    }
    out = ensure_revision_output_path(args.out)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Check live AI2-THOR transitions against cached transitions.")
    parser.add_argument("--config", default="configs/vaod.yaml")
    parser.add_argument("--viewpoint_dir", default="sensors_revision/outputs/rgb_cache/ithor/pilot_full_v1")
    parser.add_argument("--scene", default="FloorPlan21")
    parser.add_argument("--num_states", type=int, default=5)
    parser.add_argument("--max_checks", type=int, default=5)
    parser.add_argument("--width", type=int, default=300)
    parser.add_argument("--height", type=int, default=300)
    parser.add_argument("--platform", default="CloudRendering")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="sensors_revision/outputs/checks/live_cache_consistency_floorplan21.json")
    args = parser.parse_args()
    summary = run_check(args)
    print(json.dumps({"out": args.out, "num_checks": summary["num_checks"], "success_match_rate": summary["success_match_rate"]}, indent=2))


if __name__ == "__main__":
    main()
