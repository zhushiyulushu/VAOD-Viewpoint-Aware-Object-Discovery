"""Pure, deterministic validation helpers for a training-horizon-preserving live rollout.

This module makes NO Unity calls and never changes an episode's outcome.
"""
from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import json


def compute_multibudget_metrics(episodes: list[dict], executed_budget: int) -> dict:
    if not episodes:
        raise ValueError("No episodes")
    if executed_budget not in (50, 100):
        raise ValueError("Budget must be 50 or 100")
    rows = []
    for ep in episodes:
        step = ep.get("first_discovery_step")
        if step is not None:
            step = int(step)
            if not 0 <= step <= executed_budget:
                raise ValueError("Discovery outside action budget")
        rows.append((str(ep["scene"]), str(ep["target_type"]), step))
    budgets = (30, 50, 100) if executed_budget == 100 else (30, 50)
    out = {}
    for b in budgets:
        wins = [t for _, _, t in rows if t is not None and t <= b]
        out[f"S@{b}"] = len(wins) / len(rows)
        out[f"PMean@{b}"] = sum(t if t is not None and t <= b else b + 1 for _, _, t in rows) / len(rows)
        out[f"successes_at_{b}"] = len(wins)
        out[f"mean_discovery_step_success_only_at_{b}"] = sum(wins) / len(wins) if wins else None
    room_groups = defaultdict(list)
    for scene, _target, t in rows:
        num = int(scene.removeprefix("FloorPlan"))
        room = "kitchen" if num <= 30 else "living_room" if 200 <= num <= 230 else "bedroom" if 300 <= num <= 330 else "bathroom" if 400 <= num <= 430 else None
        if room is None:
            raise ValueError(f"Unrecognized iTHOR single-room scene: {scene}")
        room_groups[room].append(t)
    out["per_room"] = {
        room: {"num_episodes": len(items), **{
            f"S@{b}": sum(t is not None and t <= b for t in items) / len(items) for b in budgets
        }} for room, items in sorted(room_groups.items())
    }
    return out


def validate_val_scene_split(episodes: list[dict], scene_split: Path) -> None:
    splits = json.loads(scene_split.read_text(encoding="utf-8"))["splits"]
    val = {r["scene"] for r in splits["val"]}
    forbidden = {r["scene"] for split in ("train", "test") for r in splits[split]}
    if val & forbidden:
        raise ValueError("Scene split collision")
    if not episodes or any(e.get("split") != "val" or e.get("scene") not in val or e.get("scene") in forbidden for e in episodes):
        raise ValueError("Non-validation episode or train/test scene detected")
    if len({e["episode_id"] for e in episodes}) != len(episodes):
        raise ValueError("Duplicate episode ids")
