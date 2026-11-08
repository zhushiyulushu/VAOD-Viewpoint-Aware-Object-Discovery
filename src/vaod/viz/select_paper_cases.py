import argparse
import json
from pathlib import Path

import pandas as pd


def read_policy(results: Path, policy: str) -> pd.DataFrame:
    return pd.read_json(results / policy / "episode_results.jsonl", lines=True)


def movement_stats(results: Path, policy: str) -> pd.DataFrame:
    steps_path = results / policy / "step_results.jsonl"
    if not steps_path.exists():
        return pd.DataFrame(columns=["episode_id", "move_ahead_count", "path_length"])
    steps = pd.read_json(steps_path, lines=True)
    rows = []
    for episode_id, group in steps.groupby("episode_id"):
        group = group.sort_values("step")
        success_col = "last_action_success" if "last_action_success" in group.columns else "lastActionSuccess"
        move_count = int(((group["action"] == "MoveAhead") & group[success_col].astype(bool)).sum())
        coords = []
        for row in group.itertuples(index=False):
            agent = getattr(row, "agent", {})
            pos = agent.get("position", {}) if isinstance(agent, dict) else {}
            coords.append((float(pos.get("x", 0.0)), float(pos.get("z", 0.0))))
        path_length = 0.0
        for a, b in zip(coords, coords[1:]):
            path_length += ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
        rows.append({"episode_id": episode_id, "move_ahead_count": move_count, "path_length": path_length})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Select interpretable qualitative cases for paper figures.")
    parser.add_argument("--results", required=True)
    parser.add_argument("--out_json", required=True)
    parser.add_argument("--num_cases", type=int, default=8)
    parser.add_argument("--min_vaod_step", type=int, default=8)
    parser.add_argument("--max_vaod_step", type=int, default=80)
    parser.add_argument("--min_move_ahead", type=int, default=0)
    parser.add_argument("--min_path_length", type=float, default=0.0)
    args = parser.parse_args()

    results = Path(args.results)
    vaod = read_policy(results, "vaod")
    scan = read_policy(results, "scan_move")
    merged = vaod.merge(scan, on="episode_id", suffixes=("_vaod", "_scan"))
    if args.min_move_ahead > 0 or args.min_path_length > 0:
        merged = merged.merge(movement_stats(results, "vaod"), on="episode_id", how="left")
        merged["move_ahead_count"] = merged["move_ahead_count"].fillna(0)
        merged["path_length"] = merged["path_length"].fillna(0.0)
    merged = merged[
        (merged["success_vaod"].astype(bool))
        & (merged["first_discovery_step_vaod"] >= args.min_vaod_step)
        & (merged["first_discovery_step_vaod"] <= args.max_vaod_step)
        & (merged.get("move_ahead_count", args.min_move_ahead) >= args.min_move_ahead)
        & (merged.get("path_length", args.min_path_length) >= args.min_path_length)
        & (
            (~merged["success_scan"].astype(bool))
            | (merged["first_discovery_step_vaod"] < merged["first_discovery_step_scan"])
        )
    ].copy()
    merged["scan_step_filled"] = merged["first_discovery_step_scan"].fillna(999)
    merged["gain"] = merged["scan_step_filled"] - merged["first_discovery_step_vaod"]
    selected = []
    per_room = max(1, args.num_cases // 4)
    for _room, room_df in merged.sort_values(["gain", "first_discovery_step_vaod"], ascending=[False, True]).groupby("room_type_vaod"):
        for row in room_df.head(per_room).itertuples(index=False):
            selected.append({
                "episode_id": row.episode_id,
                "scene": row.scene_vaod,
                "room_type": row.room_type_vaod,
                "target_type": row.target_type_vaod,
                "vaod_step": int(row.first_discovery_step_vaod),
                "scan_move_step": None if pd.isna(row.first_discovery_step_scan) else int(row.first_discovery_step_scan),
            })
            if len(selected) >= args.num_cases:
                break
        if len(selected) >= args.num_cases:
            break
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(selected, f, indent=2, ensure_ascii=False)
    print(f"wrote {out_path} ({len(selected)} cases)")


if __name__ == "__main__":
    main()
