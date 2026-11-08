import argparse
import json
from pathlib import Path

import pandas as pd


def read_policy(path: Path) -> pd.DataFrame:
    return pd.read_json(path / "episode_results.jsonl", lines=True)


def main():
    parser = argparse.ArgumentParser(description="Select qualitative cases where VAOD improves over scan-move.")
    parser.add_argument("--results", required=True)
    parser.add_argument("--out_json", required=True)
    parser.add_argument("--num_cases", type=int, default=8)
    args = parser.parse_args()

    results = Path(args.results)
    vaod_path = results / "vaod"
    scan_path = results / "scan_move"
    if not vaod_path.exists() or not scan_path.exists():
        raise RuntimeError("Need both vaod and scan_move rollout results to select comparison cases.")
    vaod = read_policy(vaod_path)
    scan = read_policy(scan_path)
    merged = vaod.merge(scan, on="episode_id", suffixes=("_vaod", "_scan"))
    merged = merged[(merged["success_vaod"] == True) & ((merged["success_scan"] == False) | (merged["first_discovery_step_vaod"] < merged["first_discovery_step_scan"]))]
    merged["gain"] = merged["first_discovery_step_scan"].fillna(999) - merged["first_discovery_step_vaod"]
    selected = []
    for _room, room_df in merged.sort_values("gain", ascending=False).groupby("room_type_vaod"):
        for row in room_df.head(max(1, args.num_cases // 4)).itertuples(index=False):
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
