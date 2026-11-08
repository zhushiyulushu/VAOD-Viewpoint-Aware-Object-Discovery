import argparse
import json
from pathlib import Path

import cv2
import imageio.v2 as imageio
import pandas as pd


def draw_overlay(frame, row, policy: str, target_type: str):
    image = frame.copy()
    step = int(row.get("step", 0))
    action = str(row.get("action", ""))
    ok = bool(row.get("clear_visible", False))
    label = f"{policy} | step {step} | {action} | target {target_type}"
    cv2.rectangle(image, (0, 0), (image.shape[1], 24), (0, 0, 0), thickness=-1)
    cv2.putText(image, label, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    bbox = row.get("bbox")
    if ok and isinstance(bbox, list) and len(bbox) == 4:
        x1, y1, x2, y2 = [int(round(float(v))) for v in bbox]
        cv2.rectangle(image, (x1, y1), (x2, y2), (40, 220, 80), thickness=3)
        cv2.putText(image, "clear visible", (max(2, x1), max(38, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 220, 80), 1, cv2.LINE_AA)
    return image


def frames_for_case(results: Path, policy: str, episode_id: str, target_type: str) -> list:
    steps = pd.read_json(results / policy / "step_results.jsonl", lines=True)
    rows = steps[steps["episode_id"] == episode_id].sort_values("step")
    frames = []
    for row in rows.to_dict("records"):
        path = row.get("rgb_path")
        if isinstance(path, str) and Path(path).exists():
            frames.append(draw_overlay(imageio.imread(path), row, policy, target_type))
    return frames


def main():
    parser = argparse.ArgumentParser(description="Render selected RGB rollout videos.")
    parser.add_argument("--cases", required=True)
    parser.add_argument("--results", required=True)
    parser.add_argument("--out_dir", default="videos")
    parser.add_argument("--fps", type=int, default=3)
    args = parser.parse_args()

    cases = json.load(open(args.cases, "r", encoding="utf-8"))
    results = Path(args.results)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for case in cases:
        for policy in ["scan_move", "vaod"]:
            frames = frames_for_case(results, policy, case["episode_id"], case["target_type"])
            if not frames:
                continue
            out_path = out_dir / f"{case['episode_id'].replace('|', '_')}_{policy}.mp4"
            imageio.mimsave(out_path, frames, fps=args.fps)
            print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
