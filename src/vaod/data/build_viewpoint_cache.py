import argparse
import json
from pathlib import Path

import cv2
import pandas as pd

from vaod.thor.controller import make_controller, normalize_yaw, rounded_position_key, teleport_full
from vaod.thor.visibility import is_clear_visible
from vaod.utils.io import load_config, read_split_records, read_target_types, str_to_bool, write_json


def load_scenes(args) -> list[dict]:
    if args.scenes:
        return [{"scene": scene, "room_type": "unknown", "split": "manual"} for scene in args.scenes]
    records = read_split_records(args.split, args.split_names)
    return records


def main():
    """Cache first-person viewpoint states used by the training graph.

    Clear-visible labels follow Eq. (2). The cached states later become graph
    nodes for Eqs. (6)-(8), but the test policy receives neither a global map nor
    target coordinates or shortest paths.
    """
    parser = argparse.ArgumentParser(description="Build per-scene viewpoint cache from reachable positions.")
    parser.add_argument("--config", default="configs/vaod.yaml")
    parser.add_argument("--split", default="data/splits/scene_split.json")
    parser.add_argument("--split_names", nargs="+", default=["train", "val"])
    parser.add_argument("--scenes", nargs="*", default=None)
    parser.add_argument("--targets", default="data/raw/target_types.json")
    parser.add_argument("--out_dir", default="data/viewpoints")
    parser.add_argument("--resume", type=str_to_bool, default=True)
    parser.add_argument("--save_rgb", type=str_to_bool, default=True)
    parser.add_argument("--max_positions", type=int, default=None, help="Debug only: limit reachable positions per scene.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    target_types = read_target_types(args.targets)
    scenes = load_scenes(args)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    yaw_choices = [normalize_yaw(x) for x in cfg["viewpoints"]["yaw_degrees"]]
    horizon_choices = [int(x) for x in cfg["viewpoints"]["camera_horizons"]]

    for index, scene_record in enumerate(scenes, start=1):
        scene = scene_record["scene"]
        scene_dir = out_dir / scene
        states_path = scene_dir / "states.parquet"
        if args.resume and states_path.exists():
            print(f"[{index}/{len(scenes)}] skip cached {scene}", flush=True)
            continue
        rgb_dir = scene_dir / "rgb"
        rgb_dir.mkdir(parents=True, exist_ok=True)

        print(f"[{index}/{len(scenes)}] caching {scene}", flush=True)
        controller = make_controller(cfg, scene)
        state_rows = []
        clear_visible = {target: [] for target in target_types}
        bbox_by_state = {}
        try:
            event = controller.step(action="GetReachablePositions")
            reachable = event.metadata.get("actionReturn", []) or []
            if args.max_positions is not None:
                reachable = reachable[: args.max_positions]
            position_rows = []
            for pos_index, position in enumerate(reachable):
                key = rounded_position_key(position)
                position_rows.append({
                    "position_id": pos_index,
                    "x": float(position["x"]),
                    "y": float(position.get("y", 0.0)),
                    "z": float(position["z"]),
                    "position_key": f"{key[0]:+.3f},{key[1]:+.3f}",
                })
            write_json({"positions": position_rows}, scene_dir / "positions.json")

            total = len(reachable) * len(yaw_choices) * len(horizon_choices)
            done = 0
            for pos_index, position in enumerate(reachable):
                for yaw in yaw_choices:
                    for horizon in horizon_choices:
                        done += 1
                        state_id = f"p{pos_index:04d}_y{yaw:03d}_h{horizon:+03d}"
                        event = teleport_full(controller, position, yaw, horizon)
                        success = bool(event.metadata.get("lastActionSuccess", False))
                        image_path = ""
                        if args.save_rgb and success:
                            image_path = str(rgb_dir / f"{state_id}.jpg")
                            cv2.imwrite(image_path, cv2.cvtColor(event.frame, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 90])

                        visible_types = sorted({obj.get("objectType") for obj in event.metadata.get("objects", []) if obj.get("visible", False)})
                        clear_targets = []
                        state_bbox = {}
                        for target_type in target_types:
                            ok, object_id, bbox, area_ratio, reason = is_clear_visible(event, target_type, cfg)
                            if ok:
                                clear_targets.append(target_type)
                                clear_visible[target_type].append(state_id)
                                state_bbox[target_type] = {
                                    "object_id": object_id,
                                    "bbox": bbox,
                                    "area_ratio": area_ratio,
                                    "reason": reason,
                                }
                        if state_bbox:
                            bbox_by_state[state_id] = state_bbox

                        state_rows.append({
                            "scene": scene,
                            "room_type": scene_record.get("room_type", "unknown"),
                            "split": scene_record.get("split", "manual"),
                            "state_id": state_id,
                            "position_id": pos_index,
                            "x": float(position["x"]),
                            "y": float(position.get("y", 0.0)),
                            "z": float(position["z"]),
                            "yaw": int(yaw),
                            "horizon": int(horizon),
                            "rgb_path": image_path,
                            "lastActionSuccess": success,
                            "visible_object_types_json": json.dumps(visible_types, ensure_ascii=False),
                            "clear_visible_targets_json": json.dumps(clear_targets, ensure_ascii=False),
                        })
                        if done % 250 == 0:
                            print(f"  {scene}: {done}/{total} states", flush=True)
        finally:
            controller.stop()

        df = pd.DataFrame(state_rows)
        df.to_parquet(states_path, index=False)
        df.to_csv(scene_dir / "states.csv", index=False)
        write_json(clear_visible, scene_dir / "clear_visible.json")
        write_json(bbox_by_state, scene_dir / "bboxes.json")
        write_json(
            {
                "scene": scene,
                "num_positions": int(len(df["position_id"].unique())) if not df.empty else 0,
                "num_states": int(len(df)),
                "num_targets": len(target_types),
                "states_path": str(states_path),
            },
            scene_dir / "cache_report.json",
        )
        print(f"wrote {states_path} ({len(df)} states)", flush=True)


if __name__ == "__main__":
    main()
