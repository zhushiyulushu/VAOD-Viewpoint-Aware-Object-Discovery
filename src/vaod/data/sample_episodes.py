import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from vaod.thor.controller import make_controller, normalize_yaw, teleport_full
from vaod.thor.visibility import is_clear_visible
from vaod.utils.io import append_jsonl, iter_jsonl, load_config, read_split_records, read_target_types, refuse_nonempty_jsonl_outputs, str_to_bool
from vaod.utils.seeding import seed_everything


def episode_id(scene: str, target_type: str, position: dict, yaw: int, horizon: int, index: int) -> str:
    x = round(float(position["x"]), 3)
    z = round(float(position["z"]), 3)
    return f"{scene}|{target_type}|{x:+.3f}|{z:+.3f}|yaw{yaw}|h{horizon}|{index:04d}"


def existing_ids(path: Path) -> set[str]:
    ids = set()
    if path.exists():
        for row in iter_jsonl(path):
            ids.add(row["episode_id"])
    return ids


def scene_targets(event, target_types: set[str]) -> list[str]:
    present = {obj.get("objectType") for obj in event.metadata.get("objects", [])}
    return sorted(present & target_types)


def main():
    parser = argparse.ArgumentParser(description="Sample train/val/test object discovery episodes.")
    parser.add_argument("--config", default="configs/vaod.yaml")
    parser.add_argument("--split", default="data/splits/scene_split.json")
    parser.add_argument("--targets", default="data/raw/target_types.json")
    parser.add_argument("--out_dir", default="data/episodes")
    parser.add_argument("--split_names", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--scenes", nargs="*", default=None)
    parser.add_argument("--episodes_per_scene", type=int, default=None)
    parser.add_argument("--resume", type=str_to_bool, default=True)
    parser.add_argument("--max_attempt_factor", type=int, default=40)
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg["project"].get("seed", 42))
    seed_everything(seed)
    rng = random.Random(seed)
    target_types = set(read_target_types(args.targets))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    split_records = read_split_records(args.split, args.split_names)
    if args.scenes:
        wanted = set(args.scenes)
        split_records = [record for record in split_records if record["scene"] in wanted]

    stats = []
    for split_name in args.split_names:
        episodes_per_scene = int(args.episodes_per_scene or cfg["data"][f"{split_name}_episodes_per_scene"])
        split_path = out_dir / f"{split_name}_episodes.jsonl"
        refuse_nonempty_jsonl_outputs([split_path], resume=args.resume)
        done = existing_ids(split_path) if args.resume else set()
        split_scenes = [record for record in split_records if record["split"] == split_name]
        for scene_record in split_scenes:
            scene = scene_record["scene"]
            room_type = scene_record["room_type"]
            print(f"sampling {split_name} {scene}", flush=True)
            controller = make_controller(cfg, scene)
            accepted = 0
            attempts = 0
            reachable = []
            targets_in_scene = []
            reject_reasons = Counter()
            try:
                event = controller.step(action="GetReachablePositions")
                reachable = event.metadata.get("actionReturn", []) or []
                targets_in_scene = scene_targets(controller.last_event, target_types)
                if not reachable or not targets_in_scene:
                    stats.append({
                        "split": split_name,
                        "scene": scene,
                        "room_type": room_type,
                        "accepted": 0,
                        "attempts": 0,
                        "num_reachable": len(reachable),
                        "num_targets_in_scene": len(targets_in_scene),
                        "main_reject_reason": "no_reachable_or_no_targets",
                    })
                    continue

                max_attempts = episodes_per_scene * int(args.max_attempt_factor)
                yaw_choices = [normalize_yaw(x) for x in cfg["viewpoints"]["yaw_degrees"]]
                horizon_choices = [int(x) for x in cfg["viewpoints"]["camera_horizons"]]
                while accepted < episodes_per_scene and attempts < max_attempts:
                    attempts += 1
                    position = rng.choice(reachable)
                    target_type = rng.choice(targets_in_scene)
                    yaw = rng.choice(yaw_choices)
                    horizon = rng.choice(horizon_choices)
                    eid = episode_id(scene, target_type, position, yaw, horizon, accepted + attempts)
                    if eid in done:
                        accepted += 1
                        continue
                    event = teleport_full(controller, position, yaw, horizon)
                    if not event.metadata.get("lastActionSuccess", False):
                        reject_reasons["teleport_failed"] += 1
                        continue
                    success, object_id, bbox, area_ratio, reason = is_clear_visible(event, target_type, cfg)
                    if success:
                        reject_reasons["initially_clear_visible"] += 1
                        continue
                    record = {
                        "episode_id": eid,
                        "split": split_name,
                        "scene": scene,
                        "room_type": room_type,
                        "target_type": target_type,
                        "initial_position": {"x": float(position["x"]), "y": float(position.get("y", 0.0)), "z": float(position["z"])},
                        "initial_rotation_y": int(yaw),
                        "initial_camera_horizon": int(horizon),
                        "initial_target_clear_visible": False,
                        "clear_visible_reason": reason,
                        "max_steps": int(cfg["task"]["max_steps"]),
                    }
                    append_jsonl(record, split_path)
                    done.add(eid)
                    accepted += 1
            finally:
                controller.stop()

            stats.append({
                "split": split_name,
                "scene": scene,
                "room_type": room_type,
                "accepted": accepted,
                "attempts": attempts,
                "num_reachable": len(reachable),
                "num_targets_in_scene": len(targets_in_scene),
                "reject_reasons_json": json.dumps(dict(reject_reasons), ensure_ascii=False),
            })

    stats_path = out_dir / "episode_stats.csv"
    pd.DataFrame(stats).to_csv(stats_path, index=False)
    print(f"wrote {stats_path}")


if __name__ == "__main__":
    main()
