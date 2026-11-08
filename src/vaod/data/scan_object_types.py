import argparse
from collections import defaultdict
from pathlib import Path

import pandas as pd

from vaod.thor.controller import make_controller
from vaod.utils.io import load_config, read_split_records, write_json


DEFAULT_SEED_TARGETS = {
    "Apple",
    "Bread",
    "Bowl",
    "Cup",
    "Mug",
    "Plate",
    "Pot",
    "Pan",
    "Knife",
    "Fork",
    "Spoon",
    "Bottle",
    "Book",
    "Laptop",
    "RemoteControl",
    "CellPhone",
    "Pillow",
    "TeddyBear",
    "AlarmClock",
    "SoapBottle",
    "ToiletPaper",
    "Towel",
}

STRUCTURAL_OR_HARD_TARGETS = {
    "Floor",
    "Wall",
    "Ceiling",
    "Window",
    "Doorway",
    "RoomDecor",
    "CounterTop",
    "Shelf",
    "Cabinet",
    "Drawer",
    "Fridge",
    "Microwave",
    "StoveBurner",
    "Sink",
    "Bathtub",
    "ShowerCurtain",
    "ShowerDoor",
    "Toilet",
    "Bed",
    "Sofa",
    "ArmChair",
    "DiningTable",
    "CoffeeTable",
    "SideTable",
    "TVStand",
    "Dresser",
    "Desk",
    "GarbageCan",
    "LightSwitch",
    "Outlet",
    "Painting",
    "Poster",
    "Blinds",
    "Curtains",
    "Mirror",
    "Rug",
}


def scan_scene(cfg, scene: str) -> list[dict]:
    controller = make_controller(cfg, scene)
    try:
        event = controller.last_event
        return list(event.metadata.get("objects", []))
    finally:
        controller.stop()


def main():
    parser = argparse.ArgumentParser(description="Scan iTHOR object type distributions by scene split.")
    parser.add_argument("--config", default="configs/vaod.yaml")
    parser.add_argument("--split", default="data/splits/scene_split.json")
    parser.add_argument("--out_csv", default="data/raw/object_type_distribution.csv")
    parser.add_argument("--out_targets", default="data/raw/target_types.json")
    parser.add_argument("--limit_scenes", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    records = read_split_records(args.split, ["train", "val", "test"])
    if args.limit_scenes is not None:
        records = records[: args.limit_scenes]

    by_type = defaultdict(lambda: {
        "object_type": None,
        "num_instances": 0,
        "scenes": set(),
        "train_scenes": set(),
        "val_scenes": set(),
        "test_scenes": set(),
        "room_types": set(),
        "kitchen_scenes": set(),
        "living_room_scenes": set(),
        "bedroom_scenes": set(),
        "bathroom_scenes": set(),
    })

    scene_errors = []
    for index, scene_record in enumerate(records, start=1):
        scene = scene_record["scene"]
        split = scene_record["split"]
        room_type = scene_record["room_type"]
        print(f"[{index}/{len(records)}] scanning {scene} ({split}, {room_type})", flush=True)
        try:
            objects = scan_scene(cfg, scene)
        except Exception as exc:
            scene_errors.append({"scene": scene, "error": repr(exc)})
            continue

        seen_in_scene = defaultdict(int)
        for obj in objects:
            object_type = obj.get("objectType")
            if not object_type:
                continue
            seen_in_scene[object_type] += 1
        for object_type, count in seen_in_scene.items():
            row = by_type[object_type]
            row["object_type"] = object_type
            row["num_instances"] += int(count)
            row["scenes"].add(scene)
            row[f"{split}_scenes"].add(scene)
            row["room_types"].add(room_type)
            row[f"{room_type}_scenes"].add(scene)

    rows = []
    for object_type, row in by_type.items():
        flat = {"object_type": object_type, "num_instances": row["num_instances"]}
        for key, value in row.items():
            if key in {"object_type", "num_instances"}:
                continue
            flat[f"num_{key}"] = len(value)
        flat["excluded_structural_or_hard"] = object_type in STRUCTURAL_OR_HARD_TARGETS
        flat["seed_target"] = object_type in DEFAULT_SEED_TARGETS
        flat["has_train_val_test"] = all(flat[f"num_{split}_scenes"] > 0 for split in ["train", "val", "test"])
        flat["candidate_target"] = (
            not flat["excluded_structural_or_hard"]
            and flat["has_train_val_test"]
            and (flat["num_room_types"] >= 2 or flat["seed_target"])
        )
        rows.append(flat)

    df = pd.DataFrame(rows).sort_values(["candidate_target", "num_scenes", "object_type"], ascending=[False, False, True])
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    target_types = df.loc[df["candidate_target"], "object_type"].tolist()
    write_json(
        {
            "target_types": target_types,
            "selection_rule": "present in train/val/test, not structural/hard, and appears in >=2 room types or in seed targets",
            "num_target_types": len(target_types),
            "source_distribution_csv": str(out_csv),
            "scene_errors": scene_errors,
        },
        args.out_targets,
    )
    print(f"wrote {out_csv}")
    print(f"wrote {args.out_targets} with {len(target_types)} target types")
    if scene_errors:
        print(f"WARNING: {len(scene_errors)} scenes failed; inspect target json scene_errors")


if __name__ == "__main__":
    main()
