import argparse
import csv
import json
from pathlib import Path


ROOM_SPECS = {
    "kitchen": ("FloorPlan", 1),
    "living_room": ("FloorPlan", 201),
    "bedroom": ("FloorPlan", 301),
    "bathroom": ("FloorPlan", 401),
}


def build_split_records():
    records = []
    split_by_scene = {"train": [], "val": [], "test": []}

    for room_type, (prefix, start) in ROOM_SPECS.items():
        for offset in range(30):
            scene = f"{prefix}{start + offset}"
            if offset < 20:
                split = "train"
            elif offset < 25:
                split = "val"
            else:
                split = "test"
            record = {"scene": scene, "room_type": room_type, "split": split}
            records.append(record)
            split_by_scene[split].append(record)

    return records, split_by_scene


def main():
    parser = argparse.ArgumentParser(
        description="Build the standard iTHOR scene-level train/val/test split."
    )
    parser.add_argument("--out_json", default="data/splits/scene_split.json")
    parser.add_argument("--out_csv", default="data/splits/scene_split.csv")
    args = parser.parse_args()

    records, split_by_scene = build_split_records()

    out_json = Path(args.out_json)
    out_csv = Path(args.out_csv)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "meta": {
            "name": "standard_ithor_scene_split",
            "num_scenes": len(records),
            "rule": "per room type: first 20 train, next 5 val, last 5 test",
        },
        "splits": split_by_scene,
    }
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["scene", "room_type", "split"])
        writer.writeheader()
        writer.writerows(records)

    counts = {}
    for record in records:
        counts.setdefault(record["split"], 0)
        counts[record["split"]] += 1
    print(json.dumps({"out_json": str(out_json), "out_csv": str(out_csv), "counts": counts}, indent=2))


if __name__ == "__main__":
    main()
