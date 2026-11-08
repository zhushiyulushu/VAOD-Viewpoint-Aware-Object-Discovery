"""Convert raw AI2-THOR object metadata into scene target inventories.

The converted file is used only for offline teacher-label eligibility. It must
not be passed to PolicyObservation or model inputs.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

try:
    from .build_preference_labels import ensure_revision_output_path
except ImportError:  # pragma: no cover - direct script execution
    from build_preference_labels import ensure_revision_output_path


def read_json(path: str | Path) -> Any:
    """Read a JSON file."""

    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_target_types(path: str | Path) -> set[str]:
    """Load the predefined target category set."""

    payload = read_json(path)
    values = payload.get("target_types", payload) if isinstance(payload, Mapping) else payload
    targets = {str(value) for value in values} if values else set()
    if not targets:
        raise ValueError(f"Target definition file is empty: {path}")
    return targets


def scene_entries(raw: Any) -> list[dict[str, Any]]:
    """Normalize supported raw inventory layouts into scene dictionaries."""

    if isinstance(raw, list):
        if not all(isinstance(item, Mapping) for item in raw):
            raise ValueError("Raw scene list must contain mapping records")
        return [dict(item) for item in raw]
    if not isinstance(raw, Mapping):
        raise ValueError("Raw inventory must be a mapping or a list of scene records")
    if isinstance(raw.get("scenes"), list):
        if not all(isinstance(item, Mapping) for item in raw["scenes"]):
            raise ValueError("raw['scenes'] list must contain mapping records")
        return [dict(item) for item in raw["scenes"]]
    if isinstance(raw.get("scenes"), Mapping):
        entries = []
        for scene, value in raw["scenes"].items():
            if isinstance(value, Mapping):
                entries.append(dict(value, scene=scene))
            elif isinstance(value, list):
                entries.append({"scene": scene, "objects": value})
            else:
                raise ValueError(f"Scene {scene!r} must map to an object list or scene record")
        return entries
    if "objects" in raw or "metadata_objects" in raw:
        return [dict(raw)]
    if all(isinstance(value, (Mapping, list)) for value in raw.values()):
        entries = []
        for scene, value in raw.items():
            if isinstance(value, Mapping):
                if "objects" not in value and "metadata_objects" not in value:
                    raise ValueError(f"Scene record {scene!r} is missing objects")
                entries.append(dict(value, scene=scene))
            else:
                entries.append({"scene": scene, "objects": value})
        return entries
    raise ValueError("Unknown raw inventory format; expected scene records with objects")


def object_type_from_item(item: Any) -> str | None:
    """Extract an AI2-THOR objectType from one metadata item."""

    if isinstance(item, Mapping):
        value = item.get("objectType", item.get("object_type", item.get("type")))
        return str(value) if value is not None else None
    return str(item) if item is not None else None


def clear_visible_targets(entry: Mapping[str, Any], target_set: set[str]) -> set[str]:
    """Extract clear-visible categories for diagnostics only."""

    candidates: list[Any] = []
    for key in ("clear_visible_target_types", "clear_visible_targets", "targets_with_clear_visible", "clear_visible"):
        value = entry.get(key)
        if isinstance(value, list):
            candidates.extend(value)
        elif isinstance(value, Mapping):
            candidates.extend(value.keys())
    return {str(value) for value in candidates if str(value) in target_set}


def convert_inventory(raw: Any, target_types: set[str]) -> dict[str, Any]:
    """Convert raw scene metadata to the normalized inventory format.

    Inputs:
        raw: JSON payload produced from AI2-THOR metadata["objects"].
        target_types: Predefined target category set.

    Outputs:
        Dictionary with scene object types, target intersection, and
        clear-visible diagnostics.
    """

    if not target_types:
        raise ValueError("target_types must not be empty")

    scenes: dict[str, dict[str, Any]] = {}
    for entry in scene_entries(raw):
        scene = str(entry.get("scene", entry.get("scene_name", entry.get("name", ""))))
        if not scene:
            raise ValueError(f"Scene entry is missing a scene name: {entry}")
        objects = entry.get("objects", entry.get("metadata_objects", []))
        if not isinstance(objects, list):
            raise ValueError(f"Scene {scene!r} objects must be a list")
        object_types = sorted({obj_type for item in objects if (obj_type := object_type_from_item(item))})
        target_intersection = sorted(set(object_types) & target_types)
        scenes[scene] = {
            "object_types": target_intersection,
            "target_types": target_intersection,
            "all_object_types": object_types,
            "clear_visible_target_types": sorted(clear_visible_targets(entry, target_types)),
            "presence_source": "ai2thor_metadata_objects_objectType",
        }
    return {
        "format": "scene_object_inventory_v1",
        "presence_rule": "target presence is based only on AI2-THOR metadata objects[].objectType",
        "scenes": scenes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert raw AI2-THOR object metadata to scene inventories.")
    parser.add_argument("--raw", default="sensors_revision/outputs/checks/pilot_full_v1_object_inventory_raw.json")
    parser.add_argument("--targets", default="data/raw/target_types.json")
    parser.add_argument("--out", default="sensors_revision/outputs/rgb_cache/ithor/pilot_full_v1/scene_object_inventory.json")
    args = parser.parse_args()
    converted = convert_inventory(read_json(args.raw), load_target_types(args.targets))
    out = ensure_revision_output_path(args.out)
    out.write_text(json.dumps(converted, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"out": str(out), "scenes": sorted(converted["scenes"])}, indent=2))


if __name__ == "__main__":
    main()
