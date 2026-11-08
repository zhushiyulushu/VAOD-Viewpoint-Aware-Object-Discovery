from __future__ import annotations

from typing import Any


def _bbox_to_list(bbox: Any) -> list[float] | None:
    if bbox is None:
        return None
    values = list(bbox)
    if len(values) != 4:
        return None
    return [float(x) for x in values]


def is_clear_visible(event, target_type: str, cfg: dict[str, Any]):
    """
    Clear visual discovery criterion for the whole paper.

    Returns:
        success, best_object_id, best_bbox, area_ratio, reason
    """
    clear_cfg = cfg["clear_visible"]
    height = int(event.metadata.get("screenHeight", cfg["thor"]["height"]))
    width = int(event.metadata.get("screenWidth", cfg["thor"]["width"]))
    frame_area = max(1, height * width)
    detections = getattr(event, "instance_detections2D", None) or {}

    best = None
    reasons = []
    for obj in event.metadata.get("objects", []):
        if obj.get("objectType") != target_type:
            continue
        object_id = obj.get("objectId")
        if not obj.get("visible", False):
            reasons.append("metadata_not_visible")
            continue
        if object_id not in detections:
            reasons.append("missing_instance_bbox")
            continue
        bbox = _bbox_to_list(detections[object_id])
        if bbox is None:
            reasons.append("invalid_bbox_format")
            continue
        x1, y1, x2, y2 = bbox
        if x2 <= x1 or y2 <= y1:
            reasons.append("non_positive_bbox")
            continue
        box_w = x2 - x1
        box_h = y2 - y1
        if box_w < float(clear_cfg["min_box_width"]):
            reasons.append("bbox_too_narrow")
            continue
        if box_h < float(clear_cfg["min_box_height"]):
            reasons.append("bbox_too_short")
            continue
        area_ratio = (box_w * box_h) / frame_area
        if area_ratio < float(clear_cfg["min_area_ratio"]):
            reasons.append("bbox_area_too_small")
            continue
        if area_ratio > float(clear_cfg["max_area_ratio"]):
            reasons.append("bbox_area_too_large")
            continue
        if best is None or area_ratio > best[3]:
            best = (True, object_id, [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))], float(area_ratio), "clear_visible")

    if best is not None:
        return best
    reason = "target_not_in_scene_or_view" if not reasons else reasons[-1]
    return False, None, None, 0.0, reason
