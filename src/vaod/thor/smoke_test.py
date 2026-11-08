import argparse
import json
from pathlib import Path

import yaml
import cv2

from vaod.thor.controller import make_controller


def load_config(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/vaod.yaml")
    parser.add_argument("--scene", default="FloorPlan1")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = Path("runs/debug")
    out_dir.mkdir(parents=True, exist_ok=True)

    controller = make_controller(cfg, args.scene)

    try:
        event = controller.step(action="GetReachablePositions")
        reachable_positions = event.metadata.get("actionReturn", [])

        event = controller.step(action="RotateRight")
        event = controller.step(action="LookDown")
        event = controller.step(action="MoveAhead")

        frame = event.frame
        rgb_path = out_dir / "smoke_rgb.png"
        cv2.imwrite(str(rgb_path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

        objects = event.metadata.get("objects", [])
        visible_objects = [o for o in objects if o.get("visible", False)]
        agent = event.metadata.get("agent", {})
        instance_boxes = getattr(event, "instance_detections2D", None)

        report = {
            "scene": args.scene,
            "rgb_shape": list(frame.shape),
            "lastAction": event.metadata.get("lastAction"),
            "lastActionSuccess": event.metadata.get("lastActionSuccess"),
            "errorMessage": event.metadata.get("errorMessage"),
            "agent": agent,
            "num_objects": len(objects),
            "num_visible_objects": len(visible_objects),
            "num_instance_detections2D": 0 if instance_boxes is None else len(instance_boxes),
            "num_reachable_positions": len(reachable_positions),
            "sample_visible_object_types": sorted(list({o.get("objectType") for o in visible_objects}))[:30],
            "rgb_saved_to": str(rgb_path),
        }

        report_path = out_dir / "smoke_report.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        print(json.dumps(report, indent=2, ensure_ascii=False))
        print(f"\n[OK] RGB saved to: {rgb_path}")
        print(f"[OK] report saved to: {report_path}")

    finally:
        controller.stop()


if __name__ == "__main__":
    main()
