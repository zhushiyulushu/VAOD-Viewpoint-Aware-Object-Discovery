from __future__ import annotations

from typing import Any



def make_controller(cfg: dict[str, Any], scene: str):
    try:
        from ai2thor.controller import Controller
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("AI2-THOR is required only for live simulator commands; cached data/evaluation code can run without it.") from exc

    thor_cfg = cfg["thor"]
    kwargs = {
        "scene": scene,
        "width": int(thor_cfg["width"]),
        "height": int(thor_cfg["height"]),
        "gridSize": float(thor_cfg["grid_size"]),
        "rotateStepDegrees": float(thor_cfg["rotate_step_degrees"]),
        "visibilityDistance": float(thor_cfg["visibility_distance"]),
        "renderInstanceSegmentation": bool(thor_cfg["render_instance_segmentation"]),
        "fieldOfView": int(thor_cfg["field_of_view"]),
    }
    if bool(thor_cfg.get("cloud_rendering", False)):
        from ai2thor.platform import CloudRendering

        kwargs["platform"] = CloudRendering
    return Controller(**kwargs)


def teleport_full(controller, position: dict[str, float], yaw: float, horizon: float):
    event = controller.step(
        action="TeleportFull",
        x=float(position["x"]),
        y=float(position.get("y", 0.900999128818512)),
        z=float(position["z"]),
        rotation={"x": 0.0, "y": float(yaw), "z": 0.0},
        horizon=float(horizon),
        standing=True,
        forceAction=True,
    )
    if event.metadata.get("lastActionSuccess", False):
        return event

    # Some AI2-THOR versions accept explicit position instead of x/y/z.
    event = controller.step(
        action="TeleportFull",
        position={"x": float(position["x"]), "y": float(position.get("y", 0.900999128818512)), "z": float(position["z"])},
        rotation={"x": 0.0, "y": float(yaw), "z": 0.0},
        horizon=float(horizon),
        standing=True,
        forceAction=True,
    )
    return event


def rounded_position_key(position: dict[str, float], ndigits: int = 3) -> tuple[float, float]:
    return (round(float(position["x"]), ndigits), round(float(position["z"]), ndigits))


def normalize_yaw(yaw: float) -> int:
    return int(round(float(yaw) / 90.0) * 90) % 360
