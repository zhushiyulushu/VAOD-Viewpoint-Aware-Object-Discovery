import argparse
import json
import math
import re
from pathlib import Path

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.patches import FancyArrowPatch, Rectangle
from PIL import Image, ImageDraw, ImageFont


BLUE = "#3B6EA8"
GREEN = "#009E73"
RED = "#B2182B"
FLOOR = "#F3F1EA"
WALL = "#292929"
GRID = "#D9D5C8"


def font(size: int, bold: bool = False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.+-]+", "_", value).strip("_")


def load_rollout(results: Path):
    ep = pd.read_json(results / "vaod" / "episode_results.jsonl", lines=True)
    steps = pd.read_json(results / "vaod" / "step_results.jsonl", lines=True)
    return ep, steps


def agent_xz(row) -> tuple[float, float]:
    agent = row.get("agent", {}) if isinstance(row, dict) else getattr(row, "agent", {})
    pos = agent.get("position", {}) if isinstance(agent, dict) else {}
    return float(pos.get("x", 0.0)), float(pos.get("z", 0.0))


def agent_yaw(row) -> float:
    agent = row.get("agent", {}) if isinstance(row, dict) else getattr(row, "agent", {})
    rot = agent.get("rotation", {}) if isinstance(agent, dict) else {}
    return float(rot.get("y", 0.0))


def parse_object_xyz(object_id) -> tuple[float, float] | None:
    if not isinstance(object_id, str):
        return None
    parts = object_id.split("|")
    if len(parts) < 4:
        return None
    try:
        return float(parts[-3]), float(parts[-1])
    except ValueError:
        return None


def path_length(rows: pd.DataFrame) -> float:
    pts = [agent_xz(row) for _, row in rows.sort_values("step").iterrows()]
    return float(sum(math.dist(a, b) for a, b in zip(pts, pts[1:])))


def select_cases(episodes: pd.DataFrame, steps: pd.DataFrame, num_cases: int, min_step: int, max_step: int, min_path: float):
    rows = []
    for ep in episodes[episodes["success"].astype(bool)].itertuples(index=False):
        first_step = int(ep.first_discovery_step)
        if first_step < min_step or first_step > max_step:
            continue
        s = steps[(steps["episode_id"] == ep.episode_id) & (steps["step"].astype(int) <= first_step)]
        length = path_length(s)
        if length < min_path:
            continue
        rows.append({
            "episode_id": ep.episode_id,
            "scene": ep.scene,
            "room_type": ep.room_type,
            "target_type": ep.target_type,
            "first_discovery_step": first_step,
            "path_length": length,
        })
    df = pd.DataFrame(rows)
    selected = []
    if df.empty:
        return selected
    per_room = max(1, math.ceil(num_cases / max(1, df["room_type"].nunique())))
    for _, group in df.sort_values(["first_discovery_step", "path_length"], ascending=[True, False]).groupby("room_type"):
        selected.extend(group.head(per_room).to_dict("records"))
    selected = sorted(selected, key=lambda x: (x["room_type"], x["first_discovery_step"]))[:num_cases]
    return selected


def read_rgb(row: pd.Series, size=(240, 240)) -> Image.Image:
    img = Image.fromarray(imageio.imread(str(row["rgb_path"]))).convert("RGB")
    return img.resize(size, Image.Resampling.BILINEAR)


def draw_bbox(img: Image.Image, row: pd.Series) -> Image.Image:
    out = img.copy()
    bbox = row.get("bbox")
    if isinstance(bbox, list) and len(bbox) == 4 and bool(row.get("clear_visible", False)):
        draw = ImageDraw.Draw(out)
        sx = out.width / 300.0
        sy = out.height / 300.0
        x1, y1, x2, y2 = [int(round(float(v))) for v in bbox]
        box = [int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy)]
        for i in range(3):
            draw.rectangle([box[0] - i, box[1] - i, box[2] + i, box[3] + i], outline=(0, 140, 95))
        draw.text((max(4, box[0]), max(4, box[1] - 17)), "clear target", fill=(0, 120, 80), font=font(12, True))
    return out


def render_rgb_panel(case: dict, rows: pd.DataFrame, out_dir: Path):
    success_step = int(case["first_discovery_step"])
    key_steps = sorted(set([0, max(1, success_step // 3), max(1, (2 * success_step) // 3), success_step]))
    panel_w, panel_h = 240, 240
    label_h, header_h, gap, margin = 42, 54, 16, 18
    canvas = Image.new("RGB", (margin * 2 + len(key_steps) * panel_w + (len(key_steps) - 1) * gap, header_h + label_h + panel_h + 20), "white")
    draw = ImageDraw.Draw(canvas)
    title = f"{case['scene']} | {case['room_type']} | target: {case['target_type']} | discovery step: {success_step}"
    draw.text((margin, 14), title, fill=(25, 25, 25), font=font(16, True))
    for idx, step in enumerate(key_steps):
        row = rows.iloc[(rows["step"].astype(int) - step).abs().argmin()]
        img = read_rgb(row, (panel_w, panel_h))
        if int(row["step"]) == success_step:
            img = draw_bbox(img, row)
        x = margin + idx * (panel_w + gap)
        y = header_h + label_h
        canvas.paste(img, (x, y))
        draw.rectangle([x, y, x + panel_w, y + panel_h], outline=(59, 110, 168), width=2)
        draw.text((x, header_h + 4), f"step {int(row['step'])}", fill=(25, 25, 25), font=font(13, True))
        draw.text((x, header_h + 21), f"action: {row['action']}", fill=(70, 70, 70), font=font(11))
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{slug(case['episode_id'])}_rgb_panel"
    canvas.save(out_dir / f"{stem}.png")
    canvas.save(out_dir / f"{stem}.pdf")


def state_positions(viewpoint_dir: Path, scene: str) -> pd.DataFrame:
    path = viewpoint_dir / scene / "states.parquet"
    return pd.read_parquet(path, columns=["position_id", "x", "z"]).drop_duplicates("position_id")


def infer_grid(points: pd.DataFrame) -> float:
    values = sorted(set(round(float(v), 4) for v in pd.concat([points["x"], points["z"]])))
    diffs = [b - a for a, b in zip(values, values[1:]) if b - a > 1e-4]
    return float(np.median(diffs)) if diffs else 0.25


def boundary_segments(points: pd.DataFrame, grid: float):
    centers = {(round(float(r.x), 3), round(float(r.z), 3)) for r in points.itertuples(index=False)}
    half = grid / 2.0
    segs = []
    for x, z in centers:
        if (round(x - grid, 3), z) not in centers:
            segs.append(((x - half, z - half), (x - half, z + half)))
        if (round(x + grid, 3), z) not in centers:
            segs.append(((x + half, z - half), (x + half, z + half)))
        if (x, round(z - grid, 3)) not in centers:
            segs.append(((x - half, z - half), (x + half, z - half)))
        if (x, round(z + grid, 3)) not in centers:
            segs.append(((x - half, z + half), (x + half, z + half)))
    return segs


def yaw_vector(yaw: float, length: float):
    rad = math.radians(float(yaw))
    return length * math.sin(rad), length * math.cos(rad)


def render_topdown(case: dict, rows: pd.DataFrame, viewpoint_dir: Path, out_dir: Path):
    points = state_positions(viewpoint_dir, case["scene"])
    grid = infer_grid(points)
    fig, ax = plt.subplots(figsize=(7.0, 7.0))
    half = grid / 2.0
    floor = PatchCollection(
        [Rectangle((float(r.x) - half, float(r.z) - half), grid, grid) for r in points.itertuples(index=False)],
        facecolor=FLOOR,
        edgecolor=GRID,
        linewidth=0.35,
        zorder=1,
    )
    ax.add_collection(floor)
    segs = boundary_segments(points, grid)
    if segs:
        ax.add_collection(LineCollection(segs, colors=WALL, linewidths=1.6, zorder=2))
    ax.scatter(points["x"], points["z"], s=5, color="#BFB8AA", alpha=0.55, zorder=3)
    xy = np.array([agent_xz(row) for _, row in rows.iterrows()], dtype=float)
    ax.plot(xy[:, 0], xy[:, 1], color=BLUE, linewidth=2.7, zorder=7, label="VAOD trajectory")
    ax.scatter(xy[:, 0], xy[:, 1], s=24, color=BLUE, edgecolor="white", linewidth=0.5, zorder=8)
    ax.scatter([xy[0, 0]], [xy[0, 1]], s=100, marker="o", color=GREEN, edgecolor="white", linewidth=1.0, zorder=12, label="start")
    ax.scatter([xy[-1, 0]], [xy[-1, 1]], s=150, marker="*", color=BLUE, edgecolor="white", linewidth=0.8, zorder=13, label="discovery")
    for idx in np.linspace(0, len(rows) - 1, num=min(10, len(rows)), dtype=int):
        row = rows.iloc[int(idx)]
        x, z = agent_xz(row)
        dx, dz = yaw_vector(agent_yaw(row), 0.18)
        ax.add_patch(FancyArrowPatch((x, z), (x + dx, z + dz), arrowstyle="-|>", mutation_scale=11, color=BLUE, linewidth=1.2, zorder=14))
    success_rows = rows[rows["clear_visible"].astype(bool)]
    if not success_rows.empty:
        obj_xy = parse_object_xyz(success_rows.iloc[0].get("object_id"))
        if obj_xy:
            ax.scatter([obj_xy[0]], [obj_xy[1]], s=160, marker="X", color=RED, edgecolor="white", linewidth=1.0, zorder=20, label="target")
            ax.text(obj_xy[0] + 0.08, obj_xy[1] + 0.08, "target", color=RED, fontsize=9, weight="bold")
    xs = list(points["x"]) + list(xy[:, 0])
    zs = list(points["z"]) + list(xy[:, 1])
    pad = max(0.55, grid * 2)
    ax.set_xlim(min(xs) - pad, max(xs) + pad)
    ax.set_ylim(min(zs) - pad, max(zs) + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("AI2-THOR x")
    ax.set_ylabel("AI2-THOR z")
    ax.set_title(f"{case['scene']} | {case['room_type']} | {case['target_type']}", fontsize=11)
    ax.grid(False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{slug(case['episode_id'])}_topdown"
    fig.savefig(out_dir / f"{stem}.png", dpi=260)
    fig.savefig(out_dir / f"{stem}.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Render VAOD qualitative case studies from final rollout logs.")
    parser.add_argument("--results", required=True, help="Rollout root containing vaod/episode_results.jsonl and vaod/step_results.jsonl.")
    parser.add_argument("--viewpoint_dir", default="data/viewpoints")
    parser.add_argument("--out_dir", default="reproduced/qualitative_cases/manual_run")
    parser.add_argument("--num_cases", type=int, default=4)
    parser.add_argument("--min_step", type=int, default=12)
    parser.add_argument("--max_step", type=int, default=80)
    parser.add_argument("--min_path_length", type=float, default=0.25)
    args = parser.parse_args()

    results = Path(args.results)
    out_dir = Path(args.out_dir)
    episodes, steps = load_rollout(results)
    cases = select_cases(episodes, steps, args.num_cases, args.min_step, args.max_step, args.min_path_length)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "selected_cases.json").write_text(json.dumps(cases, indent=2, ensure_ascii=False), encoding="utf-8")
    for case in cases:
        rows = steps[(steps["episode_id"] == case["episode_id"]) & (steps["step"].astype(int) <= int(case["first_discovery_step"]))].sort_values("step").reset_index(drop=True)
        render_rgb_panel(case, rows, out_dir)
        render_topdown(case, rows, Path(args.viewpoint_dir), out_dir)
    print(f"wrote {len(cases)} VAOD case studies to {out_dir}")


if __name__ == "__main__":
    main()
