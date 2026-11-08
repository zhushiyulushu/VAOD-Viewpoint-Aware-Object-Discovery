import argparse
import json
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


HEADER_H = 42
LABEL_H = 28
PANEL_W = 260
PANEL_H = 260
TOPDOWN_W = 560
TOPDOWN_H = 360
BG = (255, 255, 255)
TEXT = (25, 25, 25)
BLUE = (59, 110, 168)
ORANGE = (213, 94, 0)
GREEN = (0, 128, 92)
GREY = (120, 120, 120)
LIGHT_GREY = (222, 222, 222)


def font(size: int, bold: bool = False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def load_steps(results: Path, policy: str, episode_id: str) -> pd.DataFrame:
    steps = pd.read_json(results / policy / "step_results.jsonl", lines=True)
    return steps[steps["episode_id"] == episode_id].sort_values("step").reset_index(drop=True)


def draw_bbox(image: Image.Image, row: pd.Series, color=GREEN) -> Image.Image:
    out = image.copy()
    draw = ImageDraw.Draw(out)
    bbox = row.get("bbox")
    if isinstance(bbox, list) and len(bbox) == 4 and bool(row.get("clear_visible", False)):
        x1, y1, x2, y2 = [int(round(float(v))) for v in bbox]
        sx = out.width / 300.0
        sy = out.height / 300.0
        box = [int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy)]
        for i in range(3):
            draw.rectangle([box[0] - i, box[1] - i, box[2] + i, box[3] + i], outline=color)
        draw.text((max(2, box[0]), max(2, box[1] - 18)), "clear visible", fill=color, font=font(13, True))
    return out


def read_rgb(row: pd.Series) -> Image.Image:
    path = Path(str(row["rgb_path"]))
    image = Image.fromarray(imageio.imread(path)).convert("RGB")
    return image.resize((PANEL_W, PANEL_H), Image.Resampling.BILINEAR)


def frame_near_step(rows: pd.DataFrame, step: int) -> pd.Series:
    return rows.iloc[(rows["step"].astype(int) - int(step)).abs().argmin()]


def frame_at(rows: pd.DataFrame, which: str) -> pd.Series:
    if rows.empty:
        raise RuntimeError("Empty rollout rows.")
    if which == "start":
        return rows.iloc[0]
    if which == "mid":
        success_rows = rows[rows["clear_visible"].astype(bool)]
        end_step = int(success_rows.iloc[0]["step"]) if not success_rows.empty else int(rows.iloc[-1]["step"])
        mid_step = max(0, end_step // 2)
        return frame_near_step(rows, mid_step)
    if which == "success":
        success_rows = rows[rows["clear_visible"].astype(bool)]
        return success_rows.iloc[0] if not success_rows.empty else rows.iloc[-1]
    if which == "end":
        return rows.iloc[-1]
    raise ValueError(which)


def paste_panel(canvas: Image.Image, image: Image.Image, x: int, y: int, title: str, subtitle: str, border):
    draw = ImageDraw.Draw(canvas)
    canvas.paste(image, (x, y + LABEL_H))
    draw.rectangle([x, y + LABEL_H, x + PANEL_W, y + LABEL_H + PANEL_H], outline=border, width=3)
    draw.text((x + 4, y + 4), title, fill=TEXT, font=font(13, True))
    draw.text((x + 4, y + 18), subtitle, fill=(70, 70, 70), font=font(11))


def agent_xz(row: pd.Series) -> tuple[float, float]:
    agent = row.get("agent", {})
    pos = agent.get("position", {}) if isinstance(agent, dict) else {}
    return float(pos.get("x", 0.0)), float(pos.get("z", 0.0))


def agent_yaw(row: pd.Series) -> float:
    agent = row.get("agent", {})
    rot = agent.get("rotation", {}) if isinstance(agent, dict) else {}
    return float(rot.get("y", 0.0))


def draw_arrow(draw: ImageDraw.ImageDraw, xy: tuple[int, int], yaw: float, color, length: int = 13):
    # AI2-THOR yaw: 0 faces +z, 90 faces +x.
    rad = np.deg2rad(90.0 - yaw)
    x, y = xy
    x2 = x + int(length * np.cos(rad))
    y2 = y - int(length * np.sin(rad))
    draw.line([x, y, x2, y2], fill=color, width=2)
    for delta in (-0.65, 0.65):
        a = rad + np.pi + delta
        draw.line([x2, y2, x2 + int(6 * np.cos(a)), y2 - int(6 * np.sin(a))], fill=color, width=2)


def compact_actions(rows: pd.DataFrame, max_items: int = 26) -> str:
    names = {
        "MoveAhead": "M",
        "RotateLeft": "L",
        "RotateRight": "R",
        "LookUp": "U",
        "LookDown": "D",
        "START": "S",
    }
    values = [names.get(str(action), str(action)[:1]) for action in rows["action"].tolist()]
    if len(values) > max_items:
        half = max(1, max_items // 2)
        values = values[:half] + ["..."] + values[-half:]
    return " ".join(values)


def draw_wrapped(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, max_width: int, fill, text_font):
    x, y = xy
    words = text.split()
    line = ""
    for word in words:
        candidate = word if not line else f"{line} {word}"
        if draw.textlength(candidate, font=text_font) <= max_width:
            line = candidate
        else:
            if line:
                draw.text((x, y), line, fill=fill, font=text_font)
                y += 15
            line = word
    if line:
        draw.text((x, y), line, fill=fill, font=text_font)
        y += 15
    return y


def draw_star(draw: ImageDraw.ImageDraw, center: tuple[int, int], radius: int, color):
    x, y = center
    pts = []
    for i in range(10):
        r = radius if i % 2 == 0 else radius * 0.45
        a = -np.pi / 2 + i * np.pi / 5
        pts.append((x + int(r * np.cos(a)), y + int(r * np.sin(a))))
    draw.polygon(pts, fill=color)


def render_topdown_panel(scene: str, vaod: pd.DataFrame, scan: pd.DataFrame, viewpoint_dir: Path) -> Image.Image:
    state_path = viewpoint_dir / scene / "states.parquet"
    states = pd.read_parquet(state_path, columns=["x", "z", "position_id"]).drop_duplicates("position_id")
    points = [(float(r.x), float(r.z)) for r in states.itertuples(index=False)]
    for rows in [vaod, scan]:
        points.extend(agent_xz(row) for _, row in rows.iterrows())
    xs = [p[0] for p in points]
    zs = [p[1] for p in points]
    pad = 0.35
    min_x, max_x = min(xs) - pad, max(xs) + pad
    min_z, max_z = min(zs) - pad, max(zs) + pad
    scale = min((TOPDOWN_W - 40) / max(1e-6, max_x - min_x), (TOPDOWN_H - 52) / max(1e-6, max_z - min_z))

    def to_px(x, z):
        px = int(20 + (x - min_x) * scale)
        py = int(TOPDOWN_H - 28 - (z - min_z) * scale)
        return px, py

    image = Image.new("RGB", (TOPDOWN_W, TOPDOWN_H), (250, 250, 250))
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, TOPDOWN_W - 1, TOPDOWN_H - 1], outline=(90, 90, 90), width=2)
    for x, z in states[["x", "z"]].itertuples(index=False):
        px, py = to_px(float(x), float(z))
        draw.ellipse([px - 2, py - 2, px + 2, py + 2], fill=LIGHT_GREY)

    def draw_path(rows: pd.DataFrame, color, label: str, dashed: bool = False):
        pts = [to_px(*agent_xz(row)) for _, row in rows.iterrows()]
        if len(pts) >= 2:
            if dashed:
                for i in range(0, len(pts) - 1, 2):
                    draw.line([pts[i], pts[i + 1]], fill=color, width=2)
            else:
                draw.line(pts, fill=color, width=3)
        for i, pt in enumerate(pts):
            if i == 0:
                draw.ellipse([pt[0] - 6, pt[1] - 6, pt[0] + 6, pt[1] + 6], fill=color)
                draw.text((pt[0] + 7, pt[1] - 7), "start", fill=color, font=font(11, True))
            elif i == len(pts) - 1:
                if label == "VAOD":
                    draw_star(draw, pt, 8, color)
                    draw.text((pt[0] + 9, pt[1] - 8), "success", fill=color, font=font(11, True))
                else:
                    draw.rectangle([pt[0] - 5, pt[1] - 5, pt[0] + 5, pt[1] + 5], fill=color)
            elif i % max(1, len(pts) // 12) == 0:
                draw.ellipse([pt[0] - 3, pt[1] - 3, pt[0] + 3, pt[1] + 3], fill=color)
        for idx in np.linspace(0, max(0, len(rows) - 1), num=min(8, len(rows)), dtype=int):
            row = rows.iloc[int(idx)]
            draw_arrow(draw, to_px(*agent_xz(row)), agent_yaw(row), color, length=16)
        draw.text((12, 12 if label == "VAOD" else 30), label, fill=color, font=font(13, True))

    draw_path(scan, ORANGE, "Scan-Move", dashed=True)
    draw_path(vaod, BLUE, "VAOD", dashed=False)
    draw.text((12, TOPDOWN_H - 20), "gray dots: reachable positions; arrows: viewing direction", fill=GREY, font=font(11))
    return image


def render_case(case: dict, results: Path, viewpoint_dir: Path, out_dir: Path):
    episode_id = case["episode_id"]
    target = case["target_type"]
    scene = case["scene"]
    room = case["room_type"]
    vaod = load_steps(results, "vaod", episode_id)
    scan = load_steps(results, "scan_move", episode_id)

    success_row = frame_at(vaod, "success")
    success_step = int(success_row["step"])
    key_steps = sorted(set([0, max(1, success_step // 3), max(1, (2 * success_step) // 3), success_step]))
    panels = []
    for idx, step in enumerate(key_steps):
        row = frame_near_step(vaod, step)
        img = read_rgb(row)
        if int(row["step"]) == success_step and bool(row.get("clear_visible", False)):
            img = draw_bbox(img, row)
        title = "VAOD discovery" if int(row["step"]) == success_step else f"VAOD keyframe {idx}"
        panels.append((img, title, f"step {int(row['step'])}, action {row['action']}", BLUE))

    scan_row = frame_near_step(scan, min(success_step, int(scan["step"].max())))
    scan_img = read_rgb(scan_row)
    if bool(scan_row.get("clear_visible", False)):
        scan_img = draw_bbox(scan_img, scan_row, color=ORANGE)
    panels.append((scan_img, "Scan-Move at same step", f"step {int(scan_row['step'])}, action {scan_row['action']}", ORANGE))

    td = render_topdown_panel(scene, vaod[vaod["step"] <= success_step], scan[scan["step"] <= min(success_step, int(scan["step"].max()))], viewpoint_dir)
    td_title = "Actual top-down rollout trace"
    td_subtitle = "solid blue = VAOD, dashed orange = Scan-Move, star = VAOD discovery"

    cols = len(panels)
    margin = 18
    gap = 14
    w = margin * 2 + cols * PANEL_W + (cols - 1) * gap
    h = HEADER_H + LABEL_H + PANEL_H + 22 + LABEL_H + TOPDOWN_H + 62
    canvas = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(canvas)
    title = f"{scene} | {room} | target: {target} | episode: {episode_id}"
    draw.text((margin, 10), title, fill=TEXT, font=font(15, True))
    for i, (img, ptitle, subtitle, border) in enumerate(panels):
        x = margin + i * (PANEL_W + gap)
        paste_panel(canvas, img, x, HEADER_H, ptitle, subtitle, border)
    top_y = HEADER_H + LABEL_H + PANEL_H + 20
    draw.text((margin, top_y), td_title, fill=TEXT, font=font(14, True))
    draw.text((margin, top_y + 16), td_subtitle, fill=(70, 70, 70), font=font(11))
    canvas.paste(td, (margin, top_y + LABEL_H))
    action_x = margin + TOPDOWN_W + 18
    action_y = top_y + LABEL_H
    text_w = max(180, w - action_x - margin)
    draw.text((action_x, action_y), f"VAOD success step: {success_step}", fill=BLUE, font=font(13, True))
    y = draw_wrapped(
        draw,
        (action_x, action_y + 24),
        f"VAOD actions: {compact_actions(vaod[vaod['step'] <= success_step])}",
        text_w,
        fill=TEXT,
        text_font=font(11),
    )
    y += 8
    draw.text((action_x, y), f"Scan-Move same-step: {int(scan_row['step'])}", fill=ORANGE, font=font(13, True))
    y = draw_wrapped(
        draw,
        (action_x, y + 24),
        f"Scan actions: {compact_actions(scan[scan['step'] <= min(success_step, int(scan['step'].max()))])}",
        text_w,
        fill=TEXT,
        text_font=font(11),
    )
    draw_wrapped(
        draw,
        (action_x, y + 12),
        "This panel uses rollout logs only; the top-down trace is visualization, not model input.",
        text_w,
        fill=(70, 70, 70),
        text_font=font(11),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{episode_id.replace('|', '_')}_paper_panel.png"
    canvas.save(out_path)
    print(f"wrote {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Render static paper-quality qualitative case panels.")
    parser.add_argument("--cases", required=True)
    parser.add_argument("--results", required=True)
    parser.add_argument("--viewpoint_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--max_cases", type=int, default=6)
    args = parser.parse_args()

    cases = json.load(open(args.cases, "r", encoding="utf-8"))[: args.max_cases]
    for case in cases:
        render_case(case, Path(args.results), Path(args.viewpoint_dir), Path(args.out_dir))


if __name__ == "__main__":
    main()
