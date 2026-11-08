import argparse
import json
import math
import re
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle


POLICY_STYLE = {
    "vaod": {"label": "VAOD", "color": "#1f6fb2", "lw": 2.8, "z": 8},
    "vaod_scanfast": {"label": "VAOD-ScanFast", "color": "#006d5b", "lw": 2.6, "z": 8},
    "vaod_refine": {"label": "VAOD-Refine", "color": "#006d5b", "lw": 2.8, "z": 8},
    "paper_iom": {"label": "IOM-adapted", "color": "#7a3db8", "lw": 2.2, "z": 6},
    "scan_move": {"label": "Scan-Move", "color": "#d55e00", "lw": 2.2, "z": 6},
    "random": {"label": "Random", "color": "#777777", "lw": 1.8, "z": 5},
}
DEFAULT_POLICIES = ["scan_move", "vaod"]


def load_cases(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, list):
        raise ValueError(f"Expected a list of cases in {path}")
    return payload


def parse_policy_results(values: list[str] | None) -> dict[str, Path]:
    mapping = {}
    for value in values or []:
        if "=" not in value:
            raise ValueError(f"Expected policy=path, got {value!r}")
        policy, path = value.split("=", 1)
        mapping[policy] = Path(path)
    return mapping


def load_policy_steps(results: Path, policies: Iterable[str], policy_results: dict[str, Path] | None = None) -> dict[str, pd.DataFrame]:
    out = {}
    policy_results = policy_results or {}
    for policy in policies:
        root = policy_results.get(policy, results)
        direct = root / "step_results.jsonl"
        nested = root / policy / "step_results.jsonl"
        path = direct if direct.exists() else nested
        if path.exists():
            out[policy] = pd.read_json(path, lines=True)
        else:
            print(f"warning: no step_results.jsonl for policy={policy} under {root}")
    return out


def state_positions(viewpoint_dir: Path, scene: str) -> pd.DataFrame:
    path = viewpoint_dir / scene / "states.parquet"
    if path.exists():
        df = pd.read_parquet(path, columns=["position_id", "x", "z"])
    else:
        path = viewpoint_dir / scene / "states.csv"
        df = pd.read_csv(path, usecols=["position_id", "x", "z"])
    return df.drop_duplicates("position_id").sort_values("position_id").reset_index(drop=True)


def infer_grid_size(points: pd.DataFrame) -> float:
    values = sorted(set(round(float(v), 4) for v in pd.concat([points["x"], points["z"]])))
    diffs = [b - a for a, b in zip(values, values[1:]) if b - a > 1e-4]
    if not diffs:
        return 0.25
    return float(np.median(diffs))


def agent_xz(row: pd.Series) -> tuple[float, float]:
    agent = row.get("agent", {})
    pos = agent.get("position", {}) if isinstance(agent, dict) else {}
    return float(pos.get("x", 0.0)), float(pos.get("z", 0.0))


def agent_yaw(row: pd.Series) -> float:
    agent = row.get("agent", {})
    rot = agent.get("rotation", {}) if isinstance(agent, dict) else {}
    return float(rot.get("y", 0.0))


def yaw_vector(yaw: float, length: float) -> tuple[float, float]:
    rad = math.radians(float(yaw))
    return length * math.sin(rad), length * math.cos(rad)


def parse_object_xyz(object_id: object) -> tuple[float, float, float] | None:
    if not isinstance(object_id, str):
        return None
    parts = object_id.split("|")
    if len(parts) < 4:
        return None
    try:
        return float(parts[-3]), float(parts[-2]), float(parts[-1])
    except ValueError:
        return None


def episode_slug(episode_id: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.+-]+", "_", episode_id)
    return slug.strip("_")


def boundary_segments(points: pd.DataFrame, grid: float) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    centers = {(round(float(r.x), 3), round(float(r.z), 3)) for r in points.itertuples(index=False)}
    half = grid / 2.0
    segs = []
    for x, z in centers:
        neighbors = {
            "west": (round(x - grid, 3), z),
            "east": (round(x + grid, 3), z),
            "south": (x, round(z - grid, 3)),
            "north": (x, round(z + grid, 3)),
        }
        if neighbors["west"] not in centers:
            segs.append(((x - half, z - half), (x - half, z + half)))
        if neighbors["east"] not in centers:
            segs.append(((x + half, z - half), (x + half, z + half)))
        if neighbors["south"] not in centers:
            segs.append(((x - half, z - half), (x + half, z - half)))
        if neighbors["north"] not in centers:
            segs.append(((x - half, z + half), (x + half, z + half)))
    return segs


def draw_layout(ax, points: pd.DataFrame):
    grid = infer_grid_size(points)
    half = grid / 2.0
    floor_patches = [Rectangle((float(r.x) - half, float(r.z) - half), grid, grid) for r in points.itertuples(index=False)]
    floor = PatchCollection(
        floor_patches,
        facecolor="#f3f1ea",
        edgecolor="#d9d5c8",
        linewidth=0.35,
        zorder=1,
    )
    ax.add_collection(floor)
    segs = boundary_segments(points, grid)
    if segs:
        walls = LineCollection(segs, colors="#292929", linewidths=1.7, zorder=2, capstyle="projecting")
        ax.add_collection(walls)
    ax.scatter(points["x"], points["z"], s=5, color="#c6c2b7", alpha=0.55, zorder=3)
    return grid


def first_success_row(rows: pd.DataFrame) -> pd.Series | None:
    if rows.empty or "clear_visible" not in rows:
        return None
    ok = rows[rows["clear_visible"].astype(bool)]
    if ok.empty:
        return None
    return ok.iloc[0]


def draw_policy_path(ax, rows: pd.DataFrame, policy: str, max_step: int | None = None):
    if rows.empty:
        return None
    rows = rows.sort_values("step").reset_index(drop=True)
    if max_step is not None:
        rows = rows[rows["step"].astype(int) <= max_step].reset_index(drop=True)
    if rows.empty:
        return None
    style = POLICY_STYLE.get(policy, {"label": policy, "color": "#555555", "lw": 2.0, "z": 6})
    xy = np.array([agent_xz(row) for _, row in rows.iterrows()], dtype=float)
    ax.plot(
        xy[:, 0],
        xy[:, 1],
        color=style["color"],
        linewidth=style["lw"],
        alpha=0.95,
        zorder=style["z"],
        solid_capstyle="round",
        label=style["label"],
    )
    ax.scatter(xy[:, 0], xy[:, 1], s=20, color=style["color"], edgecolor="white", linewidth=0.55, zorder=style["z"] + 0.5)
    start = xy[0]
    end = xy[-1]
    ax.scatter([start[0]], [start[1]], s=95, marker="o", color=style["color"], edgecolor="white", linewidth=1.0, zorder=20)
    ax.scatter([end[0]], [end[1]], s=130, marker="*", color=style["color"], edgecolor="white", linewidth=0.8, zorder=21)

    arrow_count = min(10, len(rows))
    if arrow_count > 0:
        for idx in np.linspace(0, len(rows) - 1, arrow_count, dtype=int):
            row = rows.iloc[int(idx)]
            x, z = agent_xz(row)
            dx, dz = yaw_vector(agent_yaw(row), 0.18)
            arr = FancyArrowPatch(
                (x, z),
                (x + dx, z + dz),
                arrowstyle="-|>",
                mutation_scale=10,
                color=style["color"],
                linewidth=1.15,
                zorder=22,
            )
            ax.add_patch(arr)
    return rows


def target_from_rows(rows_by_policy: dict[str, pd.DataFrame]) -> tuple[float, float, str] | None:
    for rows in rows_by_policy.values():
        row = first_success_row(rows)
        if row is None:
            continue
        xyz = parse_object_xyz(row.get("object_id"))
        if xyz is None:
            continue
        return xyz[0], xyz[2], str(row.get("object_id"))
    return None


def render_case(case: dict, steps_by_policy: dict[str, pd.DataFrame], viewpoint_dir: Path, out_dir: Path, policies: list[str]):
    episode_id = case["episode_id"]
    scene = case["scene"]
    target = case.get("target_type", "target")
    room = case.get("room_type", "room")
    points = state_positions(viewpoint_dir, scene)
    rows_by_policy = {}
    for policy in policies:
        df = steps_by_policy.get(policy)
        if df is None:
            continue
        rows = df[df["episode_id"] == episode_id].sort_values("step").reset_index(drop=True)
        if not rows.empty:
            rows_by_policy[policy] = rows
    if not rows_by_policy:
        print(f"skip {episode_id}: no matching rollout rows")
        return

    fig, ax = plt.subplots(figsize=(7.2, 7.2))
    grid = draw_layout(ax, points)
    for policy in policies:
        rows = rows_by_policy.get(policy)
        if rows is not None:
            draw_policy_path(ax, rows, policy)

    target_xy = target_from_rows(rows_by_policy)
    if target_xy is not None:
        tx, tz, object_id = target_xy
        ax.scatter([tx], [tz], s=155, marker="X", color="#b2182b", edgecolor="white", linewidth=1.0, zorder=30)
        ax.text(tx + 0.08, tz + 0.08, "target", color="#b2182b", fontsize=9, weight="bold", zorder=31)

    xs = list(points["x"])
    zs = list(points["z"])
    for rows in rows_by_policy.values():
        xy = [agent_xz(row) for _, row in rows.iterrows()]
        xs.extend(x for x, _ in xy)
        zs.extend(z for _, z in xy)
    if target_xy is not None:
        xs.append(target_xy[0]); zs.append(target_xy[1])
    pad = max(0.55, grid * 2.0)
    ax.set_xlim(min(xs) - pad, max(xs) + pad)
    ax.set_ylim(min(zs) - pad, max(zs) + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("AI2-THOR x")
    ax.set_ylabel("AI2-THOR z")
    ax.set_title(f"{scene} | {room} | {target}\nreachable floor layout, robot path, and viewing direction", fontsize=11)
    ax.grid(False)
    ax.spines[["top", "right"]].set_visible(False)

    handles = [
        Line2D([0], [0], marker="s", color="none", markerfacecolor="#f3f1ea", markeredgecolor="#292929", markersize=9, label="reachable floor / inferred walls"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#555555", markeredgecolor="white", markersize=8, label="start dot"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor="#555555", markeredgecolor="white", markersize=11, label="last/success point"),
        Line2D([0], [0], marker="X", color="none", markerfacecolor="#b2182b", markeredgecolor="white", markersize=10, label="target object from discovery bbox"),
    ]
    for policy in policies:
        if policy in rows_by_policy:
            style = POLICY_STYLE.get(policy, {"label": policy, "color": "#555555"})
            handles.append(Line2D([0], [0], color=style["color"], linewidth=2.4, label=style["label"]))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1))

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = episode_slug(episode_id) + "_layout_topdown"
    for suffix in ["png", "pdf"]:
        out_path = out_dir / f"{stem}.{suffix}"
        fig.savefig(out_path, dpi=260 if suffix == "png" else None)
    plt.close(fig)
    print(f"wrote {out_dir / (stem + '.png')}")


def main():
    parser = argparse.ArgumentParser(description="Render room-layout top-down trajectory plots from cached iTHOR viewpoints and rollout metadata.")
    parser.add_argument("--cases", required=True)
    parser.add_argument("--results", required=True)
    parser.add_argument("--viewpoint_dir", default="data/viewpoints")
    parser.add_argument("--out_dir", default="reproduced/topdown_layout")
    parser.add_argument("--policies", nargs="+", default=DEFAULT_POLICIES)
    parser.add_argument("--policy_results", nargs="*", default=None, help="Optional policy=path mappings. Path may be a policy directory or a rollout root containing policy/step_results.jsonl.")
    parser.add_argument("--max_cases", type=int, default=None)
    args = parser.parse_args()

    cases = load_cases(Path(args.cases))
    if args.max_cases is not None:
        cases = cases[: args.max_cases]
    steps_by_policy = load_policy_steps(Path(args.results), args.policies, parse_policy_results(args.policy_results))
    for case in cases:
        render_case(case, steps_by_policy, Path(args.viewpoint_dir), Path(args.out_dir), args.policies)


if __name__ == "__main__":
    main()
