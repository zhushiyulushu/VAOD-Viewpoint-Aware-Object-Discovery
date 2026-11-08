#!/usr/bin/env python3
from pathlib import Path
import csv
import json
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/root/autodl-tmp/VAOD1/work").resolve()
OUTDIR = ROOT / "sensors_revision/outputs/paper_figures_20261020"
FIGDIR = OUTDIR / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)

# ---------- style ----------
BLUE  = "#A6C0E0"
GREEN = "#A6D0C8"
SAND  = "#E8D9B9"
DARK1 = "#6F8FB8"
DARK2 = "#6EA89B"
DARK3 = "#B9A57B"
EDGE  = "#4E5968"

# fig3(b) 单色系渐变：从浅到深
BAR_COLORS = [
    '#DCEEFC',  # 最浅
    '#CFE6F7',
    '#BEDBF1',
    '#A9CFEA',
    '#B5D3EA',  # 最深
]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Book Antiqua", "Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 15,
    "axes.titlesize": 17,
    "axes.labelsize": 15,
    "xtick.labelsize": 13.5,
    "ytick.labelsize": 13.5,
    "legend.fontsize": 13,
    "figure.titlesize": 18,
    "axes.linewidth": 1.0,
    "lines.linewidth": 2.2,
    "lines.markersize": 6.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

SEEDS = [42, 7, 99]

LOSS_PATHS = {
    42: ROOT / "sensors_revision/outputs/models/train80_pref_only_s42_v1/loss_curve.csv",
    7:  ROOT / "sensors_revision/outputs/models/train80_pref_only_s7_stability_v1/loss_curve.csv",
    99: ROOT / "sensors_revision/outputs/models/train80_pref_only_s99_stability_v1/loss_curve.csv",
}

TEST_SUMMARIES = {
    42: ROOT / "sensors_revision/outputs/runs_test/v4_relative_coverage_test800_s42_w2_20261018/summary.json",
    7:  ROOT / "sensors_revision/outputs/runs_test/v4_relative_coverage_test800_s7_w2_20261018/summary.json",
    99: ROOT / "sensors_revision/outputs/runs_test/v4_relative_coverage_test800_s99_w2_20261018/summary.json",
}

CLASSIC_SUMMARIES = {
    "random_feedback": ROOT / "sensors_revision/outputs/runs_baselines/classics/random_feedback_test800_w2_20261019/summary.json",
    "scan_advance": ROOT / "sensors_revision/outputs/runs_baselines/classics/scan_advance_test800_w2_20261019/summary.json",
}

BUDGETS = [30, 50, 100, 200, 300]

ROOM_DISPLAY = [
    ("bathroom", "Bathroom"),
    ("kitchen", "Kitchen"),
    ("living_room", "Living room"),
    ("bedroom", "Bedroom"),
]

def load_json(p: Path):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)

def normalize_rate(x):
    if isinstance(x, dict):
        for k in ["rate", "success_rate", "value", "mean", "percent"]:
            if k in x:
                return normalize_rate(x[k])
    if isinstance(x, str):
        x = float(x.strip().replace("%", ""))
    x = float(x)
    if x <= 1.0:
        return 100.0 * x
    return x

def find_metric(d, key):
    if key in d:
        return normalize_rate(d[key])
    for k in ["metrics", "overall", "summary", "results"]:
        if isinstance(d.get(k), dict) and key in d[k]:
            return normalize_rate(d[k][key])
    raise KeyError(f"Cannot find metric {key}")

def canonical_room(s):
    s = s.lower().replace(" ", "").replace("_", "")
    return s

def room_key_lookup(per_room, target):
    target = canonical_room(target)
    for k in per_room.keys():
        if canonical_room(k) == target:
            return k
    aliases = {
        "livingroom": ["livingroom", "livingrooms"],
        "bathroom": ["bathroom", "bathrooms"],
        "kitchen": ["kitchen", "kitchens"],
        "bedroom": ["bedroom", "bedrooms"],
    }
    for k in per_room.keys():
        ck = canonical_room(k)
        for alias in aliases.get(target, []):
            if ck == alias:
                return k
    raise KeyError(f"Room {target} not found in per_room={list(per_room.keys())}")

def savefig(fig, stem):
    pdf = FIGDIR / f"{stem}.pdf"
    png = FIGDIR / f"{stem}.png"
    fig.savefig(pdf, dpi=300, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.04)
    print("SAVED", pdf)
    print("SAVED", png)

def load_loss_curve(path: Path):
    epochs, losses = [], []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        yname = None
        for cand in ["loss", "pref", "train_loss"]:
            if cand in fields:
                yname = cand
                break
        if yname is None:
            raise RuntimeError(f"No loss-like field in {path}; fields={fields}")
        xname = "epoch" if "epoch" in fields else fields[0]
        for row in reader:
            try:
                epochs.append(float(row[xname]))
                losses.append(float(row[yname]))
            except Exception:
                pass
    if not epochs:
        raise RuntimeError(f"Empty loss curve: {path}")
    return np.array(epochs), np.array(losses)

def load_test_summaries():
    out = {}
    for seed, p in TEST_SUMMARIES.items():
        out[seed] = load_json(p)
    return out

def fig3():
    tests = load_test_summaries()

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.6))
    ax1, ax2 = axes

    dark_map = {42: DARK1, 7: DARK2, 99: DARK3}

    for seed in SEEDS:
        p = LOSS_PATHS[seed]
        x, y = load_loss_curve(p)
        ax1.plot(x, y, label=f"Seed {seed}", color=dark_map[seed])

    # 标题、坐标轴标签、刻度：20号
    ax1.set_xlabel("Training epoch", fontsize=20)
    ax1.set_ylabel("Preference-network training loss", fontsize=20)
    ax1.set_title("(a) Training loss", pad=8, fontsize=20)
    ax1.tick_params(axis='both', labelsize=20)
    ax1.grid(True, linestyle="--", alpha=0.28)

    # 图例seed文字：18号
    leg1 = ax1.legend(frameon=False, loc="upper right", fontsize=18)
    for text in leg1.get_texts():
        text.set_fontsize(18)

    means = []
    errs = []
    for b in BUDGETS:
        vals = [find_metric(tests[s], f"S@{b}") for s in SEEDS]
        means.append(float(np.mean(vals)))
        errs.append(float(np.std(vals, ddof=1)))

    x_pos = np.arange(len(BUDGETS))
    bar_width = 0.62
    ax2.bar(x_pos, means, width=bar_width, color=BAR_COLORS, edgecolor=EDGE, linewidth=0.8,
            yerr=errs, error_kw={"elinewidth": 1.1, "capsize": 3.5, "capthick": 1.1})
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(BUDGETS, fontsize=20)
    ax2.set_xlabel("Action budget", fontsize=20)
    ax2.set_ylabel("Success rate (%)", fontsize=20)
    ax2.set_title("(b) Test success by budget", pad=8, fontsize=20)
    ax2.tick_params(axis='y', labelsize=20)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.28)
    ax2.set_ylim(0, 100)

    fig.tight_layout(w_pad=2.2)
    savefig(fig, "fig3_training_loss_and_test_success")
    plt.close(fig)

def fig4():
    tests = load_test_summaries()

    fig, ax = plt.subplots(figsize=(10.0, 4.9))
    x = np.arange(len(ROOM_DISPLAY))
    width = 0.23

    configs = [
        (-width, 100, BLUE,  "S@100"),
        (0.0,    200, SAND,  "S@200"),
        (width,  300, GREEN, "S@300"),
    ]

    fig4_metrics = {}

    for shift, b, color, label in configs:
        means, errs = [], []
        for room_key, room_name in ROOM_DISPLAY:
            vals = []
            for seed in SEEDS:
                s = tests[seed]
                pr = s["per_room"]
                real_key = room_key_lookup(pr, room_key)
                vals.append(normalize_rate(pr[real_key][f"S@{b}"]))
            m = float(np.mean(vals))
            sd = float(np.std(vals, ddof=1))
            means.append(m)
            errs.append(sd)
            fig4_metrics.setdefault(room_name, {})[f"S@{b}"] = {
                "three_seeds": vals,
                "mean": m,
                "sample_sd": sd,
            }

        ax.bar(
            x + shift, means, width,
            yerr=errs,
            color=color,
            edgecolor=EDGE,
            linewidth=0.8,
            error_kw={"elinewidth": 1.0, "capsize": 3, "capthick": 1.0},
            label=label
        )

    ax.set_xticks(x)
    ax.set_xticklabels([name for _, name in ROOM_DISPLAY])
    ax.set_ylabel("Success rate (%)")
    ax.set_xlabel("Room type")
    ax.set_title("Room-wise success at 100, 200, and 300 actions", pad=8)
    ax.set_ylim(40, 100)
    ax.grid(True, axis="y", linestyle="--", alpha=0.28)
    ax.legend(frameon=False, ncol=3, loc="upper left")

    fig.tight_layout()
    savefig(fig, "fig4_room_success_s100_s200_s300")
    plt.close(fig)

    with open(OUTDIR / "fig4_metrics.json", "w", encoding="utf-8") as f:
        json.dump(fig4_metrics, f, indent=2)
    print("SAVED", OUTDIR / "fig4_metrics.json")

def export_classic_budget_json():
    out = {}
    for name, path in CLASSIC_SUMMARIES.items():
        if not path.exists():
            continue
        j = load_json(path)
        out[name] = {}
        for b in BUDGETS:
            try:
                out[name][f"S@{b}"] = find_metric(j, f"S@{b}")
            except Exception:
                out[name][f"S@{b}"] = None
        for k in ["PMean@300", "PMean@300(%)", "mean_path_length", "MeanPathLength"]:
            try:
                out[name]["PMean@300"] = float(j.get(k, j.get("metrics", {}).get(k)))
                break
            except Exception:
                pass
    with open(OUTDIR / "classic_test800_budgets.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("SAVED", OUTDIR / "classic_test800_budgets.json")

def main():
    for seed, p in LOSS_PATHS.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing loss curve for seed {seed}: {p}")
    for seed, p in TEST_SUMMARIES.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing test summary for seed {seed}: {p}")

    fig3()
    fig4()
    export_classic_budget_json()

    audit = {
        "generated_figures": [
            "fig3_training_loss_and_test_success.pdf/png",
            "fig4_room_success_s100_s200_s300.pdf/png"
        ],
        "output_dir": str(FIGDIR),
    }
    with open(OUTDIR / "figures_data_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    print("ALL_DONE")
    print("OUTPUT_DIR", FIGDIR)

if __name__ == "__main__":
    main()
