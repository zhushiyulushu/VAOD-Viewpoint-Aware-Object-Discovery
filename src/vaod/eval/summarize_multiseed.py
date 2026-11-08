import argparse
from pathlib import Path

import numpy as np
import pandas as pd


SUMMARY_FILES = ("main_summary.csv",)
METRICS = [
    "overall_success_rate",
    "S@30",
    "S@60",
    "S@100",
    "S@200",
    "S@300",
    "mean_first_discovery_step_success_only",
    "median_first_discovery_step_success_only",
    "penalized_mean_step",
    "failed_action_rate",
]


def infer_seed(path: Path) -> str:
    for part in path.parts:
        if part.startswith("seed_"):
            return part.replace("seed_", "")
    return path.parent.name


def read_seed_summary(seed_dir: Path) -> pd.DataFrame:
    summary_path = seed_dir / "main_summary.csv" if seed_dir.is_dir() else seed_dir
    if not summary_path.exists():
        raise FileNotFoundError(f"missing summary file: {summary_path}")
    df = pd.read_csv(summary_path)
    df.insert(0, "seed", infer_seed(summary_path))
    df.insert(1, "summary_path", str(summary_path))
    return df


def ci95(values: pd.Series) -> tuple[float, float]:
    vals = values.dropna().astype(float).to_numpy()
    if len(vals) == 0:
        return float("nan"), float("nan")
    if len(vals) == 1:
        return float(vals[0]), float(vals[0])
    mean = float(np.mean(vals))
    half_width = 1.96 * float(np.std(vals, ddof=1)) / np.sqrt(len(vals))
    return mean - half_width, mean + half_width


def aggregate(all_rows: pd.DataFrame) -> pd.DataFrame:
    rows = []
    metrics = [m for m in METRICS if m in all_rows.columns]
    for policy, group in all_rows.groupby("policy", sort=True):
        row = {"policy": policy, "num_seeds": int(group["seed"].nunique())}
        if "num_episodes" in group:
            row["num_episodes_per_seed"] = int(group["num_episodes"].median())
        for metric in metrics:
            values = group[metric].dropna().astype(float)
            row[f"{metric}_mean"] = float(values.mean()) if len(values) else float("nan")
            row[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            lo, hi = ci95(values)
            row[f"{metric}_ci95_low"] = lo
            row[f"{metric}_ci95_high"] = hi
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate VAOD rollout summaries across random seeds.")
    parser.add_argument("--seed_dirs", nargs="+", required=True, help="Seed summary dirs or main_summary.csv files.")
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows = pd.concat([read_seed_summary(Path(p)) for p in args.seed_dirs], ignore_index=True)
    all_rows.to_csv(out_dir / "multiseed_main_summary_by_seed.csv", index=False)

    aggregate(all_rows).to_csv(out_dir / "multiseed_main_summary_mean_std.csv", index=False)
    print(f"wrote {out_dir / 'multiseed_main_summary_mean_std.csv'}")


if __name__ == "__main__":
    main()
