import argparse
from pathlib import Path

import numpy as np
import pandas as pd


HORIZONS = [1, 3, 5, 10, 20, 30, 50, 60, 100, 200, 300, 500]


def read_jsonl(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_json(path, lines=True)


def bootstrap_ci(values: np.ndarray, seed: int = 42, n_boot: int = 2000) -> tuple[float, float]:
    """Episode-level percentile bootstrap used for Success@K CIs.

    Eq. (4) is summarized as the mean of success indicators. Resampling uses
    episodes as the sampling unit, 2000 draws, and the 2.5/97.5 percentiles.
    """
    if len(values) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(n_boot):
        sample = rng.choice(values, size=len(values), replace=True)
        samples.append(float(np.mean(sample)))
    return float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))


def summarize_policy(policy_dir: Path, ci_seed: int = 42) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Compute Eq. (4) Success@K and Eq. (5) PMean@K from episode JSONL files."""
    episodes = read_jsonl(policy_dir / "episode_results.jsonl")
    steps = read_jsonl(policy_dir / "step_results.jsonl")
    policy = policy_dir.name
    if episodes.empty:
        return {"policy": policy, "num_episodes": 0}, episodes, steps
    max_steps = int(episodes["max_steps"].max())
    first = episodes["first_discovery_step"].fillna(max_steps + 1).astype(int)
    success = episodes["success"].astype(bool).to_numpy()
    row = {
        "policy": policy,
        "num_episodes": int(len(episodes)),
        "overall_success_rate": float(np.mean(success)),
        "mean_first_discovery_step_success_only": float(episodes.loc[episodes["success"], "first_discovery_step"].mean()) if success.any() else float("nan"),
        "median_first_discovery_step_success_only": float(episodes.loc[episodes["success"], "first_discovery_step"].median()) if success.any() else float("nan"),
        "penalized_mean_step": float(first.mean()),
    }
    if not steps.empty:
        action_steps = steps[steps["action"] != "START"]
        row["failed_action_rate"] = float(1.0 - action_steps["lastActionSuccess"].astype(bool).mean()) if len(action_steps) else float("nan")
    for horizon in HORIZONS:
        values = ((episodes["success"].astype(bool)) & (episodes["first_discovery_step"].fillna(max_steps + 1) <= horizon)).astype(float).to_numpy()
        lo, hi = bootstrap_ci(values, seed=ci_seed + int(horizon))
        row[f"S@{horizon}"] = float(np.mean(values))
        row[f"S@{horizon}_ci_low"] = lo
        row[f"S@{horizon}_ci_high"] = hi
    return row, episodes, steps


def group_success(df: pd.DataFrame, keys: list[str], max_steps: int) -> pd.DataFrame:
    rows = []
    for group_key, group in df.groupby(keys):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        row = dict(zip(keys, group_key))
        first = group["first_discovery_step"].fillna(max_steps + 1).astype(int)
        success_group = group[group["success"].astype(bool)]
        row["num_episodes"] = int(len(group))
        row["success_rate"] = float(group["success"].astype(bool).mean())
        row["mean_first_discovery_step_success_only"] = (
            float(success_group["first_discovery_step"].mean()) if len(success_group) else float("nan")
        )
        row["median_first_discovery_step_success_only"] = (
            float(success_group["first_discovery_step"].median()) if len(success_group) else float("nan")
        )
        row["penalized_mean_step"] = float(first.mean())
        for horizon in HORIZONS:
            row[f"S@{horizon}"] = float(
                ((group["success"].astype(bool)) & (group["first_discovery_step"].fillna(max_steps + 1) <= horizon)).mean()
            )
        rows.append(row)
    return pd.DataFrame(rows)


def budget_table(episodes: pd.DataFrame) -> pd.DataFrame:
    rows = []
    max_steps = int(episodes["max_steps"].max())
    for policy, group in episodes.groupby("policy"):
        for budget in HORIZONS:
            success = group["success"].astype(bool) & (group["first_discovery_step"].fillna(max_steps + 1) <= budget)
            first = group["first_discovery_step"].where(success).fillna(budget + 1).astype(int)
            success_group = group[success]
            rows.append({
                "policy": policy,
                "budget": int(budget),
                "success_rate": float(success.mean()),
                "mean_first_discovery_step_success_only": (
                    float(success_group["first_discovery_step"].mean()) if len(success_group) else float("nan")
                ),
                "median_first_discovery_step_success_only": (
                    float(success_group["first_discovery_step"].median()) if len(success_group) else float("nan")
                ),
                "penalized_mean_step_at_budget": float(first.mean()),
            })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Summarize rollout results with Success@K and CIs.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--ci_seed", type=int, default=42)
    args = parser.parse_args()

    input_dir = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    all_episodes = []
    all_steps = []
    for policy_dir in sorted([p for p in input_dir.iterdir() if p.is_dir()]):
        row, episodes, steps = summarize_policy(policy_dir, ci_seed=args.ci_seed)
        summary_rows.append(row)
        if not episodes.empty:
            all_episodes.append(episodes)
        if not steps.empty:
            all_steps.append(steps)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out_dir / "main_summary.csv", index=False)
    if all_episodes:
        episodes = pd.concat(all_episodes, ignore_index=True)
        max_steps = int(episodes["max_steps"].max())
        group_success(episodes, ["policy", "room_type"], max_steps).to_csv(out_dir / "per_room_success.csv", index=False)
        group_success(episodes, ["policy", "target_type"], max_steps).to_csv(out_dir / "per_target_success.csv", index=False)
        budget_table(episodes).to_csv(out_dir / "budget_tradeoff.csv", index=False)
        episodes.to_csv(out_dir / "episodes_flat.csv", index=False)
    if all_steps:
        pd.concat(all_steps, ignore_index=True).to_csv(out_dir / "steps_flat.csv", index=False)
    print(f"wrote {out_dir / 'main_summary.csv'}")


if __name__ == "__main__":
    main()
