import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="Diagnose rollout failure modes.")
    parser.add_argument("--results", required=True)
    parser.add_argument("--teacher", default=None)
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()

    results = Path(args.results)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    step_frames = []
    episode_frames = []
    for policy_dir in sorted([p for p in results.iterdir() if p.is_dir()]):
        ep = policy_dir / "episode_results.jsonl"
        st = policy_dir / "step_results.jsonl"
        if ep.exists():
            episode_frames.append(pd.read_json(ep, lines=True))
        if st.exists():
            step_frames.append(pd.read_json(st, lines=True))
    if episode_frames:
        episodes = pd.concat(episode_frames, ignore_index=True)
        episodes.groupby(["policy", "room_type"])["success"].agg(["mean", "count"]).reset_index().to_csv(out_dir / "room_difficulty.csv", index=False)
        episodes.groupby(["policy", "target_type"])["success"].agg(["mean", "count"]).reset_index().to_csv(out_dir / "target_difficulty.csv", index=False)
    if step_frames:
        steps = pd.concat(step_frames, ignore_index=True)
        action_steps = steps[steps["action"] != "START"].copy()
        action_steps.groupby(["policy", "action"])["lastActionSuccess"].agg(["mean", "count"]).reset_index().to_csv(out_dir / "action_success.csv", index=False)
        action_steps.groupby(["policy", "action"])["clear_visible"].agg(["mean", "count"]).reset_index().to_csv(out_dir / "action_discovery.csv", index=False)
    if args.teacher:
        teacher_path = Path(args.teacher)
        if teacher_path.exists():
            teacher = pd.read_parquet(teacher_path) if teacher_path.suffix == ".parquet" else pd.read_csv(teacher_path)
            teacher.groupby(["target_type", "candidate_action"])["label_value"].agg(["mean", "count"]).reset_index().to_csv(out_dir / "teacher_action_values.csv", index=False)
            teacher.groupby("target_type")["current_distance"].apply(lambda s: (s >= 0).mean()).reset_index(name="teacher_reachable_fraction").to_csv(out_dir / "teacher_target_reachability.csv", index=False)
    print(f"wrote diagnostics to {out_dir}")


if __name__ == "__main__":
    main()
