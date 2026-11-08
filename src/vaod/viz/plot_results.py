import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


HORIZONS = [1, 3, 5, 10, 20, 30, 50, 60, 100, 200, 300, 500]
NATURE_PALETTE = [
    "#6E8FB2",  # blue gray
    "#7DA494",  # gray green
    "#EAB67A",  # warm orange
    "#E5A79A",  # pale salmon
    "#C16E71",  # warm red
    "#ABC8E5",  # pale blue
    "#D8A0C1",  # pale purple pink
    "#9F8DB8",  # gray purple
    "#D0D08A",  # pale yellow green
    "#7F7F7F",  # neutral gray
]
POLICY_COLORS = {
    "vaod": "#6E8FB2",
    "vaod_no_astar": "#7DA494",
    "no_frontier_map": "#EAB67A",
    "no_graph_teacher_value": "#E5A79A",
    "no_self_rollout_scorer": "#C16E71",
    "no_multistep_ranker": "#ABC8E5",
    "panonav_aaai26": "#D8A0C1",
    "iom_mm23": "#9F8DB8",
    "lstde_cvpr23": "#EAB67A",
    "ring_icra26": "#D0D08A",
    "cos_aaai26": "#7F7F7F",
}
POLICY_ORDER = [
    "vaod",
    "vaod_no_failure",
    "vaod_no_sequence_state",
    "no_graph_teacher_value",
    "no_self_rollout_scorer",
    "no_multistep_ranker",
    "panonav_aaai26",
    "iom_mm23",
    "ring_icra26",
    "cos_aaai26",
    "lstde_cvpr23",
]
POLICY_LABELS = {
    "vaod": "VAOD",
    "vaod_no_failure": "VAOD w/o Failure",
    "vaod_no_sequence_state": "VAOD w/o Sequence",
    "no_graph_teacher_value": "w/o Graph Teacher",
    "no_self_rollout_scorer": "w/o Self-Rollout",
    "no_multistep_ranker": "w/o Multi-Step Ranker",
    "panonav_aaai26": "PanoNav",
    "iom_mm23": "IOM",
    "lstde_cvpr23": "L-sTDE",
    "ring_icra26": "RING",
    "cos_aaai26": "CoS",
}
BUDGET_PALETTE = {
    "S@50": "#D8A0C1",
    "S@100": "#ABC8E5",
    "S@200": "#7DA494",
    "S@300": "#6E8FB2",
    "S@500": "#EAB67A",
    50: "#D8A0C1",
    100: "#ABC8E5",
    200: "#7DA494",
    300: "#6E8FB2",
    500: "#EAB67A",
}


def policy_palette(policies):
    return {policy: POLICY_COLORS.get(policy, NATURE_PALETTE[i % len(NATURE_PALETTE)]) for i, policy in enumerate(policies)}


def barplot_no_interval(**kwargs):
    """Draw bars without seaborn's default bootstrap CI/error bars."""
    try:
        return sns.barplot(errorbar=None, **kwargs)
    except (AttributeError, TypeError):
        return sns.barplot(ci=None, **kwargs)


def save(fig, out_dir: Path, name: str):
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out_dir / f"{name}.png", dpi=220)
    fig.savefig(out_dir / f"{name}.pdf")
    plt.close(fig)


def ordered(df: pd.DataFrame) -> pd.DataFrame:
    if "policy" not in df.columns:
        return df
    order = [p for p in POLICY_ORDER if p in set(df["policy"])] + [p for p in df["policy"].unique() if p not in POLICY_ORDER]
    out = df.copy()
    out["policy"] = pd.Categorical(out["policy"], categories=order, ordered=True)
    return out.sort_values("policy")


def set_policy_ticklabels(ax):
    ticks = ax.get_xticks()
    labels = [POLICY_LABELS.get(t.get_text(), t.get_text()) for t in ax.get_xticklabels()]
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, rotation=30, ha="right")


def top_legend(ax, ncol: int = 4):
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        labels = [POLICY_LABELS.get(label, label) for label in labels]
        ax.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=ncol, frameon=False)


def annotate_bars(ax, percent: bool = True):
    for container in ax.containers:
        labels = []
        for value in container.datavalues:
            if pd.isna(value):
                labels.append("")
            elif percent:
                labels.append(f"{value * 100:.1f}")
            else:
                labels.append(f"{value:.1f}")
        ax.bar_label(container, labels=labels, fontsize=7, padding=2)


def main():
    parser = argparse.ArgumentParser(description="Generate paper figures from summarized results.")
    parser.add_argument("--summary", required=True)
    parser.add_argument("--out_dir", default="reproduced/figures")
    parser.add_argument("--main_metric", default=None)
    parser.add_argument("--max_horizon", type=int, default=None)
    parser.add_argument(
        "--budget_values",
        default="300,500",
        help="Comma-separated budget values for budget-tradeoff plots, e.g. 100,200,300.",
    )
    parser.add_argument(
        "--paper_only",
        action="store_true",
        help="Only write the final experiment-section paper figures.",
    )
    args = parser.parse_args()

    summary_dir = Path(args.summary)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper", palette=NATURE_PALETTE)

    main_summary = pd.read_csv(summary_dir / "main_summary.csv")
    if not main_summary.empty:
        main_summary = ordered(main_summary)
        policies = [str(x) for x in main_summary["policy"]]
        palette = policy_palette(policies)
        if args.main_metric:
            main_metric = args.main_metric
        elif "S@500" in main_summary.columns:
            main_metric = "S@500"
        elif "S@300" in main_summary.columns:
            main_metric = "S@300"
        elif "S@100" in main_summary.columns:
            main_metric = "S@100"
        else:
            main_metric = "S@30"
        if not args.paper_only:
            fig, ax = plt.subplots(figsize=(8.5, 4.0))
            barplot_no_interval(
                data=main_summary,
                x="policy",
                y=main_metric,
                hue="policy",
                legend=False,
                ax=ax,
                palette=palette,
            )
            ax.set_ylabel(main_metric.replace("@", "@"))
            ax.set_xlabel("")
            ax.set_ylim(0, 1)
            set_policy_ticklabels(ax)
            annotate_bars(ax, percent=True)
            save(fig, out_dir, "main_success_bar")

        curve_rows = []
        for _, row in main_summary.iterrows():
            for horizon in HORIZONS:
                if args.max_horizon is not None and horizon > args.max_horizon:
                    continue
                col = f"S@{horizon}"
                if col in row:
                    curve_rows.append({"policy": row["policy"], "horizon": horizon, "success": row[col]})
        curves = pd.DataFrame(curve_rows)
        curves = ordered(curves)
        fig, ax = plt.subplots(figsize=(8.5, 4.2))
        sns.lineplot(data=curves, x="horizon", y="success", hue="policy", marker="o", ax=ax, palette=palette)
        ax.set_ylabel("Success@K")
        ax.set_xlabel("Step budget K")
        ax.set_ylim(0, 1)
        top_legend(ax, ncol=min(5, max(1, len(policies))))
        save(fig, out_dir, "success_at_k_curve")

        if not args.paper_only:
            fig, ax = plt.subplots(figsize=(8.0, 4.0))
            sns.scatterplot(data=main_summary, x="penalized_mean_step", y=main_metric, hue="policy", s=90, ax=ax, palette=palette)
            ax.set_xlabel("Penalized mean discovery step")
            ax.set_ylabel(main_metric.replace("@", "@"))
            ax.set_ylim(0, 1)
            top_legend(ax, ncol=min(5, max(1, len(policies))))
            save(fig, out_dir, "step_efficiency_tradeoff")

    per_room = summary_dir / "per_room_success.csv"
    if per_room.exists():
        df = pd.read_csv(per_room)
        df = ordered(df)
        policies = [str(x) for x in df["policy"].cat.categories if x in set(df["policy"])] if hasattr(df["policy"], "cat") else list(df["policy"].unique())
        fig, ax = plt.subplots(figsize=(8.6, 4.2))
        barplot_no_interval(data=df, x="room_type", y="success_rate", hue="policy", ax=ax, palette=policy_palette(policies))
        ax.set_ylabel("Success rate")
        ax.set_xlabel("")
        ax.set_ylim(0, 1)
        top_legend(ax, ncol=min(5, max(1, len(policies))))
        annotate_bars(ax, percent=True)
        save(fig, out_dir, "per_room_success")

        if not args.paper_only and "mean_first_discovery_step_success_only" in df.columns:
            step_df = df.dropna(subset=["mean_first_discovery_step_success_only"])
            fig, ax = plt.subplots(figsize=(8.6, 4.2))
            barplot_no_interval(data=step_df, x="room_type", y="mean_first_discovery_step_success_only", hue="policy", ax=ax, palette=policy_palette(policies))
            ax.set_ylabel("Mean discovery step (success only)")
            ax.set_xlabel("")
            top_legend(ax, ncol=min(5, max(1, len(policies))))
            annotate_bars(ax, percent=False)
            save(fig, out_dir, "per_room_mean_discovery_step")

        requested_budgets = [int(x.strip()) for x in args.budget_values.split(",") if x.strip()]
        if args.max_horizon is not None:
            requested_budgets = [b for b in requested_budgets if b <= args.max_horizon]
        budget_cols = [f"S@{budget}" for budget in requested_budgets if f"S@{budget}" in df.columns]
        if not args.paper_only and budget_cols:
            budget_room = df.melt(
                id_vars=["policy", "room_type"],
                value_vars=budget_cols,
                var_name="budget",
                value_name="success",
            )
            fig, ax = plt.subplots(figsize=(7.4, 4.0))
            barplot_no_interval(data=budget_room, x="room_type", y="success", hue="budget", ax=ax, palette=BUDGET_PALETTE)
            ax.set_ylabel("Success rate")
            ax.set_xlabel("")
            ax.set_ylim(0, 1)
            top_legend(ax, ncol=2)
            annotate_bars(ax, percent=True)
            suffix = "_".join(str(col.split("@")[1]) for col in budget_cols)
            save(fig, out_dir, f"per_room_budget_success_{suffix}")

    budget_tradeoff = summary_dir / "budget_tradeoff.csv"
    if budget_tradeoff.exists():
        df = pd.read_csv(budget_tradeoff)
        requested_budgets = [int(x.strip()) for x in args.budget_values.split(",") if x.strip()]
        if args.max_horizon is not None:
            requested_budgets = [b for b in requested_budgets if b <= args.max_horizon]
        df = df[df["budget"].isin(requested_budgets)].copy()
        if not args.paper_only and not df.empty:
            fig, ax = plt.subplots(figsize=(6.2, 3.2))
            barplot_no_interval(data=ordered(df), x="policy", y="success_rate", hue="budget", ax=ax, palette=BUDGET_PALETTE)
            ax.set_ylabel("Success rate")
            ax.set_xlabel("")
            ax.set_ylim(0, 1)
            set_policy_ticklabels(ax)
            top_legend(ax, ncol=2)
            annotate_bars(ax, percent=True)
            suffix = "_".join(str(budget) for budget in sorted(df["budget"].unique()))
            save(fig, out_dir, f"budget_success_{suffix}")

            fig, ax = plt.subplots(figsize=(8.5, 4.2))
            barplot_no_interval(data=ordered(df), x="policy", y="mean_first_discovery_step_success_only", hue="budget", ax=ax, palette=BUDGET_PALETTE)
            ax.set_ylabel("Mean discovery step (success only)")
            ax.set_xlabel("")
            set_policy_ticklabels(ax)
            top_legend(ax, ncol=2)
            annotate_bars(ax, percent=False)
            save(fig, out_dir, f"budget_mean_step_{suffix}")

    per_target = summary_dir / "per_target_success.csv"
    if per_target.exists():
        df = pd.read_csv(per_target)
        df = ordered(df)
        order = df.groupby("target_type")["success_rate"].mean().sort_values(ascending=False).index.tolist()
        policies = [str(x) for x in df["policy"].cat.categories if x in set(df["policy"])] if hasattr(df["policy"], "cat") else list(df["policy"].unique())
        if not args.paper_only:
            fig, ax = plt.subplots(figsize=(9.5, max(4.2, 0.28 * len(order))))
            barplot_no_interval(data=df, y="target_type", x="success_rate", hue="policy", order=order, ax=ax, palette=policy_palette(policies))
            ax.set_xlabel("Success rate")
            ax.set_ylabel("")
            ax.set_xlim(0, 1.08)
            top_legend(ax, ncol=min(5, max(1, len(policies))))
            for container in ax.containers:
                ax.bar_label(
                    container,
                    labels=[f"{value * 100:.1f}" if not pd.isna(value) else "" for value in container.datavalues],
                    fontsize=7,
                    padding=2,
                )
            save(fig, out_dir, "per_target_success")

    print(f"wrote figures to {out_dir}")


if __name__ == "__main__":
    main()
