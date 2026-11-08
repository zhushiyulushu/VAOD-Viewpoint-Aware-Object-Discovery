import argparse

from vaod.models.train_vaod_ranker import train


def main():
    parser = argparse.ArgumentParser(description="Train one-step clear-visible action ranker.")
    parser.add_argument("--config", default="configs/vaod.yaml")
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--features", required=True)
    parser.add_argument("--out_model", default="models/seeds/seed_42/onestep/onestep_lgbm.pkl")
    parser.add_argument("--out_report", default="models/seeds/seed_42/onestep/onestep_lgbm_report.json")
    parser.add_argument("--model", choices=["lightgbm", "xgboost", "random_forest", "extra_trees"], default="lightgbm")
    parser.add_argument("--dev_fraction", type=float, default=0.1)
    parser.add_argument("--max_rows", type=int, default=1500000)
    parser.add_argument("--viewpoint_dir", default=None)
    parser.add_argument("--label_mode", choices=["value", "linear_distance", "inverse_distance", "success30"], default="value")
    args = parser.parse_args()
    train(args, "success_after_action")


if __name__ == "__main__":
    main()
