"""Step 2 - build the processed shots dataset (features + match-grouped split).

Reads the cached raw shots, keeps non-penalty shots with a freeze-frame, adds geometric and
freeze-frame features and writes data/processed/shots.parquet plus results/dataset_summary.csv.
Usage: python scripts/02_build_dataset.py
"""
import pandas as pd

from xgxai.config import DATA_RAW, RESULTS_DIR
from xgxai.data import extract_shots, load_raw_shots, save_processed
from xgxai.features import build_features
from xgxai.split import assign_splits


def main() -> None:
    shots = build_features(extract_shots(load_raw_shots(DATA_RAW / "shots")))
    shots["split"] = assign_splits(shots["match_id"])
    matches = pd.read_parquet(DATA_RAW / "matches.parquet")
    shots = shots.merge(matches[["match_id", "competition", "season"]], on="match_id", how="left")
    save_processed(shots)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    by = {"split": "split", "competition": "competition"}
    rows = []
    for level, col in by.items():
        g = shots.groupby(col).agg(shots=("id", "size"), matches=("match_id", "nunique"),
                                   goal_rate=("is_goal", "mean"))
        rows.append(g.reset_index().rename(columns={col: "group"}).assign(level=level))
    total = pd.DataFrame([{"level": "all", "group": "all", "shots": len(shots),
                           "matches": shots["match_id"].nunique(),
                           "goal_rate": shots["is_goal"].mean()}])
    summary = pd.concat([total, *rows], ignore_index=True)[["level", "group", "shots", "matches",
                                                             "goal_rate"]]
    summary.to_csv(RESULTS_DIR / "dataset_summary.csv", index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
