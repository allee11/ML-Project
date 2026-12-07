import sys
from pathlib import Path

# Make the project root importable so the `code` package resolves when run directly.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from code.model import (
    FIRST_TARGET_YEAR,
    MIN_GAMES_STARTED,
    RANDOM_FOREST_GRID,
    TARGET,
    TEST_TARGET_YEARS,
    build_season_pairs,
    feature_columns,
    load_seasons,
    new_random_forest,
    split_fold,
    tune_by_validation,
)


# --- Settings ---------------------------------------------------------------

# Random Forest had the lowest mean RMSE across the walk-forward test seasons
# (see results/rmse_by_season.csv), so it makes the forecast.
# Hyperparameters come from the latest fold: tested on the last evaluated
# season, tuned on the season before it.
LATEST_FOLD = TEST_TARGET_YEARS[-1]
# The season being forecast, from the stats of the season before it.
PREDICT_YEAR = LATEST_FOLD + 1
PREDICTIONS_PATH = PROJECT_ROOT / "results" / f"predictions_{PREDICT_YEAR}.csv"


def main() -> None:
    seasons = load_seasons()

    # Re-run the latest fold's tuning to recover its chosen settings.
    train, validation, _ = split_fold(seasons, LATEST_FOLD)
    features = feature_columns(train)
    _, params, val_rmse = tune_by_validation(
        new_random_forest, RANDOM_FOREST_GRID, train, validation, features
    )
    print(
        f"Latest tuning (fold {LATEST_FOLD}, validated on {LATEST_FOLD - 1}): "
        f"{params} (validation RMSE {val_rmse:.3f})"
    )

    # Refit those settings on every known pair, the last evaluated season included.
    all_pairs = pd.concat(
        [
            build_season_pairs(seasons, year)
            for year in range(FIRST_TARGET_YEAR, PREDICT_YEAR)
        ],
        ignore_index=True,
    )
    model = new_random_forest(**params).fit(all_pairs[features], all_pairs[f"Next{TARGET}"])
    print(
        f"Refit on {len(all_pairs)} pairs "
        f"({FIRST_TARGET_YEAR}-{PREDICT_YEAR - 1} target seasons)"
    )

    # Inputs are last season's stats. The next season's starts aren't known
    # yet, so only the prior-season starts filter applies.
    latest = seasons[PREDICT_YEAR - 1]
    latest = latest.loc[latest["GS"].ge(MIN_GAMES_STARTED)].reset_index(drop=True)
    predictions = pd.DataFrame(
        {
            "Player": latest["Player"],
            "Team": latest["Team"],
            "Age": latest["Age"],
            f"GS{PREDICT_YEAR - 1}": latest["GS"],
            f"PtsPerGame{PREDICT_YEAR - 1}": latest[TARGET],
            f"Predicted{PREDICT_YEAR}": model.predict(latest[features]),
        }
    ).sort_values(f"Predicted{PREDICT_YEAR}", ascending=False, ignore_index=True)
    predictions["Change"] = (
        predictions[f"Predicted{PREDICT_YEAR}"]
        - predictions[f"PtsPerGame{PREDICT_YEAR - 1}"]
    )

    print(f"\n{PREDICT_YEAR} predicted fantasy points per game ({len(predictions)} QBs)")
    print(predictions.round(2).to_string(index=False))
    PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    predictions.round(2).to_csv(PREDICTIONS_PATH, index=False)
    print(f"\nSaved to {PREDICTIONS_PATH}")


if __name__ == "__main__":
    main()
