import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from script import OUTPUT_DIR


# --- Settings ---------------------------------------------------------------

# What we predict: a QB's fantasy points per game. Within one season's file,
# TARGET is that season's value; NEXT_TARGET is the following season's value.
TARGET = "FtsyPtsPerGame"
NEXT_TARGET = f"Next{TARGET}"
# Text identifiers, never used as model inputs.
ID_COLUMNS = ["Player", "Team", "Pos"]
# RushSucc% is all zeros in the 2020-2024 source files; Ties is almost always 0.
EXCLUDED_FEATURES = ["RushSucc%", "Ties"]
# Drop QBs with fewer games than this in either season; per-game stats over
# one or two games are mostly noise.
MIN_GAMES = 4
# Feature season -> target season pairs are keyed by the target season,
# e.g. 2021 means "2020 stats predicting 2021 points per game".
TRAIN_TARGET_YEARS = [2021, 2022, 2023]
VALIDATION_TARGET_YEAR = 2024
TEST_TARGET_YEAR = 2025
# Candidate Ridge penalty strengths: 50 values evenly spaced on a log scale
# from 0.001 (almost no shrinkage) to 10,000 (almost all shrinkage).
ALPHAS = np.logspace(-3, 4, 50)


# --- Data preparation -------------------------------------------------------

def load_seasons() -> dict[int, pd.DataFrame]:
    """Load each year's cleaned quarterback data keyed by season."""
    seasons: dict[int, pd.DataFrame] = {}
    for path in OUTPUT_DIR.glob("*_quarterbacks.csv"):
        # File names look like "2024_quarterbacks.csv"; the first 4 characters are the year.
        seasons[int(path.name[:4])] = pd.read_csv(path)
    return seasons


def build_season_pairs(
    seasons: dict[int, pd.DataFrame],
    target_year: int,
) -> pd.DataFrame:
    """Pair each QB's prior-season stats with the next season's points per game."""
    # Inputs come from the season before, so the model only uses information
    # that would have been known before the target season started.
    features = seasons[target_year - 1]
    # From the target season keep just the answer (points per game) and games
    # played, renamed so they don't collide with the prior-season columns.
    targets = seasons[target_year][["Player", "G", TARGET]].rename(
        columns={"G": "NextG", TARGET: NEXT_TARGET}
    )
    # Match the same QB across both seasons by name. "inner" keeps only QBs who
    # played in both years; rookies and retirees drop out.
    pairs = features.merge(targets, on="Player", how="inner", validate="one_to_one")
    pairs = pairs.loc[pairs["G"].ge(MIN_GAMES) & pairs["NextG"].ge(MIN_GAMES)]
    return pairs.assign(TargetYear=target_year).reset_index(drop=True)


def feature_columns(pairs: pd.DataFrame) -> list[str]:
    """Return numeric prior-season columns usable as model features."""
    # Exclude identifiers, unusable stats, and anything from the target season
    # (NextG, NEXT_TARGET) so the answer never leaks into the inputs.
    # The prior season's TARGET stays in as a legitimate feature.
    excluded = {*ID_COLUMNS, *EXCLUDED_FEATURES, "NextG", NEXT_TARGET, "TargetYear"}
    return [
        column
        for column in pairs.select_dtypes("number").columns
        if column not in excluded
    ]


# --- Model ------------------------------------------------------------------

def make_model(validation_fold: np.ndarray) -> GridSearchCV:
    """Search alpha by validation MAE, refitting the whole pipeline per alpha.

    Imputer and scaler live inside the searched pipeline, so while tuning they
    are fit only on the training rows, never on the validation rows.
    """
    pipeline = make_pipeline(
        # Fill any missing values with the training median (a safety net; the
        # current cleaned data has none).
        SimpleImputer(strategy="median"),
        # Put every feature on the same scale (mean 0, std 1) so Ridge's penalty
        # treats them fairly regardless of units.
        StandardScaler(),
        Ridge(),
    )
    # Try every alpha, score each by MAE on the validation fold, keep the best,
    # then refit that best pipeline on all the rows passed to .fit().
    # sklearn maximizes scores, so MAE is negated ("neg_").
    return GridSearchCV(
        pipeline,
        param_grid={"ridge__alpha": ALPHAS},
        scoring="neg_mean_absolute_error",
        cv=PredefinedSplit(validation_fold),
    )


# --- Experiment -------------------------------------------------------------

def run_ridge_baseline() -> None:
    """Tune alpha on 2024 with GridSearchCV, refit on 2021-2024 targets, and score 2025 once."""
    # Split by season. Train on 2021-2023 targets, validate on 2024,
    # and hold out 2025 as the untouched test set.
    seasons = load_seasons()
    train = pd.concat(
        [build_season_pairs(seasons, year) for year in TRAIN_TARGET_YEARS],
        ignore_index=True,
    )
    validation = build_season_pairs(seasons, VALIDATION_TARGET_YEAR)
    test = build_season_pairs(seasons, TEST_TARGET_YEAR)
    features = feature_columns(train)
    print(
        f"\nRows - train: {len(train)}, validation: {len(validation)}, "
        f"test: {len(test)}; features: {len(features)}"
    )

    # Impute, scale, tune alpha on 2024, then retrain on 2021-2024.
    # -1 rows are only ever trained on; 0 rows form the single validation fold.
    # GridSearchCV then refits the chosen alpha on train + validation combined.
    full_train = pd.concat([train, validation], ignore_index=True)
    validation_fold = np.r_[np.full(len(train), -1), np.zeros(len(validation))]
    model = make_model(validation_fold).fit(
        full_train[features], full_train[NEXT_TARGET]
    )
    best_alpha = model.best_params_["ridge__alpha"]
    print(f"Best alpha: {best_alpha:.4g} (validation MAE {-model.best_score_:.3f})")
    # The only time the model sees 2025: one prediction pass, scored once.
    test_predictions = model.predict(test[features])
    ridge_mae = mean_absolute_error(test[NEXT_TARGET], test_predictions)

    # Compare to the naive baseline of "this season = last season".
    last_season_mae = mean_absolute_error(test[NEXT_TARGET], test[TARGET])
    print(f"\n{TEST_TARGET_YEAR} test MAE (fantasy points per game)")
    print(f"  Ridge:                  {ridge_mae:.3f}")
    print(f"  Baseline - last season: {last_season_mae:.3f}")

    # Per-player breakdown. Error = predicted - actual, so positive means
    # Ridge predicted too high. MAE above is the average of |Error| here.
    player_results = pd.DataFrame(
        {
            "Player": test["Player"],
            "Previous": test[TARGET],
            "Predicted": test_predictions,
            "Actual": test[NEXT_TARGET],
        }
    )
    player_results["Error"] = player_results["Predicted"] - player_results["Actual"]
    player_results = player_results.sort_values(
        "Error", key=lambda errors: errors.abs(), ascending=False
    )
    print(
        f"\n{TEST_TARGET_YEAR} predictions for every test QB "
        "(points per game, largest miss first)"
    )
    print(player_results.round(2).to_string(index=False))

    # Coefficients from the final Ridge model. Features were scaled, so
    # magnitudes are comparable: change in points per game for a one-standard-
    # deviation increase in that feature, holding the others fixed.
    coefficients = pd.Series(model.best_estimator_[-1].coef_, index=features)
    coefficients = coefficients.reindex(
        coefficients.abs().sort_values(ascending=False).index
    )
    print("\nStandardized coefficients (largest magnitude first)")
    print(coefficients.round(3).to_string())


if __name__ == "__main__":
    run_ridge_baseline()
