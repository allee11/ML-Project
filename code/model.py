import sys
from pathlib import Path

# Make the project root importable so the `code` package resolves when run directly.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, ParameterGrid, PredefinedSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from code.clean import OUTPUT_DIR


# --- Settings ---------------------------------------------------------------

# What we predict: a QB's fantasy points per game. Within one season's file,
# TARGET is that season's value; NEXT_TARGET is the following season's value.
TARGET = "FtsyPtsPerGame"
NEXT_TARGET = f"Next{TARGET}"
# Text identifiers, never used as model inputs.
ID_COLUMNS = ["Player", "Team"]
# Any features that are not useful for modeling
EXCLUDED_FEATURES = []
# Drop QBs with fewer games started than this in either season; per-game stats
# for backups with a few starts or relief appearances are mostly noise.
MIN_GAMES_STARTED = 5
# Feature season -> target season pairs are keyed by the target season,
# e.g. 2017 means "2016 stats predicting 2017 points per game".
# Walk-forward evaluation: each test season is predicted by models that only
# saw earlier seasons. For test year T, validation is T-1 (used to pick
# hyperparameters) and training is every pair from FIRST_TARGET_YEAR to T-2.
#   2021 test: train 2017-2019, validate 2020  (stats from 2016-2019)
#   2022 test: train 2017-2020, validate 2021  (stats from 2016-2020)
#   2023 test: train 2017-2021, validate 2022  (stats from 2016-2021)
#   2024 test: train 2017-2022, validate 2023  (stats from 2016-2022)
#   2025 test: train 2017-2023, validate 2024  (stats from 2016-2023)
FIRST_TARGET_YEAR = 2017  # 2016 stats -> 2017 points, the earliest pair
TEST_TARGET_YEARS = list(range(2021, 2026))
# How many of each season's largest misses to print.
TOP_MISSES = 8
# Where the RMSE-by-season table is saved for plotting: one row per model, one
# column per test season, then the Mean across seasons.
RMSE_BY_SEASON_PATH = PROJECT_ROOT / "results" / "rmse_by_season.csv"
# Where each season's TOP_MISSES largest misses are saved: one row per QB,
# with each approach's absolute error (points per game).
TOP_MISSES_PATH = PROJECT_ROOT / "results" / "top_misses_abs_error.csv"
# Candidate Ridge penalty strengths: 50 values evenly spaced on a log scale
# from 0.001 (almost no shrinkage) to 10,000 (almost all shrinkage).
ALPHAS = np.logspace(-3, 4, 50)
# Text columns CatBoost uses as categorical features. Team is the prior-season
# team, so nothing from the target season leaks in.
CATEGORICAL_FEATURES = ["Player", "Team"]
# Small CatBoost grid; with a few hundred rows per fold, shallow trees and strong L2
# help avoid overfitting. 3 * 2 * 3 * 2 = 36 combinations, each scored on the
# fold's validation season.
CATBOOST_GRID = {
    "depth": [2, 4, 6],
    "learning_rate": [0.03, 0.1],
    "l2_leaf_reg": [1, 3, 10],
    "iterations": [300, 800],
}
# XGBoost grid mirroring CatBoost's: depth, learning rate, L2 penalty and
# number of trees. 3 * 2 * 3 * 2 = 36 combinations.
XGBOOST_GRID = {
    "max_depth": [2, 4, 6],
    "learning_rate": [0.03, 0.1],
    "reg_lambda": [1, 3, 10],
    "n_estimators": [300, 800],
}
# Random Forest grid: tree depth (None = grow until leaves are pure or hit
# min_samples_leaf), the fewest QBs allowed in a leaf, and the share of
# features each split may consider. 3 * 3 * 3 = 27 combinations. The number
# of trees is fixed: more trees only steadies the average, it never overfits.
RANDOM_FOREST_GRID = {
    "max_depth": [3, 6, None],
    "min_samples_leaf": [1, 5, 10],
    "max_features": [0.33, 0.66, 1.0],
}
RANDOM_FOREST_TREES = 500
RANDOM_SEED = 42
# Column names for the approaches compared.
APPROACHES = ["Ridge", "CatBoost", "XGBoost", "RandomForest", "Baseline"]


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
    # From the target season keep just the answer (points per game), games
    # played and games started, renamed so they don't collide with the
    # prior-season columns.
    targets = seasons[target_year][["Player", "G", "GS", TARGET]].rename(
        columns={"G": "NextG", "GS": "NextGS", TARGET: NEXT_TARGET}
    )
    # Match the same QB across both seasons by name. "inner" keeps only QBs who
    # played in both years; rookies and retirees drop out.
    pairs = features.merge(targets, on="Player", how="inner", validate="one_to_one")
    pairs = pairs.loc[
        pairs["GS"].ge(MIN_GAMES_STARTED) & pairs["NextGS"].ge(MIN_GAMES_STARTED)
    ]
    return pairs.assign(TargetYear=target_year).reset_index(drop=True)


def feature_columns(pairs: pd.DataFrame) -> list[str]:
    """Return numeric prior-season columns usable as model features."""
    # Exclude identifiers, unusable stats, and anything from the target season
    # (NextG, NextGS, NEXT_TARGET) so the answer never leaks into the inputs.
    # The prior season's TARGET stays in as a legitimate feature.
    excluded = {
        *ID_COLUMNS, *EXCLUDED_FEATURES, "NextG", "NextGS", NEXT_TARGET, "TargetYear",
    }
    return [
        column
        for column in pairs.select_dtypes("number").columns
        if column not in excluded
    ]


# --- Model ------------------------------------------------------------------

def make_model(validation_fold: np.ndarray) -> GridSearchCV:
    """Search alpha by validation RMSE, refitting the whole pipeline per alpha.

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
    # Try every alpha, score each by RMSE on the validation fold, keep the best,
    # then refit that best pipeline on all the rows passed to .fit().
    # sklearn maximizes scores, so RMSE is negated ("neg_").
    return GridSearchCV(
        pipeline,
        param_grid={"ridge__alpha": ALPHAS},
        scoring="neg_root_mean_squared_error",
        cv=PredefinedSplit(validation_fold),
    )


def new_catboost(**params) -> CatBoostRegressor:
    """Build a CatBoost regressor with the fixed settings plus `params`.

    CatBoost handles the categorical columns itself (ordered target
    statistics), and trees need no scaling or imputation (it treats NaN as
    its own value), so there is no preprocessing pipeline.
    """
    return CatBoostRegressor(
        cat_features=CATEGORICAL_FEATURES,
        random_seed=RANDOM_SEED,
        verbose=0,
        # Single thread keeps results reproducible run to run.
        thread_count=1,
        **params,
    )


def new_xgboost(**params) -> XGBRegressor:
    """Build an XGBoost regressor with the fixed settings plus `params`.

    Uses the numeric features only (same inputs as Ridge). Trees need no
    scaling, and XGBoost routes missing values down a learned default branch.
    """
    return XGBRegressor(
        objective="reg:squarederror",
        tree_method="hist",
        random_state=RANDOM_SEED,
        # Single thread keeps results reproducible run to run.
        n_jobs=1,
        **params,
    )


def new_random_forest(**params) -> RandomForestRegressor:
    """Build a Random Forest regressor with the fixed settings plus `params`.

    Uses the numeric features only (same inputs as Ridge and XGBoost). Each
    tree trains on a bootstrap sample of rows and the predictions are
    averaged, which smooths out the noise any single tree fits.
    """
    return RandomForestRegressor(
        n_estimators=RANDOM_FOREST_TREES,
        random_state=RANDOM_SEED,
        # Trees are built in parallel; random_state alone keeps results
        # reproducible regardless of thread count.
        n_jobs=-1,
        **params,
    )


def tune_by_validation(
    new_model,
    grid: dict,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    features: list[str],
) -> tuple[object, dict, float]:
    """Pick settings from `grid` by validation RMSE, then refit on train + validation.

    Same procedure as GridSearchCV + PredefinedSplit for Ridge, written out by
    hand because CatBoostRegressor can't be cloned by recent scikit-learn.
    `new_model(**params)` builds an unfitted model.
    """
    best_params, best_rmse = None, np.inf
    for params in ParameterGrid(grid):
        model = new_model(**params).fit(train[features], train[NEXT_TARGET])
        rmse = np.sqrt(mean_squared_error(
            validation[NEXT_TARGET], model.predict(validation[features])
        ))
        if rmse < best_rmse:
            best_params, best_rmse = params, rmse
    full_train = pd.concat([train, validation], ignore_index=True)
    final = new_model(**best_params).fit(
        full_train[features], full_train[NEXT_TARGET]
    )
    return final, best_params, best_rmse


# --- Reporting --------------------------------------------------------------

def compare_approaches(
    actual: np.ndarray,
    predictions: dict[str, np.ndarray],
    starters: np.ndarray,
) -> pd.DataFrame:
    """One row per approach with error stats on all QBs and on starters only."""
    rows = {}
    for name, predicted in predictions.items():
        error = predicted - actual
        rows[name] = {
            # Root mean squared miss in points per game; the main metric.
            # Squaring punishes big misses more than MAE does.
            "RMSE": np.sqrt(np.mean(error**2)),
            # Average miss in points per game.
            "MAE": np.abs(error).mean(),
            # Typical miss, ignoring the few huge ones.
            "MedianAE": np.median(np.abs(error)),
            "MaxErr": np.abs(error).max(),
            # Share of variance in 2025 explained; 0 = no better than the mean.
            "R2": r2_score(actual, predicted),
            # Average signed error; positive = predicts too high overall.
            "Bias": error.mean(),
            # Share of QBs predicted within 3 points per game.
            "Within3": np.mean(np.abs(error) <= 3),
            "StarterRMSE": np.sqrt(np.mean(error[starters] ** 2)),
        }
    table = pd.DataFrame(rows).T
    baseline_rmse = table.loc["Baseline", "RMSE"]
    # Negative = better than the baseline.
    table["RMSEvsBase"] = table["RMSE"] - baseline_rmse
    table["Within3"] = (table["Within3"] * 100).map("{:.0f}%".format)
    return table.round(3)


def head_to_head(
    actual: np.ndarray,
    predictions: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Count of QBs where the row approach's miss was smaller than the column's."""
    names = list(predictions)
    misses = {name: np.abs(predictions[name] - actual) for name in names}
    return pd.DataFrame(
        [
            [
                "-" if row == column else int((misses[row] < misses[column]).sum())
                for column in names
            ]
            for row in names
        ],
        index=names,
        columns=names,
    )


# --- Experiment -------------------------------------------------------------

def split_fold(
    seasons: dict[int, pd.DataFrame],
    test_year: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train, validation and test pairs for one walk-forward fold."""
    train = pd.concat(
        [
            build_season_pairs(seasons, year)
            for year in range(FIRST_TARGET_YEAR, test_year - 1)
        ],
        ignore_index=True,
    )
    validation = build_season_pairs(seasons, test_year - 1)
    test = build_season_pairs(seasons, test_year)
    return train, validation, test


def run_fold(seasons: dict[int, pd.DataFrame], test_year: int) -> dict:
    """Tune the models on test_year - 1, refit on everything before test_year, predict test_year."""
    train, validation, test = split_fold(seasons, test_year)
    features = feature_columns(train)
    last_train = test_year - 2
    train_years = (
        f"{FIRST_TARGET_YEAR}" if last_train == FIRST_TARGET_YEAR
        else f"{FIRST_TARGET_YEAR}-{last_train}"
    )
    print(
        f"\n=== Test {test_year}: train {train_years}, "
        f"validate {test_year - 1} ===\n"
        f"Rows - train: {len(train)}, validation: {len(validation)}, "
        f"test: {len(test)}; features: {len(features)}"
    )

    # Ridge: impute, scale, tune alpha on the validation season, then refit on
    # train + validation. -1 rows are only ever trained on; 0 rows form the
    # single validation fold.
    full_train = pd.concat([train, validation], ignore_index=True)
    validation_fold = np.r_[np.full(len(train), -1), np.zeros(len(validation))]
    ridge = make_model(validation_fold).fit(
        full_train[features], full_train[NEXT_TARGET]
    )
    print(
        f"Best alpha: {ridge.best_params_['ridge__alpha']:.4g} "
        f"(validation RMSE {-ridge.best_score_:.3f})"
    )

    # CatBoost: same numeric features plus Player and Team as categoricals,
    # tuned on the same validation season and refit the same way.
    catboost_features = [*features, *CATEGORICAL_FEATURES]
    catboost, catboost_params, catboost_val_rmse = tune_by_validation(
        new_catboost, CATBOOST_GRID, train, validation, catboost_features
    )
    print(
        f"Best CatBoost params: {catboost_params} "
        f"(validation RMSE {catboost_val_rmse:.3f})"
    )

    # XGBoost: same numeric features as Ridge, tuned and refit the same way.
    xgboost, xgboost_params, xgboost_val_rmse = tune_by_validation(
        new_xgboost, XGBOOST_GRID, train, validation, features
    )
    print(
        f"Best XGBoost params: {xgboost_params} "
        f"(validation RMSE {xgboost_val_rmse:.3f})"
    )

    # Random Forest: same numeric features as Ridge, tuned and refit the same way.
    random_forest, random_forest_params, random_forest_val_rmse = tune_by_validation(
        new_random_forest, RANDOM_FOREST_GRID, train, validation, features
    )
    print(
        f"Best Random Forest params: {random_forest_params} "
        f"(validation RMSE {random_forest_val_rmse:.3f})"
    )

    # The only time any model sees the test season: one prediction pass.
    # Baseline is the naive "this season = last season" guess.
    results = pd.DataFrame(
        {
            "Year": test_year,
            "Player": test["Player"],
            "G": test["NextG"],
            "Actual": test[NEXT_TARGET],
            "Ridge": ridge.predict(test[features]),
            "CatBoost": catboost.predict(test[catboost_features]),
            "XGBoost": xgboost.predict(test[features]).astype(float),
            "RandomForest": random_forest.predict(test[features]),
            "Baseline": test[TARGET],
        }
    )
    return {
        "results": results,
        "coefficients": pd.Series(ridge.best_estimator_[-1].coef_, index=features),
        "importances": pd.Series(
            catboost.get_feature_importance(), index=catboost_features
        ),
        "xgb_importances": pd.Series(
            xgboost.feature_importances_, index=features
        ),
        "rf_importances": pd.Series(
            random_forest.feature_importances_, index=features
        ),
    }


def player_table(results: pd.DataFrame) -> pd.DataFrame:
    """Per-player predictions and errors, largest miss among the approaches first."""
    table = results.drop(columns="Year").copy()
    # Error = predicted - actual, so positive means the approach predicted too high.
    for name in APPROACHES:
        table[f"{name}Err"] = table[name] - table["Actual"]
    errors = table[[f"{name}Err" for name in APPROACHES]].abs()
    # Closest: whichever approach missed by the least for that QB. Placed right
    # after Baseline (the last prediction column), before the error columns.
    table.insert(
        table.columns.get_loc("Baseline") + 1,
        "Closest",
        errors.idxmin(axis=1).str.removesuffix("Err"),
    )
    return table.loc[errors.max(axis=1).sort_values(ascending=False).index]


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """compare_approaches() for one block of test rows."""
    actual = results["Actual"].to_numpy()
    predictions = {name: results[name].to_numpy() for name in APPROACHES}
    # Starters: QBs with 10+ games in the test season. Backups with a handful
    # of snaps dominate the biggest misses, so this shows how each approach
    # does on the QBs that matter most for fantasy.
    starters = results["G"].ge(10).to_numpy()
    return compare_approaches(actual, predictions, starters)


def run_experiment() -> None:
    """Walk-forward evaluation of Ridge, CatBoost, XGBoost, Random Forest and the baseline over TEST_TARGET_YEARS."""
    seasons = load_seasons()
    folds = {year: run_fold(seasons, year) for year in TEST_TARGET_YEARS}
    all_results = pd.concat(
        [fold["results"] for fold in folds.values()], ignore_index=True
    )

    # --- Per-season results ---------------------------------------------
    top_misses = []
    for year, fold in folds.items():
        results = fold["results"]
        print(
            f"\n{year} test results ({len(results)} QBs, "
            f"{results['G'].ge(10).sum()} with 10+ games)"
        )
        print(summarize(results).to_string())
        print(f"\n{year} largest misses (points per game; G = games in {year})")
        misses = player_table(results).head(TOP_MISSES)
        print(misses.round(2).to_string(index=False))
        top_misses.append(
            pd.DataFrame(
                {
                    "Year": year,
                    "Player": misses["Player"],
                    "G": misses["G"],
                    "Actual": misses["Actual"],
                    **{
                        f"{name}AbsErr": misses[f"{name}Err"].abs()
                        for name in APPROACHES
                    },
                    "Closest": misses["Closest"],
                }
            )
        )

    # --- Across all test seasons ------------------------------------------
    years = f"{TEST_TARGET_YEARS[0]}-{TEST_TARGET_YEARS[-1]}"

    # RMSE for each approach in each season, side by side. A model that is
    # really learning should beat the baseline in most seasons, not just one.
    rmse_by_year = pd.DataFrame(
        {
            year: summarize(fold["results"])["RMSE"]
            for year, fold in folds.items()
        }
    )
    rmse_by_year["Mean"] = rmse_by_year.mean(axis=1)
    print(f"\n=== Summary {years} ===")
    print("\nRMSE by test season")
    print(rmse_by_year.round(3).to_string())
    RMSE_BY_SEASON_PATH.parent.mkdir(parents=True, exist_ok=True)
    rmse_by_year.round(3).to_csv(RMSE_BY_SEASON_PATH, index_label="Model")
    print(f"Saved to {RMSE_BY_SEASON_PATH}")

    # The same per-season numbers regrouped: one table per approach, a row per
    # test season plus a pooled row, so each model's results read on their own.
    season_tables = {
        **{year: summarize(fold["results"]) for year, fold in folds.items()},
        "Pooled": summarize(all_results),
    }
    print("\nResults by approach (one table per model; rows = test seasons)")
    for name in APPROACHES:
        table = pd.DataFrame(
            {season: summary.loc[name] for season, summary in season_tables.items()}
        ).T
        print(f"\n{name}")
        print(table.to_string())

    # Every test QB from all seasons pooled into one set.
    print(
        f"\nPooled {years} results ({len(all_results)} QB-seasons, "
        f"{all_results['G'].ge(10).sum()} with 10+ games)"
    )
    print(summarize(all_results).to_string())

    print("\nHead-to-head, pooled (QB-seasons where the row approach was closer than the column)")
    print(
        head_to_head(
            all_results["Actual"].to_numpy(),
            {name: all_results[name].to_numpy() for name in APPROACHES},
        ).to_string()
    )

    # Averaged over the folds' final models, so one season's quirks matter less.
    # Ridge features were scaled, so magnitudes are comparable: change in
    # points per game for a one-standard-deviation increase in that feature.
    coefficients = pd.concat(
        [fold["coefficients"] for fold in folds.values()], axis=1
    ).mean(axis=1)
    coefficients = coefficients.reindex(
        coefficients.abs().sort_values(ascending=False).index
    )
    print("\nRidge standardized coefficients, mean across folds (top 15 by magnitude)")
    print(coefficients.head(15).round(3).to_string())

    # CatBoost importance: share of prediction change per feature (sums to 100).
    importances = pd.concat(
        [fold["importances"] for fold in folds.values()], axis=1
    ).mean(axis=1).sort_values(ascending=False)
    print("\nCatBoost feature importance, mean across folds (top 15, sums to 100)")
    print(importances.head(15).round(2).to_string())

    # XGBoost importance: share of total gain per feature (sums to 1).
    xgb_importances = pd.concat(
        [fold["xgb_importances"] for fold in folds.values()], axis=1
    ).mean(axis=1).sort_values(ascending=False)
    print("\nXGBoost feature importance (gain share), mean across folds (top 15)")
    print(xgb_importances.head(15).round(3).to_string())

    # Random Forest importance: share of total error reduction per feature,
    # averaged over its trees (sums to 1).
    rf_importances = pd.concat(
        [fold["rf_importances"] for fold in folds.values()], axis=1
    ).mean(axis=1).sort_values(ascending=False)
    print("\nRandom Forest feature importance, mean across folds (top 15, sums to 1)")
    print(rf_importances.head(15).round(3).to_string())

    # Each season's largest misses (the tables printed above), saved for plotting.
    TOP_MISSES_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(top_misses, ignore_index=True).round(2).to_csv(
        TOP_MISSES_PATH, index=False
    )
    print(f"\nSaved each season's top {TOP_MISSES} misses to {TOP_MISSES_PATH}")


if __name__ == "__main__":
    run_experiment()
