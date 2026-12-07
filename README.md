# NFL Quarterback Fantasy Points Prediction

Predicts a quarterback's **fantasy points per game** for the next season using only stats from the season before. Four models are compared against a simple baseline:

- **Ridge regression** (scikit-learn), a linear model with its penalty strength tuned on a validation season
- **CatBoost** gradient-boosted trees, which also use `Player` and `Team` as categorical features
- **XGBoost** gradient-boosted trees
- **Random Forest** (scikit-learn), an average of 500 independently grown trees
- **Baseline**: assumes this season's points per game equal last season's

Models are scored with walk-forward evaluation over the 2021–2025 seasons, so every test season is predicted by models that only saw earlier seasons. Random Forest had the lowest mean RMSE (3.28 vs. 3.73 for the baseline), so it is used to forecast the **2026 season** from 2025 stats.

---

## Requirements

### 1. Python

- **Python 3.10 or newer** (developed and tested on Python 3.12.6)

Check your version:

```bash
python3 --version
```

If you don't have it, download it from <https://www.python.org/downloads/> or install it with Homebrew on macOS (`brew install python`).

### 2. Python packages

| Package        | Used for                                             | Tested version |
|----------------|------------------------------------------------------|----------------|
| `pandas`       | Loading, cleaning and joining the CSV data           | 3.1.2          |
| `numpy`        | Numerical work and error metrics                     | 2.5.5          |
| `scikit-learn` | Ridge regression, Random Forest, scaling, grid search | 1.9.1          |
| `catboost`     | CatBoost gradient-boosted tree model                 | 1.2.10         |
| `xgboost`      | XGBoost gradient-boosted tree model                  | 3.4.1          |
| `matplotlib`   | Charts in the results notebook (optional)            | 3.11.2         |
| `seaborn`      | Charts in the results notebook (optional)            | 0.13.2         |

`scipy` is installed automatically as a dependency of scikit-learn. `matplotlib` and `seaborn` are only needed for `results/rmse_viz.ipynb`.

Install them (a virtual environment is recommended):

```bash
# from the project root
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install pandas numpy scikit-learn catboost xgboost matplotlib seaborn
```

To match the tested versions exactly:

```bash
pip install pandas==3.1.2 numpy==2.5.5 scikit-learn==1.9.1 catboost==1.2.10 \
            xgboost==3.4.1 matplotlib==3.11.2 seaborn==0.13.2
```

### 3. Data

The raw season stats are already included in `data/passing/` and `data/rushing/` for 2016 to 2025. You only need to download data if you want to add or refresh a season.

The files are the season **Passing** and **Rushing** tables from [Pro-Football-Reference](https://www.pro-football-reference.com/) (for example `https://www.pro-football-reference.com/years/2025/passing.htm` and `.../years/2025/rushing.htm`). To add a season:

1. Open the table, choose **Share & Export → Get table as CSV**, and save it.
2. **Export it in the table's default order.** Don't sort by a column first: a sorted export adds an arrow to that column's header (e.g. `Pos▲`), which breaks the cleaning script.
3. Make sure the file has a **single header row**. The first line should start with `Rk,Player,Age,Team,Pos,...`, matching the existing files.
4. Name the files `YYYY_passing.csv` and `YYYY_rushing.csv` and put them in `data/passing/` and `data/rushing/`.

Every passing year needs a rushing file for the same year, or the cleaning script stops with an error.

#### Years of experience (nflverse)

Years of experience (`YOE`) comes from [nflverse](https://github.com/nflverse), a free, open NFL dataset. The cleaning script downloads nflverse's `players.csv` once, keeps only each player's Pro-Football-Reference ID and rookie season, and caches them in `data/nflverse/rookie_seasons.csv`. Later runs read that file and don't need the internet. Delete it to download a fresh copy (for example, after adding a new season with new rookies).

---

## Project structure

```
ML-Project/
├── code/
│   ├── __init__.py
│   ├── clean_data.py            # Cleaning and joining functions (library code)
│   ├── clean.py                 # Step 1: builds the cleaned CSVs for every year
│   ├── model.py                 # Step 2: trains and evaluates all models and the baseline
│   ├── predict.py               # Step 3: forecasts next season's points per game with Random Forest
│   └── 2025_cleaned_EDA.ipynb   # Exploratory analysis
├── data/
│   ├── passing/                 # Raw passing stats, YYYY_passing.csv
│   ├── rushing/                 # Raw rushing stats, YYYY_rushing.csv
│   ├── nflverse/
│   │   └── rookie_seasons.csv   # PFR ID -> rookie season, cached from nflverse (generated)
│   └── cleaned/
│       ├── passing/             # Cleaned passing stats (generated)
│       └── rushing/             # Cleaned rushing stats (generated)
├── clean_data/
│   └── quarterbacks/            # Joined QB passing + rushing data, YYYY_quarterbacks.csv (generated)
├── results/
│   ├── rmse_by_season.csv       # RMSE per model per test season, plus the mean (generated)
│   ├── top_misses_abs_error.csv # Each season's 8 largest misses, absolute error per model (generated)
│   ├── predictions_2026.csv     # 2026 forecast for each QB (generated)
│   └── rmse_viz.ipynb           # Charts built from the CSVs above
└── catboost_info/               # CatBoost training logs (generated automatically, safe to delete)
```

---

## How to run

Run the scripts from the **project root** (`ML-Project/`). Each script adds the project root to Python's import path itself, so no extra setup is needed.

### Step 1: Clean the data

```bash
python3 code/clean.py
```

For each year with both a passing and a rushing file, this:

1. Cleans the passing data: keeps only QBs (and drops the now-redundant `Pos` column), keeps one row per player (for a player who changed teams mid-season, the row for his first team), splits the `QBrec` column (e.g. `4-12-0`) into `Wins`, `Losses` and `Ties`, drops unused columns (`Rk`, `GS`, `Awards`, `QBR`) and rows with missing values, and renames the two `Yds` columns to `PassYds` and `SkYds` (sack yards).
2. Cleans the rushing data: same one-row-per-player handling, keeps only QBs with at least one rushing attempt (dropping `Pos`), and fills missing values with 0. Rushing columns that share a name with a passing column get a `Rush` prefix (e.g. `RushAtt`, `RushYds`, `RushSucc%`).
3. Joins the two tables on the player ID and adds the target column `FtsyPtsPerGame`.
4. Adds `YOE` (years of experience: season minus rookie season, so a rookie is 0) from the cached nflverse file, matched on the Pro-Football-Reference player ID. The script stops with an error naming the player if a QB has no match.
5. Writes `data/cleaned/passing/YYYY_passing.csv`, `data/cleaned/rushing/YYYY_rushing.csv` and `clean_data/quarterbacks/YYYY_quarterbacks.csv`.

The cleaned files are already in the repository, so you can skip this step unless you changed or added raw data.

#### Fantasy scoring

```
FtsyPtsPerGame = ( 0.04 × PassYds + 4 × PassTD − 2 × Int
                 + 0.10 × RushYds + 6 × RushTD − 2 × Fumbles ) / Games
```

### Step 2: Train and evaluate the models

```bash
python3 code/model.py
```

This takes about **1.5 minutes**, mostly for the CatBoost and Random Forest grid searches.

What it does:

- **Builds season pairs.** Each row is one QB's stats from season *T−1* (the inputs) matched with his fantasy points per game in season *T* (the answer). QBs are matched by name, and only QBs who started at least 5 games in both seasons are kept. Rows are named by the season they predict, so the earliest pair, 2016 stats → 2017 points, is the "2017 pair."
- **Features.** Every numeric column from season *T−1*: 41 stats, including last season's points per game, `Age`, `YOE` and `RushSucc%`. Nothing from season *T* is used as an input. CatBoost also gets `Player` and `Team` as categorical features.
- **Walk-forward folds.** For each test season *T*, every model is tuned on validation season *T−1*, refit on training + validation, then predicts season *T* once:

  | Test season | Train (target seasons) | Validation | Rows: train / validation / test |
  |-------------|------------------------|------------|---------------------------------|
  | 2021        | 2017–2019              | 2020       | 79 / 29 / 26                    |
  | 2022        | 2017–2020              | 2021       | 108 / 26 / 31                   |
  | 2023        | 2017–2021              | 2022       | 134 / 31 / 26                   |
  | 2024        | 2017–2022              | 2023       | 165 / 26 / 29                   |
  | 2025        | 2017–2023              | 2024       | 191 / 29 / 30                   |

- **Ridge:** a median-imputation, standard-scaling and Ridge pipeline. `alpha` is searched over 50 values from 0.001 to 10,000 with `GridSearchCV` and a fixed validation split.
- **CatBoost:** grid search over `depth` {2, 4, 6}, `learning_rate` {0.03, 0.1}, `l2_leaf_reg` {1, 3, 10} and `iterations` {300, 800} (36 combinations).
- **XGBoost:** the same idea, over `max_depth` {2, 4, 6}, `learning_rate` {0.03, 0.1}, `reg_lambda` {1, 3, 10} and `n_estimators` {300, 800} (36 combinations). Uses the numeric features only.
- **Random Forest:** 500 trees, with a grid search over `max_depth` {3, 6, unlimited}, `min_samples_leaf` {1, 5, 10} and `max_features` {0.33, 0.66, 1.0} (27 combinations). Uses the numeric features only.

Every tree model picks the combination with the lowest RMSE on the validation season, then refits it on training + validation. The random seed is fixed (`RANDOM_SEED = 42`), so results are the same on every run. CatBoost and Random Forest use randomness internally, so a different seed gives slightly different results.

### Output

Printed to the terminal:

- For each test season: the chosen hyperparameters, an error table (RMSE, MAE, median absolute error, max error, R², bias, % of QBs predicted within 3 points, RMSE for starters with 10+ games, and RMSE compared with the baseline), and the 8 QBs the approaches missed by the most
- A summary across all test seasons: RMSE by season, one results table per model, pooled results, and a head-to-head count of which approach was closer for each QB
- Ridge's standardized coefficients and each tree model's feature importances, averaged across folds (top 15 each)

Saved to `results/` for plotting:

- **`rmse_by_season.csv`:** one row per model, one column per test season, then `Mean` (the average of the five seasons)
- **`top_misses_abs_error.csv`:** each season's 8 largest misses, one row per QB, with `Year`, `Player`, `G` (games that season), `Actual`, each approach's absolute error (`RidgeAbsErr`, `CatBoostAbsErr`, ...), and `Closest` (the approach with the smallest error)

### Step 3: Forecast the next season

```bash
python3 code/predict.py
```

This takes a few seconds and forecasts **2026** fantasy points per game with Random Forest, the model with the lowest mean RMSE in Step 2. It:

1. Reruns the latest walk-forward fold's tuning (validated on 2024) to pick the Random Forest hyperparameters, using the same grid as `model.py`.
2. Refits those settings on every known season pair, 2017–2025 target seasons (250 pairs), so the 2025 season is included in training.
3. Predicts 2026 for every QB who started at least 5 games in 2025, from his 2025 stats. 2026 starts aren't known yet, so only the 2025 starts filter applies.

The forecast season follows from the last evaluated season in `model.py` (`TEST_TARGET_YEARS`), so after adding a new season it moves forward a year on its own.

The results are printed and saved to **`results/predictions_2026.csv`**, sorted from highest to lowest forecast, with one row per QB: `Player`, `Team`, `Age`, `GS2025` (2025 games started), `PtsPerGame2025` (2025 points per game), `Predicted2026` and `Change` (forecast minus 2025).

### Step 4 (optional): Charts

Open `results/rmse_viz.ipynb` and run all cells. It reads the CSVs above and draws:

- a line chart of each model's RMSE across the test seasons
- a bar chart of each model's RMSE for each season
- a bar chart of each model's RMSE on each season's top-8 misses
- a bar chart of each model's mean RMSE over 2021–2025

Its last cell shows the 2026 forecast table from `predictions_2026.csv`.

The notebook reads its CSVs by file name, so it must run from inside the `results/` folder (Jupyter and VS Code do this by default). Rerun `code/model.py` (and `code/predict.py` for the forecast) first if you want the notebook to reflect new results.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'catboost'` (or `xgboost`, `pandas`, `sklearn`, `seaborn`) | Install the packages (see [Python packages](#2-python-packages)) and make sure your virtual environment is active. For the notebook, install `matplotlib` and `seaborn` in whichever Python the notebook's kernel uses. |
| `ModuleNotFoundError: No module named 'code.clean_data'; 'code' is not a package` | Run the scripts by file path from the project root (`python3 code/clean.py`), not from inside another folder. The project's `code/` folder has the same name as Python's built-in `code` module, so it only loads when the project root comes first on the import path, which the scripts set up themselves. |
| `FileNotFoundError: No rushing CSV found for passing year ...` | Add the matching `data/rushing/YYYY_rushing.csv` file. |
| `KeyError: 'Pos'` | The CSV was exported while the table was sorted, so its header reads `Pos▲` (or similar). Re-export it in the default order, or rename the header to `Pos`. |
| `KeyError` on a column such as `QBrec` or `Player-additional` | A newly downloaded CSV probably has an extra header row or different columns. Compare its first line with an existing file in the same folder. |
| `ValueError: No nflverse rookie season for YYYY QBs: [...]` | The cached `data/nflverse/rookie_seasons.csv` is missing those players, usually new rookies. Delete the file and rerun `code/clean.py` to download a fresh copy. |
| Download error from `github.com/nflverse` | The first run of `code/clean.py` needs internet access to download the nflverse players file. Later runs use the cached copy. |
| `FileNotFoundError` for `rmse_by_season.csv` or `predictions_2026.csv` in the notebook | Run `code/model.py` (or `code/predict.py` for the forecast) first, and make sure the notebook runs from inside `results/`. |
| `incompatible architecture (have 'arm64', need 'x86_64')` on a Mac | Your terminal is running as Intel (Rosetta) while the packages were installed for Apple Silicon. Run the scripts with `arch -arm64 python3 code/model.py`, or use a terminal that isn't running under Rosetta. |
| CatBoost or XGBoost installation fails | Upgrade pip first (`pip install --upgrade pip`). Both ship prebuilt wheels for current Python versions on macOS, Linux and Windows. |

---

## Credits

The code in this project (data cleaning, modeling, evaluation and forecasting scripts) and this README were written with [Claude Code](https://claude.com/claude-code), Anthropic's AI coding assistant.

Raw NFL statistics come from [Pro-Football-Reference](https://www.pro-football-reference.com/). Years of experience comes from [nflverse](https://github.com/nflverse).
