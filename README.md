# NFL Quarterback Fantasy Points Prediction

Predicts a quarterback's **fantasy points per game** for the next season using only stats from the season before. Two models are compared against a simple baseline:

- **Ridge regression** (scikit-learn), with the penalty strength tuned on a validation season
- **CatBoost** gradient-boosted trees, which also use `Player` and `Team` as categorical features
- **Baseline**: assumes this season's points per game equal last season's

Models are scored with walk-forward evaluation over the 2023, 2024 and 2025 seasons, so every test season is predicted by models that only saw earlier seasons.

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

| Package        | Used for                                    | Tested version |
|----------------|---------------------------------------------|----------------|
| `pandas`       | Loading, cleaning and joining the CSV data  | 3.0.6          |
| `numpy`        | Numerical work and error metrics            | 2.5.4          |
| `scikit-learn` | Ridge regression, scaling, grid search      | 1.9.1          |
| `catboost`     | CatBoost gradient-boosted tree model        | 1.2.10         |

`scipy` is installed automatically as a dependency of scikit-learn.

Install them (a virtual environment is recommended):

```bash
# from the project root
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install pandas numpy scikit-learn catboost
```

To match the tested versions exactly:

```bash
pip install pandas==3.0.6 numpy==2.5.4 scikit-learn==1.9.1 catboost==1.2.10
```

### 3. Data

The raw season stats are already included in `data/passing/` and `data/rushing/` for 2020 to 2025. You only need to download data if you want to add or refresh a season.

The files are the season **Passing** and **Rushing** tables from [Pro-Football-Reference](https://www.pro-football-reference.com/) (for example `https://www.pro-football-reference.com/years/2025/passing.htm` and `.../years/2025/rushing.htm`). To add a season:

1. Open the table, choose **Share & Export → Get table as CSV**, and save it.
2. Make sure the file has a **single header row**. The first line should start with `Rk,Player,Age,Team,Pos,...`, matching the existing files.
3. Name the files `YYYY_passing.csv` and `YYYY_rushing.csv` and put them in `data/passing/` and `data/rushing/`.

Every passing year needs a rushing file for the same year, or the cleaning script stops with an error.

---

## Project structure

```
ML-Project/
├── code/
│   ├── __init__.py
│   └── clean_data.py          # Cleaning and joining functions (library code)
├── script/
│   ├── __init__.py
│   ├── clean.py               # Step 1: builds the cleaned CSVs for every year
│   └── model.py               # Step 2: trains and evaluates Ridge, CatBoost and the baseline
├── data/
│   ├── passing/               # Raw passing stats, YYYY_passing.csv
│   ├── rushing/               # Raw rushing stats, YYYY_rushing.csv
│   └── cleaned/
│       ├── passing/           # Cleaned passing stats (generated)
│       └── rushing/           # Cleaned rushing stats (generated)
├── clean_data/
│   └── quarterbacks/          # Joined QB passing + rushing data, YYYY_quarterbacks.csv (generated)
└── catboost_info/             # CatBoost training logs (generated automatically, safe to delete)
```

---

## How to run

Run both commands from the **project root** (`ML-Project/`). Each script adds the project root to Python's import path itself, so no extra setup is needed.

### Step 1: Clean the data

```bash
python3 script/clean.py
```

For each year with both a passing and a rushing file, this:

1. Cleans the passing data: keeps only QBs, removes duplicate rows for players who changed teams mid-season, splits the `QBrec` column (e.g. `4-12-0`) into `Wins`, `Losses` and `Ties`, drops unused columns (`Rk`, `GS`, `Awards`, `QBR`) and rows with missing values, and renames the two `Yds` columns to `PassYds` and `SkYds` (sack yards).
2. Cleans the rushing data: same duplicate handling, keeps players with at least one rushing attempt, and fills missing values with 0.
3. Joins the two tables on the player ID and adds the target column `FtsyPtsPerGame`.
4. Writes `data/cleaned/passing/YYYY_passing.csv`, `data/cleaned/rushing/YYYY_rushing.csv` and `clean_data/quarterbacks/YYYY_quarterbacks.csv`.

The cleaned files are already in the repository, so you can skip this step unless you changed or added raw data.

#### Fantasy scoring

```
FtsyPtsPerGame = ( 0.04 × PassYds + 4 × PassTD − 2 × Int
                 + 0.10 × RushYds + 6 × RushTD − 2 × Fumbles ) / Games
```

### Step 2: Train and evaluate the models

```bash
python3 script/model.py
```

This takes about **1 minute**, mostly for the CatBoost grid search (36 settings per fold, single-threaded so results are the same on every run).

What it does:

- **Builds season pairs.** Each row is one QB's stats from season *T−1* matched with their fantasy points per game in season *T*. Only QBs who started at least 6 games in both seasons are kept.
- **Walk-forward folds.** For each test season *T*, the models are tuned on season *T−1* and trained on all earlier pairs:

  | Test season | Train target seasons | Validation season |
  |-------------|----------------------|-------------------|
  | 2023        | 2021                 | 2022              |
  | 2024        | 2021–2022            | 2023              |
  | 2025        | 2021–2023            | 2024              |

- **Ridge:** a median-imputation, standard-scaling and Ridge pipeline. `alpha` is searched over 50 values from 0.001 to 10,000 with `GridSearchCV` and a fixed validation split.
- **CatBoost:** grid search over `depth`, `learning_rate`, `l2_leaf_reg` and `iterations`, then refit on train + validation.

### Output

Printed to the terminal:

- For each test season: the chosen hyperparameters, an error table (RMSE, MAE, median absolute error, max error, R², bias, % of QBs predicted within 3 points, RMSE for starters with 10+ games, and RMSE compared with the baseline), and the QBs each approach missed by the most
- A summary across all test seasons: RMSE by season, pooled results, and a head-to-head count of which approach was closer for each QB
- Ridge's standardized coefficients and CatBoost's feature importances, averaged across folds (top 15 each)

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'catboost'` (or `pandas`, `sklearn`) | Install the packages (see [Python packages](#2-python-packages)) and make sure your virtual environment is active. |
| `ModuleNotFoundError: No module named 'code.clean_data'; 'code' is not a package` | Run the scripts by file path from the project root (`python3 script/clean.py`), not from inside another folder. The project's `code/` folder has the same name as Python's built-in `code` module, so it only loads when the project root comes first on the import path, which the scripts set up themselves. |
| `FileNotFoundError: No rushing CSV found for passing year ...` | Add the matching `data/rushing/YYYY_rushing.csv` file. |
| `KeyError` on a column such as `QBrec` or `Player-additional` | A newly downloaded CSV probably has an extra header row or different columns. Compare its first line with an existing file in the same folder. |
| CatBoost installation fails | Upgrade pip first (`pip install --upgrade pip`). CatBoost ships prebuilt wheels for current Python versions on macOS, Linux and Windows. |

---

## Credits

The code in this project (data cleaning, modeling and evaluation scripts) and this README were written with [Claude Code](https://claude.com/claude-code), Anthropic's AI coding assistant.

Raw NFL statistics come from [Pro-Football-Reference](https://www.pro-football-reference.com/).
