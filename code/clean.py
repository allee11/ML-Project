import sys
from pathlib import Path

# Make the project root importable so the `code` package resolves when run directly.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import re

import pandas as pd

from code.clean_data import clean_passing_data, clean_rushing_data, join_clean_data


ROOT = PROJECT_ROOT
PASSING_DIR = ROOT / "data" / "passing"
RUSHING_DIR = ROOT / "data" / "rushing"
PASSING_CLEAN_DIR = ROOT / "data" / "cleaned" / "passing"
RUSHING_CLEAN_DIR = ROOT / "data" / "cleaned" / "rushing"
OUTPUT_DIR = ROOT / "clean_data" / "quarterbacks"
YEAR_PATTERN = re.compile(r"^(?P<year>\d{4})_(?P<stat>passing|rushing)\.csv$")
# nflverse's master player file links Pro-Football-Reference IDs (pfr_id) to
# each player's rookie season. Only those two columns are cached locally, so
# later runs don't need the network; delete the file to refresh it.
NFLVERSE_PLAYERS_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/players/players.csv"
)
ROOKIE_SEASONS_PATH = ROOT / "data" / "nflverse" / "rookie_seasons.csv"


def load_rookie_seasons() -> pd.Series:
    """Rookie season keyed by PFR player ID, downloading from nflverse if not cached."""
    if not ROOKIE_SEASONS_PATH.exists():
        print(f"Downloading nflverse players file from {NFLVERSE_PLAYERS_URL}")
        players = pd.read_csv(
            NFLVERSE_PLAYERS_URL, usecols=["pfr_id", "rookie_season"]
        ).dropna()
        ROOKIE_SEASONS_PATH.parent.mkdir(parents=True, exist_ok=True)
        players.astype({"rookie_season": int}).to_csv(
            ROOKIE_SEASONS_PATH, index=False
        )
    rookie_seasons = pd.read_csv(ROOKIE_SEASONS_PATH)
    return rookie_seasons.set_index("pfr_id")["rookie_season"]


def _find_yearly_paths(directory: Path, stat: str) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for path in directory.glob(f"*_{stat}.csv"):
        match = YEAR_PATTERN.match(path.name)
        if match:
            paths[match.group("year")] = path
    return paths


def process_year(
    year: str,
    passing_path: Path,
    rushing_path: Path,
    rookie_seasons: pd.Series,
) -> None:
    """Clean and join one year's passing and rushing source files."""
    cleaned_passing = clean_passing_data(pd.read_csv(passing_path))
    cleaned_rushing = clean_rushing_data(pd.read_csv(rushing_path))

    passing_clean_path = PASSING_CLEAN_DIR / f"{year}_passing.csv"
    rushing_clean_path = RUSHING_CLEAN_DIR / f"{year}_rushing.csv"
    output_path = OUTPUT_DIR / f"{year}_quarterbacks.csv"
    PASSING_CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    RUSHING_CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cleaned_passing.to_csv(passing_clean_path, index=False)
    cleaned_rushing.to_csv(rushing_clean_path, index=False)

    clean_data = join_clean_data(
        cleaned_passing, cleaned_rushing, rookie_seasons, int(year)
    )
    clean_data.to_csv(output_path, index=False)
    print(f"Wrote cleaned passing data to {passing_clean_path}")
    print(f"Wrote cleaned rushing data to {rushing_clean_path}")
    print(f"Wrote {len(clean_data)} quarterbacks to {output_path}")


if __name__ == "__main__":
    passing_paths = _find_yearly_paths(PASSING_DIR, "passing")
    rushing_paths = _find_yearly_paths(RUSHING_DIR, "rushing")
    rookie_seasons = load_rookie_seasons()
    for year, passing_path in sorted(passing_paths.items()):
        rushing_path = rushing_paths.get(year)
        if rushing_path is None:
            raise FileNotFoundError(
                f"No rushing CSV found for passing year {year}: "
                f"expected {RUSHING_DIR / f'{year}_rushing.csv'}"
            )
        process_year(year, passing_path, rushing_path, rookie_seasons)