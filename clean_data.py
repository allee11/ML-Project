from pathlib import Path

import pandas as pd


RUSHING_POSITIONS = {"QB", "WR", "RB", "TE", "FB", "WR/CB"}
JOIN_KEY = "Player-additional"
RUSHING_DUPLICATE_COLUMNS = {"Player", "Age", "Team", "Pos", "G"}


def _rename_duplicate_passing_columns(columns: list[str]) -> dict[str, str]:
    """Give pandas' two auto-numbered passing-yard columns distinct names."""
    renamed: dict[str, str] = {}
    if "Yds" in columns:
        renamed["Yds"] = "PassYds"
    if "Yds.1" in columns:
        renamed["Yds.1"] = "SkYds"
    return renamed


def clean_passing_data(passing_data: pd.DataFrame) -> pd.DataFrame:
    """Clean passing data using the EDA preparation order."""
    passing_data = passing_data.loc[passing_data["Pos"].eq("QB")].copy()

    player_counts = passing_data[JOIN_KEY].value_counts()
    passing_data["_entry_number"] = passing_data.groupby(
        JOIN_KEY
    ).cumcount()
    passing_data = passing_data.loc[
        passing_data[JOIN_KEY].map(player_counts).eq(1)
        | passing_data["_entry_number"].eq(1)
    ].drop(columns="_entry_number")

    record_columns = passing_data["QBrec"].str.split("-", expand=True).fillna(0)
    record_columns.columns = ["Wins", "Losses", "Ties"]
    record_columns = record_columns.astype(int)
    passing_data = passing_data.drop(columns="QBrec").join(record_columns)
    passing_data = passing_data.drop(
        columns=["Rk", "GS", "Awards", "QBR"],
    )
    passing_data = passing_data.dropna()
    return passing_data.rename(
        columns=_rename_duplicate_passing_columns(list(passing_data.columns))
    ).reset_index(drop=True)


def clean_rushing_data(rushing_data: pd.DataFrame) -> pd.DataFrame:
    """Clean rushing data using the EDA preparation order."""
    rushing_data = rushing_data.rename(columns={"-9999": JOIN_KEY})

    player_counts = rushing_data[JOIN_KEY].value_counts()
    rushing_data["_entry_number"] = rushing_data.groupby(
        JOIN_KEY
    ).cumcount()
    rushing_data = rushing_data.loc[
        rushing_data[JOIN_KEY].map(player_counts).eq(1)
        | rushing_data["_entry_number"].eq(1)
    ].drop(columns="_entry_number")
    rushing_data = rushing_data.drop(columns=["Rk", "GS", "Awards"])
    rushing_data = rushing_data.loc[rushing_data["Att"].gt(0)]
    rushing_data = rushing_data.fillna(0)
    rushing_data = rushing_data.loc[rushing_data["Pos"].isin(RUSHING_POSITIONS)]
    return rushing_data.reset_index(drop=True)


def join_clean_data(
    passing_data: pd.DataFrame,
    rushing_data: pd.DataFrame,
) -> pd.DataFrame:
    """Join cleaned passing and rushing data by player ID."""
    rushing_data = rushing_data.drop(
        columns=RUSHING_DUPLICATE_COLUMNS & set(rushing_data.columns)
    )
    passing_columns = set(passing_data.columns)
    if "Yds" in rushing_data.columns:
        rushing_data = rushing_data.rename(columns={"Yds": "RushYds"})
    shared_columns = (passing_columns & set(rushing_data.columns)) - {JOIN_KEY}
    rushing_data = rushing_data.rename(
        columns={column: f"Rush{column}" for column in shared_columns}
    )
    rushing_columns = [
        column for column in rushing_data.columns if column != JOIN_KEY
    ]
    result = passing_data.merge(
        rushing_data[[JOIN_KEY, *rushing_columns]],
        on=JOIN_KEY,
        how="left",
        validate="one_to_one",
    )
    result[rushing_columns] = result[rushing_columns].fillna(0)
    result["FtsyPtsPerGame"] = (
        (
            result["PassYds"] * 0.04
            + result["TD"] * 4
            - result["Int"] * 2
            + result["RushYds"] * 0.1
            + result["RushTD"] * 6
            - result["Fmb"] * 2
        )
        / result["G"]
    ).round(2)
    return result.drop(columns=JOIN_KEY).reset_index(drop=True)


def create_clean_quarterback_data(
    passing_path: Path,
    rushing_path: Path,
) -> pd.DataFrame:
    """Return cleaned passing quarterbacks joined with rushing statistics."""
    return join_clean_data(
        clean_passing_data(pd.read_csv(passing_path)),
        clean_rushing_data(pd.read_csv(rushing_path)),
    )
