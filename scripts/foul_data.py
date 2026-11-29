"""Shared local-data loading and validation for modeling and notebooks."""

from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
TRAINING_SEASONS = ("2122", "2223", "2324", "2425", "2526")
HOLDOUT_SEASON = "2627"
ALL_SEASONS = (*TRAINING_SEASONS, HOLDOUT_SEASON)


def load_matches(seasons=ALL_SEASONS) -> pd.DataFrame:
    """Load explicit seasons and normalize labels before creating identifiers."""
    columns = [
        "Date", "HomeTeam", "AwayTeam", "Referee", "HF", "AF",
        "FTHG", "FTAG", "FTR",
    ]
    frames = []
    for season in seasons:
        path = PROJECT_DIR / "data" / "raw" / f"E0_{season}.csv"
        matches = pd.read_csv(path, usecols=columns)
        for column in ["HomeTeam", "AwayTeam", "Referee"]:
            matches[column] = (
                matches[column].str.normalize("NFKC").str.split().str.join(" ")
            )
            if matches[column].eq("").any():
                raise ValueError(f"Empty {column} label in {path.name}")
        if matches.empty or matches[columns].isna().any().any():
            raise ValueError(f"Empty file or missing required values in {path.name}")
        matches["Date"] = pd.to_datetime(matches["Date"], format="%d/%m/%Y")
        for column in ["HF", "AF", "FTHG", "FTAG"]:
            values = pd.to_numeric(matches[column], errors="raise")
            if ((values < 0) | (values % 1 != 0)).any():
                raise ValueError(f"Invalid count in {column} in {path.name}")
            matches[column] = values.astype("int64")
        if matches["HomeTeam"].eq(matches["AwayTeam"]).any():
            raise ValueError(f"A team plays itself in {path.name}")
        matches["season"] = str(season)
        frames.append(matches)

    if not frames:
        raise ValueError("Supply at least one season.")
    matches = pd.concat(frames, ignore_index=True)
    key = ["season", "Date", "HomeTeam", "AwayTeam"]
    if matches.duplicated(key).any():
        raise ValueError("Duplicate match records after normalizing labels.")
    matches = matches.sort_values(key).reset_index(drop=True)
    matches["match_id"] = (
        matches["season"] + "_" + matches["Date"].dt.strftime("%Y-%m-%d")
        + "_" + matches["HomeTeam"] + "_" + matches["AwayTeam"]
    )
    return matches


def to_team_matches(matches: pd.DataFrame) -> pd.DataFrame:
    """Represent each fixture twice, once from each team's perspective."""
    columns = [
        "match_id", "season", "Date", "HomeTeam", "AwayTeam", "Referee",
        "HF", "AF", "FTHG", "FTAG",
    ]
    home = matches[columns].rename(columns={
        "Date": "date",
        "Referee": "referee",
        "HomeTeam": "team",
        "AwayTeam": "opponent",
        "HF": "fouls_committed",
        "AF": "fouls_drawn",
        "FTHG": "goals_for",
        "FTAG": "goals_against",
    })
    away = matches[columns].rename(columns={
        "Date": "date",
        "Referee": "referee",
        "AwayTeam": "team",
        "HomeTeam": "opponent",
        "AF": "fouls_committed",
        "HF": "fouls_drawn",
        "FTAG": "goals_for",
        "FTHG": "goals_against",
    })
    home["is_home"] = True
    away["is_home"] = False
    return pd.concat([home, away], ignore_index=True)


def load_team_data(seasons=ALL_SEASONS) -> pd.DataFrame:
    return to_team_matches(load_matches(seasons))
