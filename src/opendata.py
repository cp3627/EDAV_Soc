"""Load SkillCorner open data (https://github.com/SkillCorner/opendata).

Files are downloaded from GitHub on first use and cached under data/opendata/,
mirroring the layout of the upstream data/ directory.

Usage from the repo root:
    python3 -m src.opendata                      # matches list + season aggregates
    python3 -m src.opendata 1886347 --tracking   # one match, including tracking
    python3 -m src.opendata --all                # every match (tracking is ~90 MB/match)
"""

import argparse
import json
import urllib.request
from pathlib import Path

import pandas as pd

REPO = "SkillCorner/opendata"
BRANCH = "master"
RAW_URL = f"https://raw.githubusercontent.com/{REPO}/{BRANCH}/data"
# Tracking .jsonl files are stored in Git LFS, which raw.githubusercontent.com serves as pointer files.
LFS_URL = f"https://media.githubusercontent.com/media/{REPO}/{BRANCH}/data"

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "opendata"

AGGREGATES = {
    "physical": "aus1league_physicalaggregates_20242025.csv",
    "obr": "aus1league_obraggregates_20242025.csv",
    "passing": "aus1league_passingaggregates_20242025.csv",
}


def fetch(rel_path: str, lfs: bool = False, force: bool = False) -> Path:
    """Download data/<rel_path> from the opendata repo if not cached; return the local path."""
    dest = CACHE_DIR / rel_path
    if dest.exists() and not force:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"{LFS_URL if lfs else RAW_URL}/{rel_path}"
    print(f"Downloading {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dest)
    return dest


def _match_path(match_id: int, suffix: str) -> str:
    return f"matches/{match_id}/{match_id}_{suffix}"


def load_matches() -> pd.DataFrame:
    """One row per match: id, date, home/away team ids and names."""
    with open(fetch("matches.json")) as f:
        matches = pd.json_normalize(json.load(f), sep="_")
    matches["date_time"] = pd.to_datetime(matches["date_time"])
    return matches.sort_values("date_time").reset_index(drop=True)


def match_ids() -> list[int]:
    return load_matches()["id"].tolist()


def load_match_info(match_id: int) -> dict:
    """Lineups, referees, pitch size, etc. for one match."""
    with open(fetch(_match_path(match_id, "match.json"))) as f:
        return json.load(f)


def load_dynamic_events(match_id: int) -> pd.DataFrame:
    return pd.read_csv(fetch(_match_path(match_id, "dynamic_events.csv")), low_memory=False)


def load_phases_of_play(match_id: int) -> pd.DataFrame:
    return pd.read_csv(fetch(_match_path(match_id, "phases_of_play.csv")))


def load_tracking(match_id: int) -> pd.DataFrame:
    """Raw tracking: one row per frame (10 fps) with nested ball_data / player_data columns."""
    path = fetch(_match_path(match_id, "tracking_extrapolated.jsonl"), lfs=True)
    tracking = pd.read_json(path, lines=True, convert_dates=False)
    tracking["timestamp"] = pd.to_timedelta(tracking["timestamp"])
    tracking["period"] = tracking["period"].astype("Int64")
    return tracking


def tracking_to_long(tracking: pd.DataFrame) -> pd.DataFrame:
    """Flatten tracking to one row per (frame, player), plus ball rows with player_id = NaN.

    Coordinates are in meters with (0, 0) at the center of the pitch.
    """
    frame_cols = ["frame", "timestamp", "period"]
    players = tracking[frame_cols + ["player_data"]].explode("player_data").dropna(subset=["player_data"])
    players = pd.concat(
        [players[frame_cols].reset_index(drop=True), pd.json_normalize(players["player_data"].tolist())],
        axis=1,
    )

    ball = tracking[frame_cols + ["ball_data"]].dropna(subset=["ball_data"])
    ball = pd.concat(
        [ball[frame_cols].reset_index(drop=True), pd.json_normalize(ball["ball_data"].tolist())],
        axis=1,
    )
    ball["player_id"] = pd.NA

    long = pd.concat([players, ball], ignore_index=True).dropna(subset=["x", "y"])
    long["player_id"] = long["player_id"].astype("Int64")
    return long.sort_values(["frame", "player_id"], na_position="last").reset_index(drop=True)


def load_aggregates(kind: str) -> pd.DataFrame:
    """Season-level player aggregates for the 2024/25 A-League: 'physical', 'obr' or 'passing'."""
    return pd.read_csv(fetch(f"aggregates/{AGGREGATES[kind]}"))


def download_match(match_id: int, tracking: bool = False) -> None:
    for suffix in ["match.json", "dynamic_events.csv", "phases_of_play.csv"]:
        fetch(_match_path(match_id, suffix))
    if tracking:
        fetch(_match_path(match_id, "tracking_extrapolated.jsonl"), lfs=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download SkillCorner open data into data/opendata/.")
    parser.add_argument("match_ids", nargs="*", type=int, help="match ids to download (see matches.json)")
    parser.add_argument("--all", action="store_true", help="download every match")
    parser.add_argument("--tracking", action="store_true", help="also download tracking data (~90 MB per match)")
    args = parser.parse_args()

    matches = load_matches()
    for kind in AGGREGATES:
        load_aggregates(kind)

    ids = matches["id"].tolist() if args.all else args.match_ids
    for match_id in ids:
        download_match(match_id, tracking=args.tracking)

    print(f"\n{len(matches)} matches available:")
    print(matches[["id", "date_time", "home_team_short_name", "away_team_short_name"]].to_string(index=False))
    print(f"\nData cached in {CACHE_DIR}")


if __name__ == "__main__":
    main()
