"""Load SkillCorner data through the official API client (`pip install skillcorner`).

Mirrors src/opendata.py: same function names and return formats, so analysis code can switch
sources by changing the import. Files are cached under data/skillcorner_api/ in the same layout.

Credentials are read from a .env file in the repo root (git-ignored):
    SKILLCORNER_USERNAME=...
    SKILLCORNER_PASSWORD=...

Usage from the repo root:
    python3 -m src.skillcorner_api                      # list available competitions + matches
    python3 -m src.skillcorner_api 2044623 --tracking   # one match, including tracking
    python3 -m src.skillcorner_api --all                # every match without tracking
"""

import argparse
import json
import os
from functools import cache
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from skillcorner.client import SkillcornerClient

from src.opendata import tracking_to_long  # noqa: F401  (re-exported so both modules share an API)

DEFAULT_COMPETITION_EDITION = 1093  # USA - NWSL - 2025
CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "skillcorner_api"


@cache
def client() -> SkillcornerClient:
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    # The client reads env vars at import time, before .env is loaded, so pass them explicitly.
    return SkillcornerClient(username=os.environ["SKILLCORNER_USERNAME"], password=os.environ["SKILLCORNER_PASSWORD"])


def _cached(rel_path: str, download) -> Path:
    """Return data/skillcorner_api/<rel_path>, calling download(path) first if it isn't cached."""
    dest = CACHE_DIR / rel_path
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {rel_path}")
        tmp = dest.with_suffix(dest.suffix + ".part")
        download(tmp)
        tmp.rename(dest)
    return dest


def _write_json(obj, path: Path) -> None:
    path.write_text(json.dumps(obj))


def _match_path(match_id: int, suffix: str) -> str:
    return f"matches/{match_id}/{match_id}_{suffix}"


def load_competition_editions() -> pd.DataFrame:
    """Competition editions this account has access to."""
    return pd.json_normalize(client().get_competition_editions(params={"user": "true"}), sep="_")


def load_matches(competition_edition: int = DEFAULT_COMPETITION_EDITION) -> pd.DataFrame:
    """One row per match: id, date, home/away team ids and names."""
    path = _cached(
        f"matches_{competition_edition}.json",
        lambda p: _write_json(
            client().get_matches(params={"competition_edition": competition_edition, "user": "true"}), p
        ),
    )
    with open(path) as f:
        matches = pd.json_normalize(json.load(f), sep="_")
    matches["date_time"] = pd.to_datetime(matches["date_time"])
    return matches.sort_values("date_time").reset_index(drop=True)


def match_ids(competition_edition: int = DEFAULT_COMPETITION_EDITION) -> list[int]:
    return load_matches(competition_edition)["id"].tolist()


def load_match_info(match_id: int) -> dict:
    """Lineups, referees, pitch size, etc. for one match."""
    path = _cached(
        _match_path(match_id, "match.json"),
        lambda p: _write_json(client().get_match(match_id=match_id), p),
    )
    with open(path) as f:
        return json.load(f)


def load_dynamic_events(match_id: int) -> pd.DataFrame:
    path = _cached(
        _match_path(match_id, "dynamic_events.csv"),
        lambda p: p.write_bytes(client().get_dynamic_events(match_id=match_id)),
    )
    return pd.read_csv(path, low_memory=False)


def load_phases_of_play(match_id: int) -> pd.DataFrame:
    path = _cached(
        _match_path(match_id, "phases_of_play.csv"),
        lambda p: p.write_bytes(client().get_dynamic_events_phases_of_play(match_id=match_id)),
    )
    return pd.read_csv(path)


def _download_tracking(match_id: int, path: Path) -> None:
    frames = client().get_match_tracking_data(match_id=match_id, params={"data_version": 3})
    with open(path, "w") as f:
        for frame in frames:
            f.write(json.dumps(frame) + "\n")


def load_tracking(match_id: int) -> pd.DataFrame:
    """Raw tracking: one row per frame (10 fps) with nested ball_data / player_data columns."""
    path = _cached(
        _match_path(match_id, "tracking_extrapolated.jsonl"),
        lambda p: _download_tracking(match_id, p),
    )
    tracking = pd.read_json(path, lines=True, convert_dates=False)
    tracking["timestamp"] = pd.to_timedelta(tracking["timestamp"])
    tracking["period"] = tracking["period"].astype("Int64")
    return tracking


def download_match(match_id: int, tracking: bool = False) -> None:
    load_match_info(match_id)
    load_dynamic_events(match_id)
    load_phases_of_play(match_id)
    if tracking:
        load_tracking(match_id)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download SkillCorner API data into data/skillcorner_api/.")
    parser.add_argument("match_ids", nargs="*", type=int, help="match ids to download")
    parser.add_argument("--all", action="store_true", help="download every match in the competition edition")
    parser.add_argument("--tracking", action="store_true", help="also download tracking data (~90 MB per match)")
    parser.add_argument("--competition-edition", type=int, default=DEFAULT_COMPETITION_EDITION)
    args = parser.parse_args()

    editions = load_competition_editions()
    print("Competition editions available to this account:")
    print(editions[["id", "name"]].to_string(index=False))

    matches = load_matches(args.competition_edition)
    ids = matches["id"].tolist() if args.all else args.match_ids
    for i, match_id in enumerate(ids, 1):
        print(f"[{i}/{len(ids)}] match {match_id}")
        download_match(match_id, tracking=args.tracking)

    print(f"\n{len(matches)} matches in competition edition {args.competition_edition}. Most recent:")
    print(matches[["id", "date_time", "home_team_short_name", "away_team_short_name"]].tail(10).to_string(index=False))
    print(f"\nData cached in {CACHE_DIR}")


if __name__ == "__main__":
    main()
