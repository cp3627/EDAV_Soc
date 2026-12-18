"""Load the 2025 NWSL SkillCorner data from the shared zip file. Makes no API calls and needs no login.

Put the zip at data/EDAV_Soc_skillcorner_data.zip (git-ignored) and leave it zipped. If you don't have it,
build it from the SkillCorner API with src/skillcorner_download.py (needs a SkillCorner login).

Inside the zip, every file is gzip-compressed under skillcorner_api/:
    matches_1093.json.gz                                 list of matches
    matches/<id>/<id>_match.json.gz                      lineups, pitch size, referees
    matches/<id>/<id>_dynamic_events.csv.gz              one row per event
    matches/<id>/<id>_phases_of_play.csv.gz
    matches/<id>/<id>_tracking_extrapolated.jsonl.gz     one line per frame (10 fps)
    matches/<id>/<id>_<file>.unavailable                 SkillCorner refused this file; the text says why
"""

import gzip
import json
import os
import zipfile
from functools import cache
from pathlib import Path

import pandas as pd

DEFAULT_COMPETITION_EDITION = 1093  # USA - NWSL - 2025
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
# Set EDAV_SOC_DATA_ZIP to read another zip in the same layout, e.g. the A-League open-data zip that
# scripts/build_opendata_zip.py builds.
ZIP_PATH = Path(os.environ.get("EDAV_SOC_DATA_ZIP", DATA_DIR / "EDAV_Soc_skillcorner_data.zip"))
ZIP_PREFIX = "skillcorner_api/"


class DataUnavailable(Exception):
    """SkillCorner doesn't serve this file: tracking quality is below their standard or the match hasn't been
    processed. The zip records this in a .unavailable file."""


class DataMissing(Exception):
    """The file isn't in the zip and SkillCorner hasn't refused it, e.g. the download hit a server error.
    Running src/skillcorner_download.py again retries it."""


def match_path(match_id: int, suffix: str) -> str:
    """Path of one match file inside the zip, without the prefix and .gz, e.g. matches/1/1_match.json."""
    return f"matches/{match_id}/{match_id}_{suffix}"


@cache
def _zip() -> zipfile.ZipFile:
    if not ZIP_PATH.exists():
        raise FileNotFoundError(
            f"{ZIP_PATH} not found. Put the shared data zip there, or build it from the SkillCorner API with "
            "`python3 -m src.skillcorner_download --all --tracking`."
        )
    return zipfile.ZipFile(ZIP_PATH)


@cache
def _names() -> frozenset[str]:
    return frozenset(_zip().namelist())


def reload() -> None:
    """Forget the open zip, so the next load reads the file again (after skillcorner_download rebuilds it)."""
    if _zip.cache_info().currsize:
        _zip().close()
    _zip.cache_clear()
    _names.cache_clear()


def _open(rel_path: str):
    """Open <rel_path>.gz from the zip as a binary file, decompressing as it reads."""
    name = f"{ZIP_PREFIX}{rel_path}.gz"
    if name in _names():
        return gzip.GzipFile(fileobj=_zip().open(name))
    marker = f"{ZIP_PREFIX}{rel_path}.unavailable"
    if marker in _names():
        raise DataUnavailable(_zip().read(marker).decode())
    raise DataMissing(f"{rel_path} is not in {ZIP_PATH.name}")


def _read_json(rel_path: str):
    with _open(rel_path) as f:
        return json.load(f)


def load_matches(competition_edition: int = DEFAULT_COMPETITION_EDITION) -> pd.DataFrame:
    """One row per match: id, date, home/away team ids and names."""
    matches = pd.json_normalize(_read_json(f"matches_{competition_edition}.json"), sep="_")
    matches["date_time"] = pd.to_datetime(matches["date_time"])
    return matches.sort_values("date_time").reset_index(drop=True)


def match_ids(competition_edition: int = DEFAULT_COMPETITION_EDITION) -> list[int]:
    return load_matches(competition_edition)["id"].tolist()


def available_match_ids(competition_edition: int = DEFAULT_COMPETITION_EDITION) -> list[int]:
    """Match ids whose dynamic events are in the zip."""
    return [m for m in match_ids(competition_edition)
            if f"{ZIP_PREFIX}{match_path(m, 'dynamic_events.csv')}.gz" in _names()]


def load_match_info(match_id: int) -> dict:
    """Lineups, referees, pitch size, etc. for one match."""
    return _read_json(match_path(match_id, "match.json"))


def load_dynamic_events(match_id: int) -> pd.DataFrame:
    with _open(match_path(match_id, "dynamic_events.csv")) as f:
        return pd.read_csv(f, low_memory=False)


def load_phases_of_play(match_id: int) -> pd.DataFrame:
    with _open(match_path(match_id, "phases_of_play.csv")) as f:
        return pd.read_csv(f)


def load_tracking(match_id: int) -> pd.DataFrame:
    """Raw tracking: one row per frame (10 fps) with nested ball_data / player_data columns."""
    with _open(match_path(match_id, "tracking_extrapolated.jsonl")) as f:
        tracking = pd.read_json(f, lines=True, convert_dates=False)
    tracking["timestamp"] = pd.to_timedelta(tracking["timestamp"])
    tracking["period"] = tracking["period"].astype("Int64")
    return tracking


def tracking_to_long(tracking: pd.DataFrame) -> pd.DataFrame:
    """Flatten tracking to one row per (frame, player), plus ball rows with player_id = NA.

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
