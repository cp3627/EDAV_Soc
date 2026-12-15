"""Load SkillCorner data (2025 NWSL season) through the official API client (`pip install skillcorner`).

Files are cached under data/skillcorner_api/ on first use, gzip-compressed (tracking shrinks from about
86 MB to 8 MB per match). pandas reads the .gz files directly. Files downloaded before compression was
added are still read as they are; `--compress-existing` converts them.

Credentials are read from a .env file in the repo root (git-ignored):
    SKILLCORNER_USERNAME=...
    SKILLCORNER_PASSWORD=...

Usage from the repo root:
    python3 -m src.skillcorner_api                      # list available competitions + matches
    python3 -m src.skillcorner_api 2044623 --tracking   # one match, including tracking
    python3 -m src.skillcorner_api --all                # every match without tracking
    python3 -m src.skillcorner_api --compress-existing  # gzip files cached before compression was added
"""

import argparse
import gzip
import hashlib
import json
import os
from functools import cache
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from fitrequest.errors import HTTPStatusError
from skillcorner.client import SkillcornerClient
DEFAULT_COMPETITION_EDITION = 1093  # USA - NWSL - 2025
CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "skillcorner_api"
GZIP_LEVEL = 6  # level 9 is ~6x slower for ~10% smaller files


@cache
def client() -> SkillcornerClient:
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    # The client reads env vars at import time, before .env is loaded, so pass them explicitly.
    return SkillcornerClient(username=os.environ["SKILLCORNER_USERNAME"], password=os.environ["SKILLCORNER_PASSWORD"])


class DataUnavailable(Exception):
    """SkillCorner doesn't serve this file: tracking quality is below their standard (400)
    or the match hasn't been processed (404). Delete the .unavailable marker to retry."""


def _existing(rel_path: str) -> Path | None:
    """The cached copy of rel_path: compressed (<rel_path>.gz) or, from before compression, uncompressed."""
    for path in (CACHE_DIR / f"{rel_path}.gz", CACHE_DIR / rel_path):
        if path.exists():
            return path
    return None


def _cached(rel_path: str, download) -> Path:
    """Return the cached copy of data/skillcorner_api/<rel_path>, downloading it first if needed.

    New downloads are saved as <rel_path>.gz: download(f) writes bytes to an open gzip file.
    A 400/404 response is remembered in a <rel_path>.unavailable marker so it isn't requested again.
    """
    if path := _existing(rel_path):
        return path
    dest = CACHE_DIR / f"{rel_path}.gz"
    marker = CACHE_DIR / f"{rel_path}.unavailable"
    if marker.exists():
        raise DataUnavailable(marker.read_text())
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {rel_path}")
    tmp = dest.with_name(dest.name + ".part")
    try:
        with gzip.open(tmp, "wb", compresslevel=GZIP_LEVEL) as f:
            download(f)
    except HTTPStatusError as err:
        tmp.unlink(missing_ok=True)
        if err.status_code not in (400, 404):
            raise
        marker.write_text(f"{rel_path}: {err.content.decode(errors='replace')}")
        raise DataUnavailable(marker.read_text()) from err
    tmp.rename(dest)
    return dest


def _read_json(path: Path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as f:
        return json.load(f)


def _json_bytes(obj) -> bytes:
    return json.dumps(obj).encode()


def _match_path(match_id: int, suffix: str) -> str:
    return f"matches/{match_id}/{match_id}_{suffix}"


def load_competition_editions() -> pd.DataFrame:
    """Competition editions this account has access to."""
    return pd.json_normalize(client().get_competition_editions(params={"user": "true"}), sep="_")


def load_matches(competition_edition: int = DEFAULT_COMPETITION_EDITION) -> pd.DataFrame:
    """One row per match: id, date, home/away team ids and names."""
    path = _cached(
        f"matches_{competition_edition}.json",
        lambda f: f.write(_json_bytes(
            client().get_matches(params={"competition_edition": competition_edition, "user": "true"})
        )),
    )
    matches = pd.json_normalize(_read_json(path), sep="_")
    matches["date_time"] = pd.to_datetime(matches["date_time"])
    return matches.sort_values("date_time").reset_index(drop=True)


def match_ids(competition_edition: int = DEFAULT_COMPETITION_EDITION) -> list[int]:
    return load_matches(competition_edition)["id"].tolist()


def cached_match_ids(competition_edition: int = DEFAULT_COMPETITION_EDITION) -> list[int]:
    """Match ids whose dynamic events are already downloaded (no API calls for events)."""
    return [m for m in match_ids(competition_edition)
            if _existing(_match_path(m, "dynamic_events.csv"))]


def load_match_info(match_id: int) -> dict:
    """Lineups, referees, pitch size, etc. for one match."""
    path = _cached(
        _match_path(match_id, "match.json"),
        lambda f: f.write(_json_bytes(client().get_match(match_id=match_id))),
    )
    return _read_json(path)


def load_dynamic_events(match_id: int) -> pd.DataFrame:
    path = _cached(
        _match_path(match_id, "dynamic_events.csv"),
        lambda f: f.write(client().get_dynamic_events(match_id=match_id)),
    )
    return pd.read_csv(path, low_memory=False)


def load_phases_of_play(match_id: int) -> pd.DataFrame:
    path = _cached(
        _match_path(match_id, "phases_of_play.csv"),
        lambda f: f.write(client().get_dynamic_events_phases_of_play(match_id=match_id)),
    )
    return pd.read_csv(path)


def _download_tracking(match_id: int, f) -> None:
    for frame in client().get_match_tracking_data(match_id=match_id, params={"data_version": 3}):
        f.write(_json_bytes(frame) + b"\n")


def load_tracking(match_id: int) -> pd.DataFrame:
    """Raw tracking: one row per frame (10 fps) with nested ball_data / player_data columns."""
    path = _cached(
        _match_path(match_id, "tracking_extrapolated.jsonl"),
        lambda f: _download_tracking(match_id, f),
    )
    tracking = pd.read_json(path, lines=True, convert_dates=False)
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


def _sha256(path: Path, opener=open) -> str:
    digest = hashlib.sha256()
    with opener(path, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def compress_existing() -> None:
    """Gzip every uncompressed file in the cache, check the copy decompresses to the same bytes, then delete
    the original. Markers and unfinished .part downloads are left alone."""
    files = sorted(p for p in CACHE_DIR.rglob("*")
                   if p.is_file() and p.suffix in (".json", ".csv", ".jsonl"))
    before = after = 0
    for path in files:
        dest = path.with_name(path.name + ".gz")
        tmp = dest.with_name(dest.name + ".part")
        with open(path, "rb") as src, gzip.open(tmp, "wb", compresslevel=GZIP_LEVEL) as out:
            while chunk := src.read(1 << 20):
                out.write(chunk)
        if _sha256(tmp, gzip.open) != _sha256(path):
            tmp.unlink()
            raise RuntimeError(f"compressed copy of {path} doesn't match; original kept")
        tmp.rename(dest)
        before += path.stat().st_size
        after += dest.stat().st_size
        path.unlink()
    print(f"Compressed {len(files)} files: {before / 1e6:,.0f} MB -> {after / 1e6:,.0f} MB")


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
    parser.add_argument("--tracking", action="store_true", help="also download tracking data (~8 MB per match, compressed)")
    parser.add_argument("--competition-edition", type=int, default=DEFAULT_COMPETITION_EDITION)
    parser.add_argument("--compress-existing", action="store_true",
                        help="gzip files cached before compression was added, then exit (no API calls)")
    args = parser.parse_args()

    if args.compress_existing:
        compress_existing()
        return

    editions = load_competition_editions()
    print("Competition editions available to this account:")
    print(editions[["id", "name"]].to_string(index=False))

    matches = load_matches(args.competition_edition)
    ids = matches["id"].tolist() if args.all else args.match_ids
    for i, match_id in enumerate(ids, 1):
        print(f"[{i}/{len(ids)}] match {match_id}")
        try:
            download_match(match_id, tracking=args.tracking)
        except DataUnavailable as err:
            print(f"  skipped: {err}")
        except HTTPStatusError as err:
            print(f"  server error {err.status_code}, rerun later to retry")

    print(f"\n{len(matches)} matches in competition edition {args.competition_edition}. Most recent:")
    print(matches[["id", "date_time", "home_team_short_name", "away_team_short_name"]].tail(10).to_string(index=False))
    print(f"\nData cached in {CACHE_DIR}")


if __name__ == "__main__":
    main()
