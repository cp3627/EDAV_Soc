"""Download the 2025 NWSL data from the SkillCorner API and pack it into the zip that src/skillcorner_data.py reads.

Only needed if you don't have the shared zip, or to add matches to it. Needs a SkillCorner login: copy
.env.example to .env (git-ignored) and fill in
    SKILLCORNER_USERNAME=...
    SKILLCORNER_PASSWORD=...

Usage from the repo root:
    python3 -m src.skillcorner_download                          # list competitions and matches
    python3 -m src.skillcorner_download 2044623 --tracking       # one match, including tracking
    python3 -m src.skillcorner_download --all --tracking         # every match: about 2.5 hours, 1.5 GB
    python3 -m src.skillcorner_download --all --retry-unavailable  # ask again for files SkillCorner refused

Files already in the zip are skipped. New files are saved gzip-compressed in the staging folder
data/skillcorner_api/, then added to data/EDAV_Soc_skillcorner_data.zip at the end of the run and deleted
from the staging folder. If a run stops early, the next run adds what was already downloaded.
"""

import argparse
import gzip
import json
import os
import shutil
import zipfile
from functools import cache
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from fitrequest.errors import HTTPStatusError
from skillcorner.client import SkillcornerClient

from src import skillcorner_data as sd

STAGING_DIR = sd.DATA_DIR / "skillcorner_api"
GZIP_LEVEL = 6  # level 9 is ~6x slower for ~10% smaller files


class MissingCredentials(Exception):
    """There is no SkillCorner login in .env."""


@cache
def client() -> SkillcornerClient:
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    try:
        username, password = os.environ["SKILLCORNER_USERNAME"], os.environ["SKILLCORNER_PASSWORD"]
    except KeyError as err:
        raise MissingCredentials(
            f"{err.args[0]} is not set. Copy .env.example to .env and fill in your SkillCorner login."
        ) from None
    # The client reads env vars at import time, before .env is loaded, so pass them explicitly.
    return SkillcornerClient(username=username, password=password)


def _zip_contents() -> set[str]:
    """Paths in the zip, without the skillcorner_api/ prefix."""
    if not sd.ZIP_PATH.exists():
        return set()
    with zipfile.ZipFile(sd.ZIP_PATH) as z:
        return {n.removeprefix(sd.ZIP_PREFIX) for n in z.namelist()}


def _read_file(name: str, zipped: set[str]) -> bytes:
    """A file from the staging folder, or from the zip if it isn't staged."""
    staged = STAGING_DIR / name
    if staged.exists():
        return staged.read_bytes()
    with zipfile.ZipFile(sd.ZIP_PATH) as z:
        return z.read(sd.ZIP_PREFIX + name)


def _fetch(rel_path: str, download, zipped: set[str], retry_unavailable: bool = False) -> None:
    """Download <rel_path> into the staging folder as <rel_path>.gz, unless the zip or staging folder has it.

    download(f) writes the file's bytes to an open gzip file. A 400/404 response (SkillCorner won't serve
    the file) is recorded in <rel_path>.unavailable, so later runs don't ask again.
    """
    gz, marker = f"{rel_path}.gz", f"{rel_path}.unavailable"
    if gz in zipped or (STAGING_DIR / gz).exists():
        return
    if not retry_unavailable and (marker in zipped or (STAGING_DIR / marker).exists()):
        raise sd.DataUnavailable(_read_file(marker, zipped).decode())
    dest = STAGING_DIR / gz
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
        text = f"{rel_path}: {err.content.decode(errors='replace')}"
        (STAGING_DIR / marker).write_text(text)
        raise sd.DataUnavailable(text) from err
    tmp.rename(dest)
    (STAGING_DIR / marker).unlink(missing_ok=True)


def _json_bytes(obj) -> bytes:
    return json.dumps(obj).encode()


def _download_tracking(match_id: int, f) -> None:
    for frame in client().get_match_tracking_data(match_id=match_id, params={"data_version": 3}):
        f.write(_json_bytes(frame) + b"\n")


def download_matches_list(competition_edition: int, zipped: set[str]) -> pd.DataFrame:
    rel_path = f"matches_{competition_edition}.json"
    _fetch(rel_path, lambda f: f.write(_json_bytes(
        client().get_matches(params={"competition_edition": competition_edition, "user": "true"})
    )), zipped)
    matches = pd.json_normalize(json.loads(gzip.decompress(_read_file(f"{rel_path}.gz", zipped))), sep="_")
    return matches.sort_values("date_time").reset_index(drop=True)


def download_match(match_id: int, zipped: set[str], tracking: bool = False, retry_unavailable: bool = False) -> None:
    """Match info, dynamic events, phases of play and optionally tracking. Stops at the first refused file."""
    def fetch(suffix, download):
        _fetch(sd.match_path(match_id, suffix), download, zipped, retry_unavailable)

    fetch("match.json", lambda f: f.write(_json_bytes(client().get_match(match_id=match_id))))
    fetch("dynamic_events.csv", lambda f: f.write(client().get_dynamic_events(match_id=match_id)))
    fetch("phases_of_play.csv", lambda f: f.write(client().get_dynamic_events_phases_of_play(match_id=match_id)))
    if tracking:
        fetch("tracking_extrapolated.jsonl", lambda f: _download_tracking(match_id, f))


def pack() -> None:
    """Add the staged files to the zip, then delete them from the staging folder.

    Writes a new zip next to the old one, checks every file in it, and only then replaces the old zip.
    Files are stored without further compression, since they are already gzip-compressed.
    """
    staged = sorted(p for p in STAGING_DIR.rglob("*") if p.is_file() and p.suffix in (".gz", ".unavailable"))
    if not staged:
        return
    new = {p.relative_to(STAGING_DIR).as_posix(): p for p in staged}
    # A newly downloaded file replaces the old .unavailable marker for it.
    replaced = set(new) | {name.removesuffix(".gz") + ".unavailable" for name in new}
    sd.ZIP_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = sd.ZIP_PATH.with_name(sd.ZIP_PATH.name + ".part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as out:
        if sd.ZIP_PATH.exists():
            with zipfile.ZipFile(sd.ZIP_PATH) as old:
                for info in old.infolist():
                    if info.is_dir() or info.filename.removeprefix(sd.ZIP_PREFIX) in replaced:
                        continue
                    with old.open(info) as src, out.open(info, "w") as dst:
                        shutil.copyfileobj(src, dst, 1 << 20)
        for name, path in new.items():
            out.write(path, sd.ZIP_PREFIX + name)
    with zipfile.ZipFile(tmp) as check:
        if bad := check.testzip():
            tmp.unlink()
            raise RuntimeError(f"{bad} is corrupt in the new zip; the old zip and staged files are unchanged")
    tmp.replace(sd.ZIP_PATH)
    for path in staged:
        path.unlink()
    for folder in sorted(STAGING_DIR.rglob("*"), reverse=True):
        if folder.is_dir() and not any(folder.iterdir()):
            folder.rmdir()
    sd.reload()
    print(f"Added {len(new)} files to {sd.ZIP_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download SkillCorner data into the shared data zip.")
    parser.add_argument("match_ids", nargs="*", type=int, help="match ids to download")
    parser.add_argument("--all", action="store_true", help="download every match in the competition edition")
    parser.add_argument("--tracking", action="store_true", help="also download tracking (~8 MB per match, compressed)")
    parser.add_argument("--retry-unavailable", action="store_true",
                        help="ask SkillCorner again for files it refused before")
    parser.add_argument("--competition-edition", type=int, default=sd.DEFAULT_COMPETITION_EDITION)
    args = parser.parse_args()

    zipped = _zip_contents()
    try:
        editions = pd.json_normalize(client().get_competition_editions(params={"user": "true"}), sep="_")
        print("Competition editions available to this account:")
        print(editions[["id", "name"]].to_string(index=False))

        matches = download_matches_list(args.competition_edition, zipped)
        ids = matches["id"].tolist() if args.all else args.match_ids
        for i, match_id in enumerate(ids, 1):
            print(f"[{i}/{len(ids)}] match {match_id}")
            try:
                download_match(match_id, zipped, tracking=args.tracking, retry_unavailable=args.retry_unavailable)
            except sd.DataUnavailable as err:
                print(f"  skipped: {err}")
            except HTTPStatusError as err:
                print(f"  server error {err.status_code}, rerun later to retry")
    finally:
        pack()

    print(f"\n{len(matches)} matches in competition edition {args.competition_edition}; "
          f"{len(sd.available_match_ids(args.competition_edition))} have dynamic events in {sd.ZIP_PATH.name}.")


if __name__ == "__main__":
    main()
