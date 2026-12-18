"""Pack SkillCorner's public open data (A-League 2024/25, 10 matches) into a zip with the same layout as
data/EDAV_Soc_skillcorner_data.zip, so every loader in src/skillcorner_data.py works on it unchanged.

Use it to test the pressing model without the NWSL zip, or to compare leagues.

    git clone https://github.com/SkillCorner/opendata   # tracking files are Git LFS: `git lfs pull` too
    python3 scripts/build_opendata_zip.py path/to/opendata
    EDAV_SOC_DATA_ZIP=data/skillcorner_opendata.zip python3 press_model.py --competition-edition 870

Tracking files can also be taken already gzipped from another folder (--tracking-dir) when the clone has
only LFS pointer stubs.
"""

import argparse
import gzip
import json
import zipfile
from pathlib import Path

PREFIX = "skillcorner_api/"
OUT = Path(__file__).resolve().parent.parent / "data" / "skillcorner_opendata.zip"


def add(zf: zipfile.ZipFile, name: str, data: bytes) -> None:
    zf.writestr(PREFIX + name + ".gz", gzip.compress(data, compresslevel=6), compress_type=zipfile.ZIP_STORED)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("opendata", type=Path, help="root of a clone of github.com/SkillCorner/opendata")
    parser.add_argument("--tracking-dir", type=Path,
                        help="folder holding <id>_tracking_extrapolated.jsonl[.gz] if the clone has LFS stubs")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    data = args.opendata / "data"
    matches = json.loads((data / "matches.json").read_text())
    edition = matches[0]["competition_edition_id"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.out, "w") as zf:
        add(zf, f"matches_{edition}.json", json.dumps(matches).encode())
        for m in matches:
            mid = m["id"]
            folder = data / "matches" / str(mid)
            for suffix in ["match.json", "dynamic_events.csv", "phases_of_play.csv"]:
                add(zf, f"matches/{mid}/{mid}_{suffix}", (folder / f"{mid}_{suffix}").read_bytes())
            name = f"{mid}_tracking_extrapolated.jsonl"
            src = folder / name
            if args.tracking_dir is not None:
                src = next((p for p in [args.tracking_dir / name, args.tracking_dir / (name + ".gz")] if p.exists()), src)
            if src.suffix == ".gz":  # already gzipped: store as is
                zf.write(src, PREFIX + f"matches/{mid}/{name}.gz", compress_type=zipfile.ZIP_STORED)
            elif src.stat().st_size < 1000:
                raise SystemExit(f"{src} is a Git LFS pointer: run `git lfs pull` or pass --tracking-dir")
            else:
                add(zf, f"matches/{mid}/{name}", src.read_bytes())
            print(f"added {mid}")
    print(f"wrote {args.out} (competition edition {edition})")


if __name__ == "__main__":
    main()
