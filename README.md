# EDAV_Soc

Exploratory data analysis and visualization of soccer data.

## Data

All data comes from the SkillCorner API: 189 matches from the 2025 NWSL season (competition edition
1093) with broadcast tracking data (10 fps), dynamic events, and phases of play.

Credentials: copy `.env.example` to `.env` and fill in the username and password. `.env` is
git-ignored and must never be committed.

Data isn't committed to this repo. `src/skillcorner_api.py` downloads files on first use and caches
them in `data/skillcorner_api/` (git-ignored). Files are saved gzip-compressed (`.csv.gz`, `.jsonl.gz`,
`.json.gz`), which cuts tracking from about 86 MB to 8 MB per match, so the full season is about 1.6 GB.
Always load data through the `load_*` functions, which read both compressed files and ones downloaded
before compression was added.

```bash
pip3 install -r requirements.txt

python3 -m src.skillcorner_api                      # list matches
python3 -m src.skillcorner_api 2044623 --tracking   # one match, including tracking (~8 MB compressed)
python3 -m src.skillcorner_api --all                # every match without tracking
python3 -m src.skillcorner_api --compress-existing  # gzip files downloaded before compression
python3 eda.py                                      # exploratory analysis -> outputs/
python3 eda.py --cached-only                        # same, but only on matches already downloaded
```

### Partial vs. full download

The project proposal's exploratory analysis (and the files in `outputs/`) used a **partial
download**: 89 of the 189 matches, run with `python3 eda.py --cached-only`.

**For the full project, use the full download.** Run `python3 -m src.skillcorner_api --all` once to
fetch dynamic events for every match, then run analyses without `--cached-only`. It takes roughly 7
seconds per match and can be stopped and resumed, since already-downloaded files are skipped. Matches
SkillCorner doesn't serve (low tracking quality or not yet processed) are recorded with a
`.unavailable` file and skipped; delete those files to retry them. Server errors (HTTP 500) are
temporary, so rerun the command later to fill the gaps.

From Python (run from the repo root):

```python
from src import skillcorner_api as sc

matches = sc.load_matches()                  # match ids, dates, teams
events = sc.load_dynamic_events(2044623)     # one row per event
phases = sc.load_phases_of_play(2044623)
info = sc.load_match_info(2044623)           # lineups, pitch size, referees

tracking = sc.load_tracking(2044623)         # one row per frame, nested player/ball data
positions = sc.tracking_to_long(tracking)    # one row per (frame, player); ball has player_id = NA
```

Pitch coordinates are in meters with (0, 0) at the center of the pitch. Column definitions are in
SkillCorner's [Dynamic Events CSV specification](https://26560301.fs1.hubspotusercontent-eu1.net/hubfs/26560301/Guides/Dynamic%20Events/20250216%20-%20Dynamic%20Events%20CSV%20Specifications.pdf).
