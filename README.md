# EDAV_Soc

Exploratory data analysis and visualization of soccer data.

## Data

All data comes from the SkillCorner API: 189 matches from the 2025 NWSL season (competition edition
1093) with broadcast tracking data (10 fps), dynamic events, and phases of play.

### Getting the data

Data isn't committed to this repo. Everything is in one zip file, `EDAV_Soc_skillcorner_data.zip`
(about 1.4 GB), shared outside GitHub.

1. Download the zip and put it at `data/EDAV_Soc_skillcorner_data.zip`. Create the `data/` folder if it
   doesn't exist (it is git-ignored).
2. Don't unzip it. The code reads straight from the zip, and needs no SkillCorner login.

```bash
pip3 install -r requirements.txt
python3 press_model.py run          # matching on every pressing chain -> data/press_model/
python3 press_model.py report       # tables and figures -> outputs/press_model/
```

See `PRESS_MODEL.md` for the model and the figures.

From Python (run from the repo root):

```python
from src import skillcorner_data as sc

matches = sc.load_matches()                  # match ids, dates, teams
events = sc.load_dynamic_events(2044623)     # one row per event
phases = sc.load_phases_of_play(2044623)
info = sc.load_match_info(2044623)           # lineups, pitch size, referees

tracking = sc.load_tracking(2044623)         # one row per frame, nested player/ball data
positions = sc.tracking_to_long(tracking)    # one row per (frame, player); ball has player_id = NA
```

The zip has 161 matches with dynamic events, phases of play and tracking. SkillCorner refused 26 matches
(tracking below their quality standard, or not processed yet): loading them raises `sc.DataUnavailable`.
Two more (2021484 and 2031148) failed with server errors and raise `sc.DataMissing`.

### Building the zip from the SkillCorner API

Only needed without the shared zip, or to add matches to it. Copy `.env.example` to `.env` and fill in
your SkillCorner username and password. `.env` is git-ignored and must never be committed.

```bash
python3 -m src.skillcorner_download                           # list competitions and matches
python3 -m src.skillcorner_download 2044623 --tracking        # one match, including tracking
python3 -m src.skillcorner_download --all --tracking          # every match: about 2.5 hours
python3 -m src.skillcorner_download --all --retry-unavailable # ask again for matches SkillCorner refused
```

`src/skillcorner_download.py` is the only code that talks to the API. It skips files already in the zip,
saves new ones gzip-compressed (tracking shrinks from about 86 MB to 8 MB per match), and adds them to
`data/EDAV_Soc_skillcorner_data.zip` at the end of the run. It can be stopped and rerun: files finished
before a stop wait in `data/skillcorner_api/` and are added by the next run. Server errors (HTTP 500)
are temporary, so rerun later to fill the gaps.

Pitch coordinates are in meters with (0, 0) at the center of the pitch. Column definitions are in
SkillCorner's [Dynamic Events CSV specification](https://26560301.fs1.hubspotusercontent-eu1.net/hubfs/26560301/Guides/Dynamic%20Events/20250216%20-%20Dynamic%20Events%20CSV%20Specifications.pdf).
