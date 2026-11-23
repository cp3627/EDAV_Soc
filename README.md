# EDAV_Soc

Exploratory data analysis and visualization of soccer data.

## Data

We use [SkillCorner Open Data](https://github.com/SkillCorner/opendata): 20 matches from the 2024/25
Australian A-League with broadcast tracking data (10 fps), dynamic events, phases of play, and
season-level player aggregates (physical, off-ball runs, passing).

Data isn't committed to this repo. `src/opendata.py` downloads files on first use and caches them in
`data/opendata/` (git-ignored).

```bash
pip3 install -r requirements.txt

python3 -m src.opendata                      # match list + season aggregates
python3 -m src.opendata 1886347 --tracking   # one match, including tracking (~90 MB)
python3 -m src.opendata --all                # every match without tracking
```

From Python (run from the repo root):

```python
from src import opendata as od

matches = od.load_matches()                  # match ids, dates, teams
events = od.load_dynamic_events(1886347)     # one row per event
phases = od.load_phases_of_play(1886347)
info = od.load_match_info(1886347)           # lineups, pitch size, referees
physical = od.load_aggregates("physical")    # also "obr", "passing"

tracking = od.load_tracking(1886347)         # one row per frame, nested player/ball data
positions = od.tracking_to_long(tracking)    # one row per (frame, player); ball has player_id = NA
```

### SkillCorner API (NWSL 2025)

`src/skillcorner_api.py` has the same functions as `src/opendata.py` but pulls from the SkillCorner API
(189 matches from the 2025 NWSL season). Copy `.env.example` to `.env` and fill in the credentials;
`.env` is git-ignored and must never be committed. Data is cached in `data/skillcorner_api/`.

```bash
python3 -m src.skillcorner_api                      # list matches
python3 -m src.skillcorner_api 2044623 --tracking   # one match, including tracking
```

```python
from src import skillcorner_api as sc   # drop-in replacement for `from src import opendata as od`
events = sc.load_dynamic_events(2044623)
```

Pitch coordinates are in meters with (0, 0) at the center of the pitch. See the
[upstream README](https://github.com/SkillCorner/opendata#documentation) for column definitions.
Please credit SkillCorner when using this data.
