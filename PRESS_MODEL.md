# Press model: 1-to-1 bipartite matching

For every frame of every pressing chain, we match defenders near the ball to attackers they can reach in time.
An attacker no matched defender reaches is **free**. We then ask whether the free attackers predict whether
the press works.

Min-cost flow with double teams and cover shadows did no better than 1-to-1 matching on the A-League data:
chain-level AUC was within 0.01 across six settings. So we kept only the matching.

## Run it

```bash
pip install -r requirements.txt
python3 press_model.py run                        # NWSL zip in data/ -> data/press_model/*.csv.gz (~2 min)
python3 press_model.py report                     # tables + figures -> outputs/press_model/
```

`run` uses 4 processes; change this with `--workers`. Every model setting is a flag on `run` (see
`python3 press_model.py run -h`), for example `--tau 2.0`, or `--free-rule ball` to give attackers further from the ball more time.

To use SkillCorner's public A-League data instead:

```bash
git clone https://github.com/SkillCorner/opendata ../opendata && (cd ../opendata && git lfs pull)
python3 scripts/build_opendata_zip.py ../opendata
EDAV_SOC_DATA_ZIP=data/skillcorner_opendata.zip python3 press_model.py run --competition-edition 870
python3 press_model.py report
```

## Files

| File | What it does |
| --- | --- |
| `src/press_matching.py` | Time to intercept, the "free" rule, danger, and the matching solver |
| `src/press_tracking.py` | Streams only the tracking frames a run needs and adds smoothed velocities |
| `src/press_episodes.py` | Pressing chains -> per-frame graphs -> per-chain, per-frame and per-passing-option tables |
| `src/press_report.py` | Logistic regression, validation tables and the three figures |
| `press_model.py` | Command line: `run` and `report` |
| `scripts/build_opendata_zip.py` | Packs SkillCorner's open data into our zip layout |

## The model

Each frame is a flow network with every capacity 1, solved with OR-Tools' min-cost flow solver:

    source -> defender -> attacker -> sink        (defender -> attacker only if she arrives within 1.5 s)
                    \-> stay in shape (cost 0) -/

- **Coverage first:** covering an attacker earns a reward larger than any time to intercept, x (1 + danger).
  So the solver covers as many attackers as it can, dangerous ones first, and then minimizes total time to
  intercept. With capacity 1 this is a maximum bipartite matching (what Ford-Fulkerson finds), with the
  lowest cost among them.
- **Time to intercept:** both players keep their velocity for 0.5 s, then the defender runs straight at 7 m/s.
- **Free:** no matched defender reaches the attacker within 1.5 s (0.5 s reaction + 1 s running: roughly 7 m).
  The older rule, `--free-rule ball`, allows the time a pass would take instead (distance from the ball /
  15 m/s + 0.7 s control time); it gave nearly the same results.
- **Danger:** 1 within 6 m of the centre of the goal being attacked, halving every 24 m. A placeholder for
  expected threat.
- **Risk:** in each frame, the summed danger of the off-ball attackers left free.
- **Graph:** attackers within 25 m of the ball (plus the carrier) and outfield defenders within 30 m.
- **Episodes:** SkillCorner pressing chains, from 1 s before the first engagement to 2 s after the last.

## What counts as a successful press

We take success straight from SkillCorner; our model never decides it. Each pressing chain carries
SkillCorner's `pressing_chain_end_type` (`defense_won` in `src/press_episodes.py`):

| `pressing_chain_end_type` | SkillCorner's meaning | Our label | NWSL chains |
| --- | --- | --- | --- |
| `regain` | The pressing team wins the ball | Successful press | 3,714 (32%) |
| `disruption` | The attack's possession is broken up without a clean regain | Successful press | 859 (7%) |
| empty | The attacking team kept the ball without interruption | Unsuccessful press | 7,093 (61%) |

A forced backward pass alone does not count as success: if the attack keeps the ball, the press is
unsuccessful. Every figure states this definition in its caption.

## Figures (`outputs/press_model/`)

| Figure | Shows | Table |
| --- | --- | --- |
| `press_outcomes.png` | Bars: how presses end, and the share that are successful by number of free attackers when the pass is played | `outcome_by_free_attackers.csv` |
| `roc_curve.png` | ROC of a logistic regression predicting a successful press: context only, free attackers only, both | `logistic_regression_auc.csv`, `logistic_regression_coefficients.csv` |
| `risk_over_time.png` | Free attackers and risk through the press, for successful vs unsuccessful presses (95% CI) | — |
| `cleveland_teams.png` | Cleveland dot plots by pressing team: success rate (95% CI), and free attackers at the pass for successful vs unsuccessful presses | `teams.csv` |
| `cleveland_free_by_third.png` | Cleveland dot plot: success rate by free attackers at the pass, within the middle and attacking thirds | `free_attackers_by_third.csv` |

Also: `summary.csv`, `pass_level_validation.csv` (free vs covered passing options), `risk_quartiles.csv`.

## Results (NWSL 2025, 161 matches, 11,666 pressing chains)

- 39% of presses are successful: 32% end in a regain, 7% in a disruption.
- Fewer free attackers when the pass is played means more successful presses: 50% work with none free,
  48% with 1, 39% with 2, 33% with 3 or more.
- Logistic regression, 5-fold cross-validation grouped by match: context alone (attackers and defenders near
  the ball, pitch third) reaches 0.57 AUC. The free-attacker features alone reach 0.60, and both together 0.61.
- Unsuccessful presses leave more dangerous attackers free from before the first engagement, and the gap widens
  over the next 3 s.
- The drop holds within each third: 60% to 38% in the attacking third, 45% to 30% in the middle third.
- Gotham's presses are the most successful (45%, the only team clear of the league's 39%). For all 14 teams,
  successful presses had fewer attackers free when the pass was played.
- Passing options the matching calls free get the pass 39% of the time, against 28% for covered ones. Passes
  to them have a mean expected completion of 0.94 (0.80 for covered ones), and only 3% are SkillCorner
  "difficult pass targets" (21% for covered ones).
