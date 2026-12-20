# Press model: 1-to-1 bipartite matching

For every frame of every pressing chain, we match defenders near the ball to attackers they can reach within
1.5 s. An attacker no defender is matched to is **free**. We then ask whether the free attackers predict
whether the press is successful.

Min-cost flow with double teams and cover shadows did no better than 1-to-1 matching on SkillCorner's
A-League data (chain-level AUC within 0.01 across six settings), so we kept only the matching.

## Run it

```bash
pip install -r requirements.txt
python3 press_model.py run                        # NWSL zip in data/ -> data/press_model/*.csv.gz (~2 min)
python3 press_model.py report                     # tables + the three figures -> outputs/press_model/
```

`run` uses 4 processes; change this with `--workers`. Every model setting is a flag on `run` (see
`python3 press_model.py run -h`), for example `--tau 2.0` or `--radius-att 30`.

## Files

| File | What it does |
| --- | --- |
| `src/press_matching.py` | Time to intercept, danger, and the matching solver |
| `src/press_tracking.py` | Streams only the tracking frames a run needs and adds smoothed velocities |
| `src/press_episodes.py` | Pressing chains -> per-frame graphs -> per-chain and per-frame tables |
| `src/press_report.py` | Logistic regression, tables and the three figures |
| `press_model.py` | Command line: `run` and `report` |

## The model

Each frame is a flow network with every capacity 1, solved with OR-Tools' min-cost flow solver:

    source -> defender -> attacker -> sink        (defender -> attacker only if she arrives within 1.5 s)
                    \-> stay in shape (cost 0) -/

- **Graph:** attackers within 25 m of the ball (plus the carrier) and outfield defenders within 30 m.
- **Edges:** a defender can be matched to an attacker if she reaches them within 1.5 s: both keep their
  velocity for a 0.5 s reaction, then the defender runs straight at 7 m/s. That is roughly 7 m.
- **Coverage first:** covering an attacker earns a reward larger than any time to intercept, x (1 + danger).
  So the solver covers as many attackers as it can, dangerous ones first, and then minimizes total time to
  intercept. With capacity 1 this is a maximum bipartite matching (what Ford-Fulkerson finds), with the
  lowest cost among them.
- **Free:** no defender matched to the attacker.
- **Danger:** 1 within 6 m of the centre of the goal being attacked, halving every 24 m.
- **Risk:** in each frame, the summed danger of the off-ball attackers left free.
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
| `success_by_free_attackers.png` | Bars: successful vs unsuccessful presses by free attackers when the pass is played | `outcome_by_free_attackers.csv` |
| `cleveland_teams.png` | Cleveland dot plots by pressing team: success rate (95% CI), and free attackers at the pass for successful vs unsuccessful presses | `teams.csv` |
| `roc_curve.png` | ROC of a logistic regression predicting a successful press: context only, free attackers only, both | `logistic_regression_auc.csv` |

`summary.csv` has the totals (matches, chains, success rate, free attackers per frame).

## Results (NWSL 2025, 161 matches, 11,666 pressing chains)

- 39% of presses are successful: 32% end in a regain, 7% in a disruption. About 2.0 near-ball attackers
  are free per frame.
- Fewer free attackers when the pass is played means more successful presses: 50% with none free,
  48% with 1, 39% with 2, 33% with 3 or more.
- Gotham's presses are the most successful (45%, the only team clear of the league's 39%). For all 14 teams,
  successful presses had fewer attackers free when the pass was played.
- Logistic regression, 5-fold cross-validation grouped by match: context alone (attackers and defenders near
  the ball, pitch third) reaches 0.57 AUC. The free-attacker features alone reach 0.60, and both together 0.61.
