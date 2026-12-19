# Press model: matching vs min-cost flow

Baseline for "Pressing as a Matching Problem", following Dr. D's suggestion to move from 1-to-1 bipartite
matching to min-cost flow so that two defenders can press the same player (double teams).

## Run it

```bash
pip install -r requirements.txt                   # adds ortools and scikit-learn
python3 press_model.py run                        # NWSL zip in data/ -> data/press_model/*.csv.gz (~2-5 min)
python3 press_model.py report                     # tables + figures -> outputs/press_model/
```

`report` writes `outputs/press_model/slide_numbers.csv`: every number on the slides, labelled by slide, so a new
run (NWSL) can be copied into the deck. The graph behind each takeaway:

| Slide | Graph | Table |
| --- | --- | --- |
| Takeaway 1 | `example_frame.png` (one frame, three models; `src/press_plot.py`) | `summary.csv` (45% of chains with 2+ defenders on one attacker) |
| Takeaway 2 | bars: share of passing options passed to, by model agreement | `disagreement_flow_shadow.csv` |
| Takeaway 3 | ridgeline: change in press success under 3 what-ifs, 200 Monte Carlo draws | `simulation_summary.csv`, `simulation_draws.csv` (also `simulation_whatifs.png`); the 49% vs 26% in its subtitle is `risk_quartiles.csv` |

## What-if presses (Monte Carlo)

```bash
python3 press_model.py simulate              # after `run`; 200 draws, about 25 min on 4 cores (--workers 16 on a bigger CPU)
python3 press_model.py simulate --reuse-draws  # redo the tables and figure from saved draws
```

`src/press_sim.py` replays every pressing chain (every 3rd frame) under four what-ifs and re-solves the flow with
double teams and cover shadows: as it happened; the 2nd presser stays home (back where they were 1 s earlier, standing
still); an extra defender joins a lone press; every defender 1 m/s faster. Each draw adds 0.2-0.8 m of position
noise, draws top speed (6.5-7.5 m/s), reaction (0.35-0.65 s) and control time (0.5-0.9 s), resamples matches, fits
success ~ risk + context on the real presses and predicts each what-if. No GPU: it's many tiny CPU solves.

First results (A-League, 200 draws), change in press success vs what happened: defenders 1 m/s faster +3.7 points
(90% of draws: +2.5 to +4.9); extra defender joins a lone press -1.8 (-3.2 to -0.5); 2nd presser stays home +0.4
(-0.1 to +1.0). The success model is calibrated out of sample (25% predicted vs 24% actual in the lowest fifth,
52% vs 52% in the highest). These are model estimates, not experiments.

No GPU is used: each frame is a graph with about 5-8 players a side, which OR-Tools solves in well under a
millisecond. `run` uses 4 processes; change with `--workers`.

To use SkillCorner's public A-League data instead (what the first results below come from):

```bash
git clone https://github.com/SkillCorner/opendata ../opendata && (cd ../opendata && git lfs pull)
python3 scripts/build_opendata_zip.py ../opendata
EDAV_SOC_DATA_ZIP=data/skillcorner_opendata.zip python3 press_model.py run --competition-edition 870
python3 press_model.py report
```

Every model setting is a flag on `run` (see `python3 press_model.py run -h`), for example
`--control-time 1.0`, `--free-rule tau --tau 1.5`, `--press-radius 3`.

## Files

| File | What it does |
| --- | --- |
| `src/press_flow.py` | Time to intercept, the "free" rule, pressing detection, cover shadows, and the flow network for every model |
| `src/press_tracking.py` | Streams only the tracking frames a run needs and adds smoothed velocities |
| `src/press_episodes.py` | Pressing chains -> per-frame graphs -> per-frame, per-option and per-presser tables |
| `src/press_report.py` | Validation tables and charts |
| `src/press_plot.py` | Pitch picture of one frame under several models, and the network diagram |
| `press_model.py` | Command line: `run` and `report` |
| `scripts/build_opendata_zip.py` | Packs SkillCorner's open data into our zip layout |

`src/skillcorner_data.py` changed in one line: the env var `EDAV_SOC_DATA_ZIP` can point it at another zip.

## The models

Every model is the same min-cost flow network per frame: source -> defender (supply 1) -> attacker (cost = time
to intercept, only if they can arrive in time) -> sink (reward for covering, x (1 + danger)), plus a
"stay in shape" node at cost 0.

| Model | What changes |
| --- | --- |
| `matching` | Every capacity 1. This is the proposal's bipartite matching. |
| `jump` | Matching, with the closest presser forced onto the carrier (the proposal's jump check). |
| `flow` | Every defender who is pressing is forced onto the carrier, which can take 2+ (double team). |
| `flow_shadow` | `flow`, plus each presser gets a second unit that can only cover an attacker standing behind them in the carrier's passing line (cover shadow, within 15 degrees). |
| `flow_sc` | `flow`, with SkillCorner's own on-ball engagements as the pressers instead of our tracking rule. |

- **Time to intercept:** both players keep their velocity for 0.5 s, then the defender runs straight at 7 m/s.
- **Free:** no assigned defender arrives before a pass would: distance from the ball / 15 m/s + 0.7 s control time.
- **Pressing:** within 4 m of the carrier, or closing at 2+ m/s from within 8 m (best F1 against SkillCorner's
  engagements on the A-League data: precision 0.52, recall 0.80).
- **Danger:** 1 within 6 m of goal, halving every 24 m. A placeholder for expected threat.
- **Episodes:** SkillCorner pressing chains, from 1 s before the first engagement to 2 s after the last.

## First results (A-League 2024/25, 20 matches, 1,567 pressing chains)

- 45% of chains have two defenders engaging the same attacker at once (SkillCorner's flag), so double teams
  are common.
- Predicting whether a chain ends in a regain or disruption (logistic regression, cross-validated by match):
  context alone 0.54 AUC; context + coverage/risk 0.61-0.62 for every model. The models are within 0.01 of
  each other across six settings, so none wins on this.
- The models agree on 95% of passing options. Where they disagree, attackers that matching calls free but the
  flow puts in a presser's cover shadow get the pass 23% of the time, like covered attackers (27%) and half
  as often as attackers free in both (44%). Attackers freed only by a double team are not passed to more
  often (23%), though passes to them are completed a bit more (91% vs 88%).
- Pass by pass, the nearest defender's arrival time predicts SkillCorner's pass difficulty and reception
  slightly better (AUC 0.81) than any assignment (0.77-0.79).
- Our pressing rule flags 2+ pressers in 18% of press frames; SkillCorner shows 7%. Tuning it on the NWSL data
  is the first thing to try.
