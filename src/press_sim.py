"""What-if presses with Monte Carlo ranges.

We replay every real pressing chain under a few changes to what the defenders do, re-solve the
min-cost flow (double teams + cover shadows) in every frame, and turn each chain's risk into a chance
that the press works, with a logistic regression fitted on the real chains. Each run of the whole
dataset is one Monte Carlo draw: it adds tracking noise, draws the model's settings from a range, and
resamples matches, so the spread across draws shows how sure we can be.

What-ifs (``SCENARIOS``):
- ``observed``   the press as it happened.
- ``stay_home``  in a double team, every presser but the closest stays where they were 1 s earlier and
                 holds still, free to cover someone else.
- ``extra``      when one defender presses alone, the next-closest defender joins the press.
- ``faster``     every defender is 1 m/s faster (8 instead of 7).

Only risk changes between what-ifs, so the success model compares like with like: same chains, same
context (players near the ball, pitch third), same draw of noise and settings.
"""

import pickle
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src import press_episodes as pe
from src import press_flow as pf
from src import press_tracking as pt
from src import skillcorner_data as sc

SCENARIOS = ("observed", "stay_home", "extra", "faster")
LABELS = {"observed": "As it happened", "stay_home": "2nd presser stays home",
          "extra": "Extra defender joins a lone press", "faster": "Defenders 1 m/s faster"}
BACK = 10        # frames: where a defender was 1 s earlier
STRIDE = 3       # use every 3rd frame (about 3 a second) to keep 200 draws quick


def prepare_match(match_id: int, params: pf.Params = pf.Params()) -> pd.DataFrame | list:
    """Freeze who is in each frame's graph, with positions, velocities and positions 1 s earlier."""
    events = sc.load_dynamic_events(match_id)
    info = sc.load_match_info(match_id)
    team_of, goalkeepers, goal_x = pe.team_setup(info)
    chains = pe.chain_table(events)
    wanted = {}
    for r in chains.itertuples():
        for f in range(int(r.first_frame), int(r.last_frame) + pe.POST + 1, STRIDE):
            wanted[f] = r
    frames = pt.load_frames(match_id, set(wanted) | {f - BACK for f in wanted})
    out = []
    for f, ch in sorted(wanted.items()):
        fr = frames.get(f)
        if fr is None or np.isnan(fr.ball).any():
            continue
        g = pe.build_graph(fr, team_of, goalkeepers, goal_x, ch.defending_team, params)
        if g is None:
            continue
        back = frames.get(f - BACK)
        pos_back = dict(zip(back.ids, back.xy)) if back is not None and back.period == fr.period else {}
        d_back = np.array([pos_back.get(i, fr.xy[k]) for k, i in zip(g.dfn, fr.ids[g.dfn])])
        out.append(dict(match_id=match_id, chain=int(ch.chain), frame=f, d_xy=fr.xy[g.dfn], d_v=g.v[g.dfn],
                        d_back=d_back, a_xy=fr.xy[g.att], a_v=g.v[g.att], carrier=g.carrier,
                        ball=fr.ball.copy(), goal_x=g.goal_x))
    return out


def frame_risk(rec: dict, scenario: str, p: pf.Params, rng: np.random.Generator, noise: float) -> float:
    """Danger of the free attackers in one frame under one what-if (flow with double teams + shadows)."""
    d_xy = rec["d_xy"] + rng.normal(0, noise, rec["d_xy"].shape)
    a_xy = rec["a_xy"] + rng.normal(0, noise, rec["a_xy"].shape)
    d_v, a_v, carrier = rec["d_v"].copy(), rec["a_v"], rec["carrier"]
    pressing = pf.pressing_defenders(d_xy, d_v, a_xy[carrier], a_v[carrier], p)
    tti = pf.time_to_intercept(d_xy, d_v, a_xy, a_v, p)
    if scenario == "stay_home" and pressing.sum() >= 2:
        keep = np.flatnonzero(pressing)[np.argmin(tti[pressing, carrier])]
        home = pressing.copy()
        home[keep] = False
        d_xy[home] = rec["d_back"][home]
        d_v[home] = 0.0
        pressing[home] = False
        tti = pf.time_to_intercept(d_xy, d_v, a_xy, a_v, p)
    elif scenario == "extra" and pressing.sum() == 1 and (~pressing).any():
        others = np.flatnonzero(~pressing)
        pressing[others[np.argmin(tti[others, carrier])]] = True
    elif scenario == "faster":
        tti = pf.time_to_intercept(d_xy, d_v, a_xy, a_v, replace(p, v_max=p.v_max + 1.0))
    w = pf.danger(a_xy, rec["goal_x"])
    limit = pf.time_limit(a_xy, rec["ball"], carrier, p)
    shadow = pf.shadowed(d_xy, a_xy, carrier, pressing, p)
    sol = pf.solve(tti, w, carrier, pressing, "flow_shadow", p, limit, shadow)
    free = ~sol.covered
    free[carrier] = False
    return float(w[free].sum())


def draw_settings(rng: np.random.Generator) -> tuple[pf.Params, float]:
    """One Monte Carlo draw of the model's uncertain settings and of tracking noise (meters)."""
    p = pf.Params(v_max=rng.uniform(6.5, 7.5), t_react=rng.uniform(0.35, 0.65),
                  control_time=rng.uniform(0.5, 0.9))
    return p, rng.uniform(0.2, 0.8)


def run_draw(records: list[dict], seed: int, scenarios=SCENARIOS) -> pd.DataFrame:
    """Chain-level mean risk for every what-if, for one draw of settings and noise."""
    rng = np.random.default_rng(seed)
    p, noise = draw_settings(rng)
    rows = []
    for rec in records:
        # the same noise for every what-if in a frame, so differences come from the what-if alone
        state = rng.bit_generator.state
        for s in scenarios:
            rng.bit_generator.state = state
            rows.append((rec["match_id"], rec["chain"], s, frame_risk(rec, s, p, rng, noise)))
    df = pd.DataFrame(rows, columns=["match_id", "chain", "scenario", "risk"])
    out = df.groupby(["match_id", "chain", "scenario"]).risk.mean().unstack().reset_index()
    out["seed"], out["v_max"], out["t_react"], out["control_time"], out["noise"] = (
        seed, p.v_max, p.t_react, p.control_time, noise)
    return out


def success_by_scenario(draw: pd.DataFrame, chains: pd.DataFrame, seed: int, scenarios=SCENARIOS) -> dict:
    """Resample matches, fit success ~ risk + context on the observed press, predict every what-if."""
    rng = np.random.default_rng(10_000 + seed)
    d = draw.merge(chains, on=["match_id", "chain"])
    matches = d.match_id.unique()
    pick = rng.choice(matches, len(matches), replace=True)
    d = pd.concat([d[d.match_id == m] for m in pick], ignore_index=True)

    ctx = ["n_att", "n_def", "third_att", "third_mid"]
    X_obs = d[["observed"] + ctx].to_numpy(float)
    mu, sd = X_obs.mean(0), X_obs.std(0) + 1e-9
    model = LogisticRegression(max_iter=2000).fit((X_obs - mu) / sd, d.defense_won)
    out = {"seed": seed, "actual": d.defense_won.mean()}
    p_obs = model.predict_proba((X_obs - mu) / sd)[:, 1]
    for s in scenarios:
        X = d[[s] + ctx].to_numpy(float)
        p_s = model.predict_proba((X - mu) / sd)[:, 1]
        out[s] = p_s.mean()
        out[f"risk_{s}"] = d[s].mean()
        # the chains this what-if actually touches (e.g. only presses with a double team for stay_home)
        hit = np.abs(d[s] - d["observed"]).to_numpy() > 1e-9
        out[f"affected_{s}"] = hit.mean()
        out[f"change_affected_{s}"] = (p_s[hit] - p_obs[hit]).mean() if hit.any() else np.nan
    out["risk_coef"] = model.coef_[0][0] / sd[0]
    for k in ("v_max", "t_react", "control_time", "noise"):
        out[k] = draw[k].iloc[0]
    return out


def chain_context(run_dir: Path) -> pd.DataFrame:
    """Chain outcome and context (players near the ball, pitch third) from a press_model run."""
    chains = pd.read_csv(run_dir / "chains.csv.gz")
    frames = pd.read_csv(run_dir / "frames.csv.gz")
    live = frames[(frames.t >= 0) & (frames.model == "matching")]
    ctx = live.groupby(["match_id", "chain"]).agg(n_att=("n_att", "mean"), n_def=("n_def", "mean")).reset_index()
    c = chains[["match_id", "chain", "defense_won", "third"]].merge(ctx, on=["match_id", "chain"])
    c["third_att"] = (c.third == "attacking_third").astype(int)
    c["third_mid"] = (c.third == "middle_third").astype(int)
    return c


def save_prep(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(records, fh)


def load_prep(path: Path) -> list[dict]:
    # Only ever reads files this module wrote itself (data/press_sim/prep_*.pkl).
    with open(path, "rb") as fh:
        return pickle.load(fh)
