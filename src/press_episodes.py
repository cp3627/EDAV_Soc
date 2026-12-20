"""Run the bipartite matching over every frame of every pressing chain in a match.

A pressing episode is one SkillCorner pressing chain (engagements with ``pressing_chain`` true, grouped by
``pressing_chain_index``). We analyze from 1 s before its first engagement to 2 s after its last.

Outputs for one match (pandas DataFrames):
- chains:   one row per chain with its outcome
- frames:   one row per (chain, frame) with free attackers, coverage and risk
- options:  one row per SkillCorner passing option: whether our matching calls that attacker free at the
            moment the option starts, next to SkillCorner's xpass_completion, targeted and received
"""

from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src import press_matching as pm
from src import press_tracking as pt
from src import skillcorner_data as sc

PRE, POST = 10, 20  # frames before the first / after the last engagement
MAX_SPEED = 12.0    # m/s; faster velocities are tracking glitches and get clipped


def chain_table(events: pd.DataFrame) -> pd.DataFrame:
    obe = events[(events.event_type == "on_ball_engagement") & (events.pressing_chain == True)]  # noqa: E712
    chains = obe.groupby("pressing_chain_index").agg(
        defending_team=("team_id", "first"),
        period=("period", "first"),
        first_frame=("frame_start", "min"),
        last_frame=("frame_end", "max"),
        n_engagements=("event_id", "size"),
        n_pressers=("player_id", "nunique"),
        end_type=("pressing_chain_end_type", "first"),
        third=("third_start", "first"),
    ).reset_index().rename(columns={"pressing_chain_index": "chain"})
    chains["chain"] = chains["chain"].astype(int)
    chains["defense_won"] = chains["end_type"].isin(["regain", "disruption"])
    return chains


def team_setup(info: dict):
    team_of, goalkeepers = {}, set()
    for p in info["players"]:
        team_of[p["id"]] = p["team_id"]
        if (p.get("player_role") or {}).get("acronym") == "GK":
            goalkeepers.add(p["id"])
    home = info["home_team"]["id"]
    half = info["pitch_length"] / 2

    def goal_x(attacking_team: int, period: int) -> float:
        """x of the goal that ``attacking_team`` attacks in ``period``."""
        home_side = info["home_team_side"][min(period, len(info["home_team_side"])) - 1]
        home_attacks_right = home_side == "left_to_right"
        attacks_right = home_attacks_right if attacking_team == home else not home_attacks_right
        return half if attacks_right else -half

    return team_of, goalkeepers, goal_x


def build_graph(fr, team_of, goalkeepers, goal_x, defending: int, params: pm.Params):
    """Everything one frame's matching needs, or None if the frame can't be used."""
    team = np.array([team_of.get(int(i), -1) for i in fr.ids])
    is_gk = np.array([int(i) in goalkeepers for i in fr.ids])
    attacking_team = next((t for t in set(team) if t not in (defending, -1)), None)
    if attacking_team is None:
        return None
    v = np.clip(fr.v, -MAX_SPEED, MAX_SPEED)
    dist_ball = np.linalg.norm(fr.xy - fr.ball, axis=1)
    att_all = np.flatnonzero(team == attacking_team)
    if not len(att_all):
        return None
    # carrier: SkillCorner's player in possession, else the attacker nearest the ball
    carrier_g = next((k for k in att_all if fr.ids[k] == fr.possession_id), None)
    if carrier_g is None:
        carrier_g = att_all[np.argmin(dist_ball[att_all])]
    att = att_all[(dist_ball[att_all] <= params.radius_att) | (att_all == carrier_g)]
    dfn = np.flatnonzero((team == defending) & ~is_gk & (dist_ball <= params.radius_def))
    if not len(dfn):
        return None
    carrier = int(np.flatnonzero(att == carrier_g)[0])
    gx = goal_x(attacking_team, fr.period)
    return SimpleNamespace(
        att=att, dfn=dfn, carrier=carrier, attacking_team=attacking_team,
        tti=pm.time_to_intercept(fr.xy[dfn], v[dfn], fr.xy[att], v[att], params),
        w=pm.danger(fr.xy[att], gx),
        limit=pm.time_limit(fr.xy[att], fr.ball, carrier, params),
    )


def run_match(match_id: int, params: pm.Params = pm.Params()):
    events = sc.load_dynamic_events(match_id)
    info = sc.load_match_info(match_id)
    team_of, goalkeepers, goal_x = team_setup(info)
    chains = chain_table(events)
    chains.insert(0, "match_id", match_id)
    names = {t["id"]: t["name"].removesuffix(", Women").replace(" Fc", " FC") for t in (info["home_team"], info["away_team"])}
    chains.insert(2, "defending_team_name", chains.defending_team.map(names))

    windows = {r.chain: range(int(r.first_frame) - PRE, int(r.last_frame) + POST + 1) for r in chains.itertuples()}
    frames = pt.load_frames(match_id, {f for w in windows.values() for f in w})

    pp = events[(events.event_type == "player_possession") & (events.end_type == "pass")]
    release_frames = set(pp.frame_end.dropna().astype(int))  # the carrier releases a pass

    # SkillCorner passing options by frame
    po = events[(events.event_type == "passing_option") & events.xpass_completion.notna()]
    options_at = defaultdict(list)
    for r in po.itertuples():
        options_at[int(r.frame_start)].append(r)

    frame_rows, option_rows = [], []
    for ch in chains.itertuples():
        for f in windows[ch.chain]:
            fr = frames.get(f)
            if fr is None or np.isnan(fr.ball).any():
                continue
            g = build_graph(fr, team_of, goalkeepers, goal_x, ch.defending_team, params)
            if g is None:
                continue
            sol = pm.solve(g.tti, g.w, g.limit, params)
            free = ~sol.covered
            free_off_ball = free.copy()
            free_off_ball[g.carrier] = False
            frame_rows.append(dict(
                match_id=match_id, chain=ch.chain, frame=f,
                t=(f - ch.first_frame) / pt.FPS, release=f in release_frames,
                n_att=len(g.att), n_def=len(g.dfn),
                n_free=int(free_off_ball.sum()),
                coverage=1 - free_off_ball.sum() / max(len(g.att) - 1, 1),
                risk=float(g.w[free_off_ball].sum()),
                carrier_covered=bool(sol.covered[g.carrier]),
                detected_share=float(fr.detected[np.r_[g.att, g.dfn]].mean()),
            ))
            pos = {int(fr.ids[k]): j for j, k in enumerate(g.att)}
            for o in options_at.get(f, []):
                j = pos.get(int(o.player_id))
                if j is None or j == g.carrier or o.team_id != g.attacking_team:
                    continue
                option_rows.append(dict(
                    match_id=match_id, chain=ch.chain, frame=f, player_id=int(o.player_id),
                    free=bool(free[j]), slack=float(max(sol.slack[j], -10.0)), danger=float(g.w[j]),
                    xpass_completion=float(o.xpass_completion),
                    difficult_pass_target=bool(o.difficult_pass_target),
                    targeted=bool(o.targeted), received=bool(o.received),
                ))

    return chains, pd.DataFrame(frame_rows), pd.DataFrame(option_rows)
