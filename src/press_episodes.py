"""Run the flow models over every frame of every pressing chain in a match.

A pressing episode is one SkillCorner pressing chain (engagements with ``pressing_chain`` true, grouped by
``pressing_chain_index``). We analyze from 1 s before its first engagement to 2 s after its last.

Outputs for one match (pandas DataFrames):
- frames:   one row per (chain, frame, model) with coverage, free attackers, risk and double teams
- options:  one row per (SkillCorner passing option, model): our cover time for that attacker at the moment
            the option starts, next to SkillCorner's xpass_completion and difficult_pass_target
- pressers: one row per (frame, defender near the carrier): our "pressing" call next to whether SkillCorner
            had an on-ball engagement by that defender at that frame
- chains:   one row per chain with its outcome
"""

from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src import press_flow as pf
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
        any_simultaneous=("simultaneous_defensive_engagement_same_target", "max"),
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


def build_graph(fr, team_of, goalkeepers, goal_x, defending: int, params: pf.Params):
    """Everything one frame's flow models need, or None if the frame can't be used."""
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
    tti = pf.time_to_intercept(fr.xy[dfn], v[dfn], fr.xy[att], v[att], params)
    pressing = pf.pressing_defenders(fr.xy[dfn], v[dfn], fr.xy[carrier_g], v[carrier_g], params)
    return SimpleNamespace(
        v=v, att=att, dfn=dfn, carrier=carrier, carrier_g=carrier_g, attacking_team=attacking_team,
        goal_x=goal_x(attacking_team, fr.period), tti=tti, pressing=pressing,
        w=pf.danger(fr.xy[att], goal_x(attacking_team, fr.period)),
        limit=pf.time_limit(fr.xy[att], fr.ball, carrier, params),
        shadow=pf.shadowed(fr.xy[dfn], fr.xy[att], carrier, pressing, params),
    )


def run_match(match_id: int, params: pf.Params = pf.Params(), models=pf.MODELS + ("flow_sc",)):
    events = sc.load_dynamic_events(match_id)
    info = sc.load_match_info(match_id)
    team_of, goalkeepers, goal_x = team_setup(info)
    chains = chain_table(events)
    chains.insert(0, "match_id", match_id)

    windows = {r.chain: range(int(r.first_frame) - PRE, int(r.last_frame) + POST + 1) for r in chains.itertuples()}
    frames = pt.load_frames(match_id, {f for w in windows.values() for f in w})

    # SkillCorner engagements by frame: which defenders are engaging the carrier
    obe = events[events.event_type == "on_ball_engagement"]
    engaging = defaultdict(set)
    for r in obe.itertuples():
        for f in range(int(r.frame_start), int(r.frame_end) + 1):
            engaging[f].add(int(r.player_id))

    jump_frames = set(obe.frame_start.astype(int))  # a defender starts an engagement (SkillCorner)
    pp = events[(events.event_type == "player_possession") & (events.end_type == "pass")]
    release_frames = set(pp.frame_end.dropna().astype(int))  # the carrier releases a pass

    # SkillCorner passing options by frame
    po = events[(events.event_type == "passing_option") & events.xpass_completion.notna()]
    options_at = defaultdict(list)
    for r in po.itertuples():
        options_at[int(r.frame_start)].append(r)

    frame_rows, option_rows, presser_rows = [], [], []
    for ch in chains.itertuples():
        defending = ch.defending_team
        for f in windows[ch.chain]:
            fr = frames.get(f)
            if fr is None or np.isnan(fr.ball).any():
                continue
            g = build_graph(fr, team_of, goalkeepers, goal_x, defending, params)
            if g is None:
                continue
            v, att, dfn, carrier, carrier_g = g.v, g.att, g.dfn, g.carrier, g.carrier_g
            tti, w, pressing, limit, shadow = g.tti, g.w, g.pressing, g.limit, g.shadow
            sc_engaging = np.array([int(i) in engaging[f] for i in fr.ids[dfn]])

            rel = fr.xy[carrier_g] - fr.xy[dfn]
            d_carrier = np.linalg.norm(rel, axis=1)
            closing = np.einsum("ij,ij->i", v[dfn] - v[carrier_g], rel / np.maximum(d_carrier, 1e-6)[:, None])
            for k in np.flatnonzero(d_carrier <= 15.0):
                presser_rows.append((match_id, ch.chain, f, int(fr.ids[dfn][k]), round(float(d_carrier[k]), 2),
                                     round(float(closing[k]), 2), bool(pressing[k]), bool(sc_engaging[k])))

            opts = options_at.get(f, [])
            for model in models:
                if model == "flow_sc":  # double-team flow with SkillCorner's engagements as the pressers
                    sol = pf.solve(tti, w, carrier, sc_engaging, "flow", params, limit)
                else:
                    sol = pf.solve(tti, w, carrier, pressing, model, params, limit, shadow)
                free = ~sol.covered
                free_off_ball = free.copy()
                free_off_ball[carrier] = False
                frame_rows.append(dict(
                    match_id=match_id, chain=ch.chain, frame=f, model=model,
                    t=(f - ch.first_frame) / pt.FPS,
                    jump=f in jump_frames, release=f in release_frames,
                    n_att=len(att), n_def=len(dfn), n_pressing=int(pressing.sum()),
                    n_sc_engaging=int(sc_engaging.sum()),
                    n_free=int(free_off_ball.sum()),
                    coverage=1 - free_off_ball.sum() / max(len(att) - 1, 1),
                    risk=float(w[free_off_ball].sum()),
                    max_free_danger=float(w[free_off_ball].max()) if free_off_ball.any() else 0.0,
                    carrier_defenders=int(sol.n_on[carrier]),
                    double_team=bool((sol.n_on >= 2).any()),
                    n_shadowed=int(sol.shadowed.sum()),
                    bottleneck=float(np.max(sol.cover_time[sol.covered])) if sol.covered.any() else np.nan,
                    press_cost=float(sum(tti[i, j] for i, j in sol.assigned)),
                    detected_share=float(fr.detected[np.r_[att, dfn]].mean()),
                ))
                pos = {int(fr.ids[g]): j for j, g in enumerate(att)}
                for o in opts:
                    j = pos.get(int(o.player_id))
                    if j is None or j == carrier or o.team_id != g.attacking_team:
                        continue
                    option_rows.append(dict(
                        match_id=match_id, chain=ch.chain, frame=f, model=model, player_id=int(o.player_id),
                        cover_time=float(min(sol.cover_time[j], 10.0)), free=bool(free[j]),
                        slack=float(max(sol.slack[j], -10.0)), limit=float(limit[j]),
                        nearest_slack=float(limit[j] - tti[:, j].min()),
                        n_on=int(sol.n_on[j]), danger=float(w[j]),
                        nearest_tti=float(tti[:, j].min()),
                        xpass_completion=float(o.xpass_completion),
                        difficult_pass_target=bool(o.difficult_pass_target),
                        targeted=bool(o.targeted), received=bool(o.received),
                        dangerous=bool(o.dangerous) if pd.notna(o.dangerous) else False,
                    ))

    presser_df = pd.DataFrame(presser_rows, columns=["match_id", "chain", "frame", "player_id", "dist_carrier",
                                                     "closing_speed", "model_pressing", "sc_engaging"])
    return chains, pd.DataFrame(frame_rows), pd.DataFrame(option_rows), presser_df
