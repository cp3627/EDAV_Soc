"""Who guards whom in one frame: time-to-intercept costs and the three flow models we compare.

Every model is the same min-cost flow network. Only the capacities and the forced arcs change:

    source --1--> defender --TTI--> attacker --reward--> sink
                     \\--------------- rest (stays in shape, cost 0) -----/

- ``matching``   Each defender and each attacker has capacity 1. This is bipartite matching (the
                 proposal's model, which Ford-Fulkerson solves), with min cost among maximum matchings.
- ``jump``       Same capacities, but the defender pressing the carrier hardest is forced onto the
                 carrier. This is the proposal's "jump check".
- ``flow``       Min-cost flow with double teams (Dr. D's suggestion). Every defender who is pressing the
                 carrier is forced onto the carrier, so the carrier can take 2 or more defenders, and a
                 pressing defender can't also be counted as covering someone else. Optionally, any
                 dangerous attacker can take a second defender too (``double_any``).
- ``flow_shadow`` Double-team flow, plus cover shadows: a pressing defender also covers an attacker standing
                 behind them in the carrier's passing line, so one defender can cover two players. This
                 adds a second "shadow" unit of supply to each pressing defender.

An attacker is free when no defender who can reach them in time is assigned to them. "In time" means
before a pass from the ball could arrive and be controlled (``time_limit``), or a fixed ``tau``.
Covering an attacker earns a large reward, scaled up for dangerous attackers, so the solver always covers
as many attackers as it can before it minimizes total time-to-intercept.
"""

from dataclasses import dataclass, field

import numpy as np
from ortools.graph.python import min_cost_flow

MODELS = ("matching", "jump", "flow", "flow_shadow")


@dataclass(frozen=True)
class Params:
    radius_att: float = 25.0     # attackers within this many meters of the ball are in the graph
    radius_def: float = 30.0     # defenders within this many meters of the ball are in the graph
    v_max: float = 7.0           # m/s, the same for every defender
    t_react: float = 0.5         # s, players keep their current velocity for this long
    tau: float = 1.5             # s, free_rule "tau": covered if their defender can reach them this fast
    free_rule: str = "ball"      # "ball": covered if their defender arrives before a pass would (see ball_time)
    pass_speed: float = 15.0     # m/s, average speed of a ground pass
    control_time: float = 0.7    # s, time a receiver needs to control the ball, which a defender can use
    press_radius: float = 4.0    # m, a defender this close to the carrier is pressing them
    press_closing: float = 2.0   # m/s, or closing on the carrier at least this fast ...
    press_reach: float = 8.0     # m, ... from within this distance, is pressing them
    # (radius 4 / closing 2 / reach 8 best match SkillCorner's on-ball engagements on the A-League data)
    shadow_angle: float = 15.0   # degrees; an attacker this close to the carrier->presser line is shadowed
    double_any: bool = False     # flow model: allow a second defender on any dangerous attacker
    double_min_danger: float = 0.5
    cover_reward: float = 100.0  # s; > any TTI, so coverage comes first
    double_reward: float = 1.0   # s; a free defender doubles the carrier only if TTI < this


def time_to_intercept(d_xy, d_v, a_xy, a_v, p: Params) -> np.ndarray:
    """(n_def, n_att) seconds for each defender to reach each attacker.

    Both keep their velocity for the reaction time; then the defender runs straight at full speed.
    """
    d_next = d_xy + d_v * p.t_react
    a_next = a_xy + a_v * p.t_react
    dist = np.linalg.norm(d_next[:, None, :] - a_next[None, :, :], axis=2)
    return p.t_react + dist / p.v_max


def time_limit(a_xy, ball_xy, carrier: int, p: Params) -> np.ndarray:
    """Seconds a defender has to reach each attacker for that attacker to count as covered.

    free_rule "ball": the time a pass from the ball would take to arrive, plus the receiver's control time,
    so attackers far from the ball give defenders more time. The carrier gets the reaction time plus
    control time. free_rule "tau": the same fixed threshold for everyone.
    """
    if p.free_rule == "tau":
        return np.full(len(a_xy), p.tau)
    limit = np.linalg.norm(a_xy - ball_xy, axis=1) / p.pass_speed + p.control_time
    if carrier >= 0:
        limit[carrier] = p.t_react + p.control_time
    return limit


def danger(a_xy, goal_x: float) -> np.ndarray:
    """0-1 danger weight for attackers attacking the goal at (goal_x, 0): highest near goal and centrally.

    A simple stand-in for expected threat: falls off with distance to goal, halved at 30 m.
    """
    dist = np.hypot(a_xy[:, 0] - goal_x, a_xy[:, 1])
    return np.exp(-np.log(2) * np.maximum(dist - 6.0, 0.0) / 24.0)


def shadowed(d_xy, a_xy, carrier: int, pressing: np.ndarray, p: Params) -> np.ndarray:
    """(n_def, n_att) bool: attacker j stands behind pressing defender i in the carrier's passing line."""
    out = np.zeros((len(d_xy), len(a_xy)), bool)
    if carrier < 0:
        return out
    c = a_xy[carrier]
    to_d, to_a = d_xy - c, a_xy - c
    nd, na = np.linalg.norm(to_d, axis=1), np.linalg.norm(to_a, axis=1)
    cos = (to_d @ to_a.T) / np.maximum(np.outer(nd, na), 1e-6)
    out = (cos >= np.cos(np.radians(p.shadow_angle))) & (na[None, :] > nd[:, None] + 1.0) & pressing[:, None]
    out[:, carrier] = False
    return out


def pressing_defenders(d_xy, d_v, carrier_xy, carrier_v, p: Params) -> np.ndarray:
    """Boolean mask of defenders pressing the carrier: very close, or closing on them fast."""
    rel = carrier_xy - d_xy
    dist = np.linalg.norm(rel, axis=1)
    unit = rel / np.maximum(dist, 1e-6)[:, None]
    closing = np.einsum("ij,ij->i", d_v - carrier_v, unit)  # speed at which the gap shrinks
    return (dist <= p.press_radius) | ((dist <= p.press_reach) & (closing >= p.press_closing))


@dataclass
class Solution:
    assigned: list = field(default_factory=list)  # (defender idx, attacker idx) pairs; rest = not listed
    covered: np.ndarray = None                    # bool per attacker
    n_on: np.ndarray = None                       # defenders assigned per attacker
    cover_time: np.ndarray = None                 # fastest assigned TTI per attacker (inf if free)
    slack: np.ndarray = None
    shadowed: np.ndarray = None                   # covered by a presser's cover shadow


def solve(tti, w, carrier: int, pressing: np.ndarray, model: str, p: Params, limit=None, shadow=None) -> Solution:
    """Solve one frame. tti: (n_def, n_att); w: danger per attacker; carrier: attacker index or -1;
    limit: seconds per attacker to count as covered (default: p.tau for everyone);
    shadow: (n_def, n_att) bool from shadowed(), used by flow_shadow."""
    n_def, n_att = tti.shape
    limit = np.full(n_att, p.tau) if limit is None else limit
    feasible = tti <= limit[None, :]
    forced = np.zeros(n_def, bool)
    if carrier >= 0 and pressing.any():
        if model == "jump":  # only the presser closest in time
            forced[np.argmin(np.where(pressing, tti[:, carrier], np.inf))] = True
        elif model in ("flow", "flow_shadow"):
            forced = pressing.copy()
    elif model not in MODELS:
        raise ValueError(model)

    src, sink, rest = 0, 1 + n_def + n_att, 2 + n_def + n_att
    att_node = lambda j: 1 + n_def + j  # noqa: E731
    mcf = min_cost_flow.SimpleMinCostFlow()
    arcs = []  # (arc id, defender, attacker)

    for i in range(n_def):
        mcf.add_arc_with_capacity_and_unit_cost(src, 1 + i, 1, 0)
        if forced[i]:  # a pressing defender can only be on the carrier
            arcs.append((mcf.add_arc_with_capacity_and_unit_cost(1 + i, att_node(carrier), 1,
                                                                 int(1000 * tti[i, carrier])), i, carrier))
            continue
        mcf.add_arc_with_capacity_and_unit_cost(1 + i, rest, 1, 0)
        for j in np.flatnonzero(feasible[i]):
            arcs.append((mcf.add_arc_with_capacity_and_unit_cost(1 + i, att_node(j), 1, int(1000 * tti[i, j])), i, j))

    shadow_arcs = []  # (arc id, defender, attacker): a presser's second unit, only to shadowed attackers
    if model == "flow_shadow" and shadow is not None:
        for i in np.flatnonzero(forced & shadow.any(axis=1)):
            shadow_node = rest + 1 + int(i)
            mcf.add_arc_with_capacity_and_unit_cost(src, shadow_node, 1, 0)
            mcf.add_arc_with_capacity_and_unit_cost(shadow_node, rest, 1, 0)
            for j in np.flatnonzero(shadow[i]):
                shadow_arcs.append((mcf.add_arc_with_capacity_and_unit_cost(shadow_node, att_node(j), 1, 0), i, j))
    n_extra_supply = len({i for _, i, _ in shadow_arcs})

    n_forced = int(forced.sum())
    for j in range(n_att):
        # first defender: big reward, more for dangerous attackers
        mcf.add_arc_with_capacity_and_unit_cost(att_node(j), sink, 1, -int(1000 * p.cover_reward * (1 + w[j])))
        extra = 0
        if model in ("flow", "flow_shadow"):
            if j == carrier:
                extra = max(n_forced - 1, 0)  # forced pressers beyond the first: no reward, but allowed
                mcf.add_arc_with_capacity_and_unit_cost(att_node(j), sink, 1, -int(1000 * p.double_reward))
            elif p.double_any and w[j] >= p.double_min_danger:
                mcf.add_arc_with_capacity_and_unit_cost(att_node(j), sink, 1, -int(1000 * p.double_reward * w[j]))
        elif j == carrier and n_forced:  # jump model: a forced presser may take the carrier's only slot
            pass
        if extra:
            mcf.add_arc_with_capacity_and_unit_cost(att_node(j), sink, extra, 0)
    mcf.add_arc_with_capacity_and_unit_cost(rest, sink, n_def + n_extra_supply, 0)
    mcf.set_node_supply(src, n_def + n_extra_supply)
    mcf.set_node_supply(sink, -(n_def + n_extra_supply))

    status = mcf.solve()
    if status != mcf.OPTIMAL:  # can only happen if forced pressers exceed the carrier's capacity
        raise RuntimeError(f"min-cost flow failed with status {status}")

    sol = Solution(n_on=np.zeros(n_att, int), cover_time=np.full(n_att, np.inf))
    for arc, i, j in arcs:
        if mcf.flow(arc):
            sol.assigned.append((i, j))
            sol.n_on[j] += 1
            sol.cover_time[j] = min(sol.cover_time[j], tti[i, j])
    sol.shadowed = np.zeros(n_att, bool)
    for arc, i, j in shadow_arcs:
        if mcf.flow(arc):  # the passing lane is blocked: covered with no running needed
            sol.shadowed[j] = True
            sol.cover_time[j] = 0.0
    sol.covered = sol.cover_time <= limit
    sol.slack = limit - sol.cover_time  # > 0 covered with time to spare; -inf free with nobody assigned
    return sol
