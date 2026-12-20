"""Who guards whom in one frame: time-to-intercept costs and 1-to-1 bipartite matching.

A defender can be matched to an attacker if she can reach the attacker within ``tau`` = 1.5 s: both players
keep their current velocity for a 0.5 s reaction, then the defender runs straight at 7 m/s. That leaves one
second of running, so roughly 7 m. Each defender is matched to at most one attacker, each attacker to at
most one defender. An attacker no defender is matched to is **free**.

We build the matching as a flow network with every capacity 1 and solve it with OR-Tools' min-cost flow
solver:

    source --1--> defender --TTI--> attacker --(-reward x (1 + danger))--> sink
                     \\------------- rest (stays in shape, cost 0) ------------/

Covering an attacker earns a reward larger than any time-to-intercept, so the solver covers as many
attackers as it can (dangerous ones first) and then minimizes total time-to-intercept. With every capacity 1
this is a maximum bipartite matching (what Ford-Fulkerson finds) with the lowest cost among them.
"""

from dataclasses import dataclass

import numpy as np
from ortools.graph.python import min_cost_flow


@dataclass(frozen=True)
class Params:
    radius_att: float = 25.0     # attackers within this many meters of the ball are in the graph
    radius_def: float = 30.0     # defenders within this many meters of the ball are in the graph
    v_max: float = 7.0           # m/s, the same for every defender
    t_react: float = 0.5         # s, players keep their current velocity for this long
    tau: float = 1.5             # s, a defender can be matched to an attacker she reaches this fast
    cover_reward: float = 100.0  # s; > any TTI, so coverage comes first


def time_to_intercept(d_xy, d_v, a_xy, a_v, p: Params) -> np.ndarray:
    """(n_def, n_att) seconds for each defender to reach each attacker.

    Both keep their velocity for the reaction time; then the defender runs straight at full speed.
    """
    d_next = d_xy + d_v * p.t_react
    a_next = a_xy + a_v * p.t_react
    dist = np.linalg.norm(d_next[:, None, :] - a_next[None, :, :], axis=2)
    return p.t_react + dist / p.v_max


def danger(a_xy, goal_x: float) -> np.ndarray:
    """0-1 danger weight for attackers attacking the goal at (goal_x, 0): 1 within 6 m, halving every 24 m.

    A simple stand-in for expected threat.
    """
    dist = np.hypot(a_xy[:, 0] - goal_x, a_xy[:, 1])
    return np.exp(-np.log(2) * np.maximum(dist - 6.0, 0.0) / 24.0)


@dataclass
class Solution:
    assigned: list          # (defender idx, attacker idx) pairs; unlisted defenders stay in shape
    covered: np.ndarray     # bool per attacker


def solve(tti: np.ndarray, w: np.ndarray, p: Params = Params()) -> Solution:
    """1-to-1 matching for one frame. tti: (n_def, n_att) seconds; w: danger per attacker."""
    n_def, n_att = tti.shape
    feasible = tti <= p.tau
    src, sink, rest = 0, 1 + n_def + n_att, 2 + n_def + n_att
    att_node = lambda j: 1 + n_def + j  # noqa: E731
    mcf = min_cost_flow.SimpleMinCostFlow()
    arcs = []  # (arc id, defender, attacker)
    for i in range(n_def):
        mcf.add_arc_with_capacity_and_unit_cost(src, 1 + i, 1, 0)
        mcf.add_arc_with_capacity_and_unit_cost(1 + i, rest, 1, 0)
        for j in np.flatnonzero(feasible[i]):
            arcs.append((mcf.add_arc_with_capacity_and_unit_cost(1 + i, att_node(j), 1, int(1000 * tti[i, j])), i, j))
    for j in range(n_att):
        mcf.add_arc_with_capacity_and_unit_cost(att_node(j), sink, 1, -int(1000 * p.cover_reward * (1 + w[j])))
    mcf.add_arc_with_capacity_and_unit_cost(rest, sink, n_def, 0)
    mcf.set_node_supply(src, n_def)
    mcf.set_node_supply(sink, -n_def)
    status = mcf.solve()
    if status != mcf.OPTIMAL:
        raise RuntimeError(f"min-cost flow failed with status {status}")

    assigned = [(int(i), int(j)) for arc, i, j in arcs if mcf.flow(arc)]
    covered = np.zeros(n_att, bool)
    for _, j in assigned:
        covered[j] = True
    return Solution(assigned=assigned, covered=covered)
