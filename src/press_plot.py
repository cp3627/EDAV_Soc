"""Pictures for the slides: one frame drawn under two models, and the flow network itself."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch

from src import press_episodes as pe
from src import press_flow as pf
from src import press_tracking as pt
from src import skillcorner_data as sc

DEF_C, ATT_C, FREE_C = "#2f6db5", "#d64541", "#f2b134"


def draw_pitch(ax, length=105, width=68, xlim=None, ylim=None):
    ax.set_facecolor("#3d8b4f")
    kw = dict(color="white", lw=1, zorder=0)
    ax.plot([-length / 2, length / 2, length / 2, -length / 2, -length / 2],
            [-width / 2, -width / 2, width / 2, width / 2, -width / 2], **kw)
    ax.plot([0, 0], [-width / 2, width / 2], **kw)
    ax.add_patch(plt.Circle((0, 0), 9.15, fill=False, **kw))
    for s in (-1, 1):
        x = s * length / 2
        ax.plot([x, x - s * 16.5, x - s * 16.5, x], [-20.16, -20.16, 20.16, 20.16], **kw)
        ax.plot([x, x - s * 5.5, x - s * 5.5, x], [-9.16, -9.16, 9.16, 9.16], **kw)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    if xlim:
        ax.set_xlim(*xlim)
    if ylim:
        ax.set_ylim(*ylim)


def frame_solutions(match_id: int, frame: int, defending_team: int, models, params=pf.Params()):
    info = sc.load_match_info(match_id)
    team_of, goalkeepers, goal_x = pe.team_setup(info)
    frames = pt.load_frames(match_id, {frame})
    fr = frames[frame]
    g = pe.build_graph(fr, team_of, goalkeepers, goal_x, defending_team, params)
    sols = {m: pf.solve(g.tti, g.w, g.carrier, g.pressing, m, params, g.limit, g.shadow) for m in models}
    return fr, g, sols, team_of, info


def draw_frame(match_id: int, frame: int, defending_team: int, out: Path,
               models=("matching", "flow_shadow"), titles=None, params=pf.Params()):
    fr, g, sols, team_of, info = frame_solutions(match_id, frame, defending_team, models, params)
    cx, cy = fr.ball
    half_w = info.get("pitch_width", 68) / 2 + 1.5
    y0 = min(max(cy - 17, -half_w), half_w - 34)  # a 34 m tall window kept on the pitch
    xlim, ylim = (cx - 26, cx + 26), (y0, y0 + 34)
    fig, axes = plt.subplots(1, len(models), figsize=(5.4 * len(models), 4.3))
    for ax, model in zip(np.atleast_1d(axes), models):
        sol = sols[model]
        draw_pitch(ax, info.get("pitch_length", 105), info.get("pitch_width", 68), xlim, ylim)
        # other players, faded
        others = [k for k in range(len(fr.ids)) if k not in set(g.att) | set(g.dfn)]
        oc = [DEF_C if team_of.get(int(fr.ids[k])) == defending_team else ATT_C for k in others]
        ax.scatter(fr.xy[others, 0], fr.xy[others, 1], c=oc, s=40, alpha=0.25, zorder=2)
        for i, j in sol.assigned:
            d, a = fr.xy[g.dfn[i]], fr.xy[g.att[j]]
            ax.add_patch(FancyArrowPatch(d, a, arrowstyle="-|>", mutation_scale=10, lw=1.6,
                                         color="white" if j != g.carrier else "#ffe08a", zorder=3))
        if sol.shadowed is not None:
            for j in np.flatnonzero(sol.shadowed):
                a, c = fr.xy[g.att[j]], fr.xy[g.att[g.carrier]]
                ax.plot([c[0], a[0]], [c[1], a[1]], ls=":", color="white", lw=1.4, zorder=3)
        ax.scatter(fr.xy[g.dfn, 0], fr.xy[g.dfn, 1], c=DEF_C, s=110, edgecolor="white",
                   linewidth=np.where(g.pressing, 2.5, 0.8), zorder=4)
        free = ~sol.covered
        free[g.carrier] = False
        ax.scatter(fr.xy[g.att, 0], fr.xy[g.att, 1], c=np.where(free, FREE_C, ATT_C), s=110,
                   edgecolor="black", zorder=4)
        ax.scatter(*fr.xy[g.att[g.carrier]], s=320, facecolor="none", edgecolor="#ffe08a", lw=2, zorder=5)
        ax.scatter(cx, cy, c="white", s=30, edgecolor="black", zorder=6)
        n_free = int(free.sum())
        ax.set_title(f"{(titles or {}).get(model, model)}\n{n_free} free attacker{'s' * (n_free != 1)}", fontsize=11)
    handles = [plt.Line2D([], [], marker="o", ls="", color=DEF_C, label="defender (thick edge = pressing)"),
               plt.Line2D([], [], marker="o", ls="", color=ATT_C, label="covered attacker"),
               plt.Line2D([], [], marker="o", ls="", color=FREE_C, label="free attacker"),
               plt.Line2D([], [], color="white", lw=0, marker=r"$\rightarrow$", ms=12, mfc="black", mec="black",
                          label="assignment"),
               plt.Line2D([], [], color="black", ls=":", label="cover shadow")]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def pick_example(run_dir: Path) -> pd.Series:
    """A frame where the double-team flow finds more free attackers than matching, ideally at a pass."""
    f = pd.read_csv(run_dir / "frames.csv.gz")
    piv = f.pivot_table(index=["match_id", "chain", "frame"], columns="model",
                        values=["n_free", "n_pressing", "n_att"]).dropna()
    diff = piv[("n_free", "flow")] - piv[("n_free", "matching")]
    sc2 = f[f.model == "flow"].set_index(["match_id", "chain", "frame"]).n_sc_engaging.reindex(piv.index)
    cand = piv[(diff >= 1) & (piv[("n_pressing", "flow")] == sc2) & (sc2 >= 2)
               & (piv[("n_att", "flow")].between(5, 7))]
    rel = f[(f.model == "matching") & f.release].set_index(["match_id", "chain", "frame"]).index
    at_release = cand[cand.index.isin(rel)]
    row = (at_release if len(at_release) else cand).index[0]
    return pd.Series(dict(zip(["match_id", "chain", "frame"], row)))


def draw_network(out: Path):
    """Schematic of the min-cost flow network (double teams + cover shadows)."""
    fig, ax = plt.subplots(figsize=(11, 5.6))
    ax.axis("off")
    S, T, R = (0, 0.6), (10, 0.6), (6.6, -3.2)
    D = [(3, 2.2), (3, 0.6), (3, -1.0), (3, -2.6)]
    A = {"A2": (6.6, 4.0), "carrier": (6.6, 2.2), "A3": (6.6, 0.4), "A4": (6.6, -1.4)}
    SH = (3, 4.0)

    def node(p, label, fc, size=1500):
        ax.scatter(*p, s=size, color=fc, edgecolor="black", zorder=3)
        ax.text(p[0], p[1], label, ha="center", va="center", fontsize=9, zorder=4)

    def arc(p, q, label=None, color="black", ls="-", rad=0.0, lw=1.3, at=0.5, off=(0, 0.2)):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, shrinkA=19, shrinkB=19,
                                     connectionstyle=f"arc3,rad={rad}", color=color, ls=ls, lw=lw, zorder=2))
        if label:
            x, y = p[0] + at * (q[0] - p[0]) + off[0], p[1] + at * (q[1] - p[1]) + off[1]
            ax.text(x, y, label, fontsize=8, ha="center", va="center", color=color,
                    bbox=dict(fc="white", ec="none", alpha=0.9, pad=0.6), zorder=5)

    node(S, "source", "#dddddd")
    node(T, "sink", "#dddddd")
    node(R, "stay in\nshape", "#eeeeee", 1700)
    for k, p in enumerate(D):
        node(p, f"D{k + 1}", "#9dbfe8" if k < 2 else "#d3e3f6")
    for name, p in A.items():
        node(p, name, "#f2a7a5" if name == "carrier" else "#f8d2d1")
    node(SH, "D1\nshadow", "#fde9c4", 1300)

    for p in D:
        arc(S, p)
    ax.text(1.3, -1.45, "supply 1\nper defender", fontsize=8, ha="center")
    arc(S, SH, "cap 1\n(pressers only)", color="#c07a12", rad=-0.25, at=0.45, off=(-0.55, 0.35))
    arc(SH, A["A2"], "cover shadow: D1 also blocks the pass to A2", color="#c07a12", off=(0, 0.3))
    arc(D[0], A["carrier"], "forced: D1 is pressing", color="#1f4f8a", lw=2.2, off=(0, 0.25))
    arc(D[1], A["carrier"], "forced: D2 is pressing too", color="#1f4f8a", lw=2.2, at=0.45, off=(0.15, 0.05))
    arc(D[2], A["A3"], "cost = time to intercept", at=0.5, off=(0, 0.25))
    arc(D[2], A["A4"], ls="--")
    arc(D[3], A["A4"])
    arc(D[3], R, "cost 0", ls="--", off=(0, -0.25))
    arc(D[2], R, ls="--")
    arc(A["carrier"], T, "1st defender: −reward", rad=-0.18, at=0.5, off=(0.2, 0.45))
    arc(A["carrier"], T, "2nd: double team", color="#1f4f8a", rad=0.12, at=0.55, off=(0.3, -0.45))
    arc(A["A2"], T, "−reward × (1 + danger)", rad=-0.1, at=0.55, off=(0.4, 0.4))
    arc(A["A3"], T)
    arc(A["A4"], T)
    arc(R, T, ls="--")
    ax.text(5, -4.55, "1-to-1 matching is the same network with every capacity 1, no forced arcs and no shadow node.\n"
                      "An attacker is free if no assigned defender arrives before a pass would (ball travel + control time).",
            ha="center", fontsize=9, style="italic")
    ax.set_xlim(-0.8, 10.8)
    ax.set_ylim(-5.0, 4.8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
