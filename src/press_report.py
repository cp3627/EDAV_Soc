"""Tables and figures from a press_model run: how the models compare and how well each one validates.

Validation uses only labels the models never see:
- SkillCorner's passing options at the moment they open: is the attacker a difficult pass target, do they
  get the pass, do they receive it?
- the pressing chain's outcome: regain or disruption (the press worked) vs the attack keeping the ball.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict

LABELS = {
    "matching": "1-to-1 matching",
    "jump": "Matching + jump check",
    "flow": "Min-cost flow (double teams)",
    "flow_shadow": "Min-cost flow (double teams + cover shadows)",
    "flow_sc": "Min-cost flow, SkillCorner's pressers",
}
ORDER = [m for m in LABELS]
COLORS = {"matching": "#8c8c8c", "jump": "#b5b5b5", "flow": "#2f6db5", "flow_shadow": "#e07b39", "flow_sc": "#7fa7d9"}
CONTEXT = ["n_att", "n_def", "third_att", "third_mid"]
COVERAGE = ["mean_free", "mean_risk", "max_risk", "release_free", "release_risk", "double_share"]


def _auc(y, score) -> float:
    ok = ~pd.isna(score)
    return roc_auc_score(np.asarray(y)[ok], np.asarray(score)[ok])


def option_table(options: pd.DataFrame) -> pd.DataFrame:
    rows = []
    targeted = options[options.targeted]
    for model in [m for m in ORDER if m in options.model.unique()] + ["nearest"]:
        g = options[options.model == ("matching" if model == "nearest" else model)]
        t = targeted[targeted.model == ("matching" if model == "nearest" else model)]
        slack = g.nearest_slack if model == "nearest" else g.slack
        tslack = t.nearest_slack if model == "nearest" else t.slack
        rows.append({
            "model": LABELS.get(model, "Nearest defender only (no assignment)"),
            "share_free": np.nan if model == "nearest" else g.free.mean(),
            "AUC: easy pass target": _auc(~g.difficult_pass_target, -slack),
            "AUC: gets the pass": _auc(g.targeted, -slack),
            "AUC: receives it": _auc(t.received, -tslack),
        })
    return pd.DataFrame(rows)


def chain_features(frames: pd.DataFrame, chains: pd.DataFrame) -> pd.DataFrame:
    live = frames[frames.t >= 0]
    keys = ["match_id", "chain", "model"]
    agg = live.groupby(keys).agg(
        mean_free=("n_free", "mean"), mean_risk=("risk", "mean"), max_risk=("risk", "max"),
        double_share=("double_team", "mean"), n_att=("n_att", "mean"), n_def=("n_def", "mean"),
        coverage=("coverage", "mean")).reset_index()
    rel = live[live.release].groupby(keys).agg(release_free=("n_free", "mean"), release_risk=("risk", "mean"))
    agg = agg.merge(rel.reset_index(), how="left", on=keys).fillna({"release_free": 0, "release_risk": 0})
    agg = agg.merge(chains[["match_id", "chain", "defense_won", "third"]], on=["match_id", "chain"])
    agg["third_att"] = (agg.third == "attacking_third").astype(int)
    agg["third_mid"] = (agg.third == "middle_third").astype(int)
    return agg


def chain_table(feats: pd.DataFrame, repeats: int = 5) -> pd.DataFrame:
    """Cross-validated AUC (folds by match) of a logistic regression predicting that the press works."""
    rows = []
    for model in [m for m in ORDER if m in feats.model.unique()]:
        g = feats[feats.model == model]
        y, groups = g.defense_won.to_numpy(), g.match_id.to_numpy()
        row = {"model": LABELS[model], "chains": len(g)}
        for name, cols in [("context only", CONTEXT), ("context + coverage", CONTEXT + COVERAGE)]:
            X = g[cols].to_numpy(float)
            X = (X - X.mean(0)) / (X.std(0) + 1e-9)
            aucs = []
            for seed in range(repeats):
                idx = np.random.RandomState(seed).permutation(len(y))
                p = cross_val_predict(LogisticRegression(max_iter=2000), X[idx], y[idx], groups=groups[idx],
                                      cv=GroupKFold(min(5, len(set(groups)))), method="predict_proba")[:, 1]
                aucs.append(roc_auc_score(y[idx], p))
            row[f"CV AUC: {name}"] = np.mean(aucs)
        row["AUC: mean risk alone"] = _auc(~g.defense_won, g.mean_risk)
        row["free attackers per frame"] = g.mean_free.mean()
        rows.append(row)
    return pd.DataFrame(rows)


def disagreement_table(options: pd.DataFrame, flow_model: str) -> pd.DataFrame:
    """Passing options split by whether 1-to-1 matching and a flow model call the attacker free."""
    w = options.pivot_table(index=["match_id", "chain", "frame", "player_id"], columns="model",
                            values="free").reset_index()
    base = (options[options.model == "matching"].drop(columns=["model", "free"])
            .merge(w[["match_id", "chain", "frame", "player_id", "matching", flow_model]]))
    m, f = base["matching"].astype(bool), base[flow_model].astype(bool)
    base["group"] = np.select(
        [~m & ~f, m & f, ~m & f, m & ~f],
        ["Covered in both", "Free in both", "Free only in flow (hidden by double team)",
         "Free only in matching (covered by shadow)"], default="")
    out = base.groupby("group").agg(options=("targeted", "size"), share_targeted=("targeted", "mean"),
                                    mean_xpass=("xpass_completion", "mean"),
                                    share_difficult=("difficult_pass_target", "mean"))
    out["received_if_targeted"] = base[base.targeted].groupby("group").received.mean()
    return out.reset_index()


def presser_table(pressers: pd.DataFrame) -> pd.DataFrame:
    y, p = pressers.sc_engaging, pressers.model_pressing
    tp = (y & p).sum()
    return pd.DataFrame([{"defender-frames near carrier": len(pressers), "precision": tp / p.sum(),
                          "recall": tp / y.sum(), "F1": 2 * tp / (p.sum() + y.sum())}])


def double_team_table(frames: pd.DataFrame, events_double_share: float | None = None) -> pd.DataFrame:
    f = frames[(frames.model == "flow") & (frames.t >= 0)]
    m = frames[(frames.model == "matching") & (frames.t >= 0)].set_index(["match_id", "chain", "frame"])
    fi = f.set_index(["match_id", "chain", "frame"])
    both = fi.join(m[["n_free"]], rsuffix="_matching")
    dbl = both[both.n_pressing >= 2]
    return pd.DataFrame([{
        "press frames": len(both),
        "frames with 2+ pressers (model)": len(dbl) / len(both),
        "frames with 2+ engaging (SkillCorner)": (both.n_sc_engaging >= 2).mean(),
        "in those frames: extra free attackers flow finds": (dbl.n_free - dbl.n_free_matching).mean(),
        "in those frames: share where flow finds 1+ more free": (dbl.n_free > dbl.n_free_matching).mean(),
    }])


def risk_quartiles(feats: pd.DataFrame, model: str = "flow_shadow") -> pd.DataFrame:
    """Share of presses that work, by quarter of mean risk, overall and within each pitch third.

    Risk = summed danger of the attackers left free, averaged over the chain. Quarters are cut within each
    group, so pitch location (which moves risk and success together) can't drive the pattern on its own.
    """
    g = feats[feats.model == model]
    rows = []
    for group, sub in [("all", g)] + [(t, s) for t, s in g.groupby("third") if len(s) >= 100]:
        q = pd.qcut(sub.mean_risk.rank(method="first"), 4, labels=["1 lowest", "2", "3", "4 highest"])
        out = sub.groupby(q, observed=True).agg(chains=("defense_won", "size"), press_worked=("defense_won", "mean"),
                                                risk_min=("mean_risk", "min"), risk_max=("mean_risk", "max"))
        rows.append(out.reset_index(names="risk_quarter").assign(group=group, model=model))
    return pd.concat(rows, ignore_index=True)[["group", "model", "risk_quarter", "chains", "press_worked",
                                               "risk_min", "risk_max"]]


def slide_numbers(t: dict) -> pd.DataFrame:
    """Every number on the slides, in one place, so a new run (e.g. NWSL) can be copied in."""
    s, dis, rq = t["summary"].iloc[0], t["disagreement_flow_shadow"].set_index("group"), t["risk_quartiles"]
    dt, ch = t["double_teams"].iloc[0], t["chain_level_validation"]
    allq = rq[rq.group == "all"].set_index("risk_quarter").press_worked
    rows = [
        ("context", "matches", s["matches"]),
        ("context", "pressing chains", s["pressing chains"]),
        ("context", "share of chains where the press worked (regain or disruption)", s["press worked (regain or disruption)"]),
        ("takeaway 1", "share of chains with 2+ defenders engaging one attacker (SkillCorner)",
         s["chains with simultaneous engagements (SkillCorner)"]),
        ("takeaway 1", "press frames with 2+ pressers (our rule)", dt["frames with 2+ pressers (model)"]),
        ("takeaway 1", "press frames with 2+ engaging (SkillCorner)", dt["frames with 2+ engaging (SkillCorner)"]),
    ]
    for g in dis.index:
        rows.append(("takeaway 2", f"share passed to: {g}", dis.loc[g, "share_targeted"]))
        rows.append(("takeaway 2", f"passing options: {g}", dis.loc[g, "options"]))
    for q, v in allq.items():
        rows.append(("takeaway 3", f"press worked, risk quarter {q} (all chains)", v))
    for grp in rq.group.unique():
        if grp != "all":
            sub = rq[rq.group == grp].set_index("risk_quarter").press_worked
            rows.append(("takeaway 3", f"press worked, lowest vs highest risk quarter ({grp})",
                         f"{sub.iloc[0]:.3f} vs {sub.iloc[-1]:.3f}"))
    for r in ch.itertuples():
        rows.append(("backup", f"CV AUC context + coverage: {r.model}", getattr(r, "_4")))
    rows.append(("backup", "CV AUC context only", ch.iloc[0]["CV AUC: context only"]))
    return pd.DataFrame(rows, columns=["slide", "number", "value"])


def fig_risk_quartiles(rq: pd.DataFrame, out: Path) -> None:
    groups = [g for g in ["middle_third", "attacking_third"] if g in rq.group.unique()]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    width = 0.8 / max(len(groups), 1)
    for k, g in enumerate(groups):
        sub = rq[rq.group == g]
        x = np.arange(len(sub)) + k * width
        ax.bar(x, sub.press_worked * 100, width, label=g.replace("_", " "), color=["#2f6db5", "#e07b39"][k])
        for xi, v in zip(x, sub.press_worked * 100):
            ax.text(xi, v + 1, f"{v:.0f}%", ha="center", fontsize=9)
    ax.set_xticks(np.arange(4) + width * (len(groups) - 1) / 2, ["lowest", "2nd", "3rd", "highest"])
    ax.set(xlabel="Quarter of presses, by danger of the attackers left free", ylabel="Press worked (%)",
           title="Presses that leave dangerous attackers free work less often")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "risk_quartiles.png", dpi=150)
    plt.close(fig)


SIM_LABELS = {"observed": "As it happened", "stay_home": "2nd presser stays home",
              "extra": "Extra defender joins a lone press", "faster": "Defenders 1 m/s faster"}


def simulation_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Press success per what-if across Monte Carlo draws: median, 90% range, and the change from what happened."""
    rows = []
    for s, label in SIM_LABELS.items():
        if s not in summary:
            continue
        v, dlt = summary[s] * 100, (summary[s] - summary["observed"]) * 100
        rows.append({"what_if": label, "success_median": v.median(), "success_p5": v.quantile(0.05),
                     "success_p95": v.quantile(0.95), "change_median_pts": dlt.median(),
                     "change_p5_pts": dlt.quantile(0.05), "change_p95_pts": dlt.quantile(0.95),
                     "share_of_draws_better": (dlt > 0).mean() if s != "observed" else np.nan,
                     "share_of_chains_affected": summary.get(f"affected_{s}", pd.Series(np.nan)).median(),
                     "change_in_affected_chains_pts": summary.get(f"change_affected_{s}", pd.Series(np.nan)).median() * 100,
                     "risk_median": summary[f"risk_{s}"].median()})
    return pd.DataFrame(rows)


def fig_simulation(summary: pd.DataFrame, out: Path) -> None:
    """Ridgeline densities of the change in press success per what-if, with median and 90% range."""
    from scipy.stats import gaussian_kde  # noqa: PLC0415
    keys = [k for k in ("extra", "stay_home", "faster") if k in summary]
    colors = {"extra": "#c8621f", "stay_home": "#8c978f", "faster": "#2e7d4f"}
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, k in enumerate(keys):
        d = (summary[k] - summary["observed"]).to_numpy() * 100
        xs = np.linspace(d.min() - 1, d.max() + 1, 300)
        ys = gaussian_kde(d)(xs)
        ys = ys / ys.max() * 0.8
        ax.fill_between(xs, i, i + ys, alpha=0.7, color=colors[k], lw=0)
        p5, med, p95 = np.percentile(d, [5, 50, 95])
        ax.plot([p5, p95], [i - 0.06, i - 0.06], color="k", lw=2)
        ax.plot([med, med], [i, i + 0.85], color="k", lw=1.5)
    ax.set_yticks(np.arange(len(keys)) + 0.3, [SIM_LABELS[k] for k in keys])
    ax.axvline(0, color="k", lw=0.8, ls="--")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set(xlabel="Change in press success vs what happened (percentage points)",
           title=f"What-if presses: {len(summary)} Monte Carlo draws (line = median, bar = 90% range)")
    fig.tight_layout()
    fig.savefig(out / "simulation_whatifs.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- figures

def fig_auc(opt: pd.DataFrame, ch: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    o = opt.set_index("model")
    o[["AUC: easy pass target", "AUC: gets the pass", "AUC: receives it"]].plot.barh(ax=axes[0], width=0.8)
    axes[0].set(xlim=(0.5, 0.85), xlabel="AUC (0.5 = chance)", ylabel="", title="Pass level: is the attacker free?")
    axes[0].invert_yaxis()
    axes[0].legend(fontsize=8, loc="lower right")
    c = ch.set_index("model")
    c[["CV AUC: context only", "CV AUC: context + coverage"]].plot.barh(ax=axes[1], width=0.8,
                                                                         color=["#cccccc", "#2f6db5"])
    axes[1].set(xlim=(0.45, 0.7), xlabel="Cross-validated AUC", ylabel="", title="Chain level: does the press work?")
    axes[1].invert_yaxis()
    axes[1].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "auc_comparison.png", dpi=150)
    plt.close(fig)


def fig_disagreement(dis: pd.DataFrame, out: Path) -> None:
    order = ["Covered in both", "Free only in flow (hidden by double team)",
             "Free only in matching (covered by shadow)", "Free in both"]
    d = dis.set_index("group").reindex(order).dropna(how="all")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    colors = ["#8c8c8c", "#2f6db5", "#e07b39", "#4caf50"][: len(d)]
    axes[0].barh(d.index, d.share_targeted, color=colors)
    axes[0].set(xlabel="Share of passing options that get the pass", title="Who gets the ball")
    axes[1].barh(d.index, d.mean_xpass, color=colors)
    axes[1].set(xlim=(0.7, 1.0), xlabel="SkillCorner's expected pass completion", title="How easy the pass is")
    axes[1].set_yticklabels([])
    for ax, col in zip(axes, ["share_targeted", "mean_xpass"]):
        ax.invert_yaxis()
        for i, v in enumerate(d[col]):
            ax.text(v, i, f" {v:.2f}", va="center", fontsize=9)
    for i, n in enumerate(d.options):
        axes[0].text(0.005, i, f"n={n:,}", va="center", fontsize=8, color="white")
    fig.tight_layout()
    fig.savefig(out / "where_models_disagree.png", dpi=150)
    plt.close(fig)


def fig_coverage_over_time(frames: pd.DataFrame, chains: pd.DataFrame, out: Path) -> None:
    f = frames[frames.model.isin(["matching", "flow_shadow"])].merge(
        chains[["match_id", "chain", "defense_won"]], on=["match_id", "chain"])
    f = f[(f.t >= -1) & (f.t <= 6)]
    f["tb"] = (f.t * 2).round() / 2
    fig, ax = plt.subplots(figsize=(7, 4))
    for (model, won), g in f.groupby(["model", "defense_won"]):
        s = g.groupby("tb").risk.mean()
        ax.plot(s.index, s.values, color=COLORS[model], ls="-" if won else "--",
                label=f"{LABELS[model]}: {'press worked' if won else 'attack kept the ball'}")
    ax.axvline(0, color="k", lw=0.5)
    ax.set(xlabel="Seconds since the first engagement of the chain", ylabel="Risk: danger of free attackers",
           title="Presses that fail leave more dangerous attackers free")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "risk_over_time.png", dpi=150)
    plt.close(fig)


def report(run: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    chains = pd.read_csv(run / "chains.csv.gz")
    frames = pd.read_csv(run / "frames.csv.gz")
    options = pd.read_csv(run / "options.csv.gz")
    pressers = pd.read_csv(run / "pressers.csv.gz")

    feats = chain_features(frames, chains)
    tables = {
        "pass_level_validation": option_table(options),
        "chain_level_validation": chain_table(feats),
        "risk_quartiles": risk_quartiles(feats),
        "disagreement_flow": disagreement_table(options, "flow"),
        "disagreement_flow_shadow": disagreement_table(options, "flow_shadow"),
        "press_detection_vs_skillcorner": presser_table(pressers),
        "double_teams": double_team_table(frames),
        "summary": pd.DataFrame([{
            "matches": chains.match_id.nunique(), "pressing chains": len(chains),
            "press worked (regain or disruption)": chains.defense_won.mean(),
            "chains with simultaneous engagements (SkillCorner)": chains.any_simultaneous.mean(),
            "frames analyzed": frames[frames.model == "matching"].shape[0],
            "passing options": options[options.model == "matching"].shape[0],
        }]),
    }
    tables["slide_numbers"] = slide_numbers(tables)
    pd.set_option("display.width", 200)
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False)
        print(f"\n== {name}\n{df.round(3).to_string(index=False)}")
    fig_auc(tables["pass_level_validation"], tables["chain_level_validation"], out)
    fig_disagreement(tables["disagreement_flow_shadow"], out)
    fig_coverage_over_time(frames, chains, out)
    fig_risk_quartiles(tables["risk_quartiles"], out)
    print(f"\nsaved tables and figures to {out}")
