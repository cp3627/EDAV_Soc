"""Tables and the three figures from a press_model run: does the matching's free-attacker field predict
whether a press is successful?

A press is successful when SkillCorner's pressing_chain_end_type is regain or disruption.

Figures (outputs/press_model/):
- success_by_free_attackers.png  bars: successful vs unsuccessful presses by free attackers at the pass
- cleveland_teams.png            Cleveland dot plots by team: success rate, and free attackers at the pass
- roc_curve.png                  ROC of the logistic regression, with and without the free-attacker features
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CONTEXT = ["n_att", "n_def", "third_att", "third_mid"]
FREE = ["mean_free", "mean_risk", "max_risk", "release_free", "release_risk"]
FEATURE_SETS = {"Context only": CONTEXT, "Free attackers only": FREE, "Context + free attackers": CONTEXT + FREE}

# reference palette (dataviz skill): successful = slot 1 blue, unsuccessful = slot 2 orange, baseline = gray
WORKED, FAILED, MID, BASE = "#257de0", "#f47230", "#00b894", "#9c9c9c"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": "#bdbdbd",
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})
FREE_BINS = ["0", "1", "2", "3+"]
SUCCESS, FAIL = "Successful press", "Unsuccessful press"
DEFINITION = ("Successful press: SkillCorner's pressing_chain_end_type is regain (the pressing team wins the ball) "
              "or disruption (the attack's possession is broken up).\nUnsuccessful press: no end type "
              "(the attacking team kept the ball without interruption).")
FREE_RULE = "Free attacker: no matched defender can reach her within 1.5 s (about 7 m)."


# ---------------------------------------------------------------- tables

def chain_features(frames: pd.DataFrame, chains: pd.DataFrame) -> pd.DataFrame:
    """One row per chain: free-attacker and risk summaries from the first engagement on, plus context."""
    live = frames[frames.t >= 0]
    keys = ["match_id", "chain"]
    agg = live.groupby(keys).agg(mean_free=("n_free", "mean"), mean_risk=("risk", "mean"),
                                 max_risk=("risk", "max"), n_att=("n_att", "mean"),
                                 n_def=("n_def", "mean")).reset_index()
    rel = live[live.release].groupby(keys).agg(release_free=("n_free", "mean"), release_risk=("risk", "mean"))
    agg = agg.merge(rel.reset_index(), how="left", on=keys)
    agg["has_pass"] = agg.release_free.notna()
    agg = agg.fillna({"release_free": 0, "release_risk": 0})
    agg = agg.merge(chains[["match_id", "chain", "defending_team_name", "defense_won", "third"]], on=keys)
    agg["third_att"] = (agg.third == "attacking_third").astype(int)
    agg["third_mid"] = (agg.third == "middle_third").astype(int)
    agg["free_at_pass"] = pd.Categorical(
        np.where(agg.has_pass, agg.release_free.round().clip(upper=3).astype(int).astype(str), None),
        categories=["0", "1", "2", "3"]).rename_categories(FREE_BINS)
    return agg


def cv_predictions(feats: pd.DataFrame, cols: list) -> np.ndarray:
    """Out-of-fold P(successful press) from a logistic regression, 5 folds by match so no match is in both."""
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    cv = GroupKFold(n_splits=min(5, feats.match_id.nunique()))
    return cross_val_predict(model, feats[cols].to_numpy(float), feats.defense_won.to_numpy(),
                             groups=feats.match_id.to_numpy(), cv=cv, method="predict_proba")[:, 1]


def logistic_table(feats: pd.DataFrame) -> pd.DataFrame:
    """Cross-validated AUC for each feature set."""
    return pd.DataFrame([{"features": name, "chains": len(feats), "n features": len(cols),
                          "CV AUC": roc_auc_score(feats.defense_won, cv_predictions(feats, cols))}
                         for name, cols in FEATURE_SETS.items()])


def outcome_by_free(feats: pd.DataFrame) -> pd.DataFrame:
    g = feats[feats.has_pass].groupby("free_at_pass", observed=True)
    out = g.agg(chains=("defense_won", "size"), successful=("defense_won", "sum"))
    out["unsuccessful"] = out.chains - out.successful
    out["share_successful"] = out.successful / out.chains
    return out.reset_index()


def team_table(feats: pd.DataFrame) -> pd.DataFrame:
    """Per pressing team: success rate (with a 95% CI) and free attackers at the pass, by outcome."""
    g = feats.groupby("defending_team_name")
    out = g.agg(chains=("defense_won", "size"), share_successful=("defense_won", "mean"))
    out["ci95"] = 1.96 * np.sqrt(out.share_successful * (1 - out.share_successful) / out.chains)
    p = feats[feats.has_pass].pivot_table(index="defending_team_name", columns="defense_won",
                                          values="release_free", aggfunc="mean")
    out["free_at_pass_successful"], out["free_at_pass_unsuccessful"] = p[True], p[False]
    return out.sort_values("share_successful").reset_index(names="team")


# ---------------------------------------------------------------- figures

def fig_success_by_free(by_free: pd.DataFrame, out: Path) -> None:
    """100% stacked bars: successful vs unsuccessful presses by free attackers when the pass is played."""
    fig, ax = plt.subplots(figsize=(7, 4.6))
    x = np.arange(len(by_free))
    w, f = by_free.share_successful.to_numpy(), 1 - by_free.share_successful.to_numpy()
    ax.bar(x, w * 100, 0.62, color=WORKED, label=SUCCESS, edgecolor="white", linewidth=2)
    ax.bar(x, f * 100, 0.62, bottom=w * 100, color=FAILED, label=FAIL, edgecolor="white", linewidth=2)
    for xi, wi, fi in zip(x, w, f):
        ax.text(xi, wi * 50, f"{wi:.0%}", ha="center", va="center", color="white", fontweight="bold")
        ax.text(xi, wi * 100 + fi * 50, f"{fi:.0%}", ha="center", va="center", color="white")
    ax.set_xticks(x, [f"{k}\n(n={n:,})" for k, n in zip(by_free.free_at_pass, by_free.chains)])
    ax.set(xlabel="Attackers left free by the matching when the pass is played", ylabel="Share of presses (%)",
           ylim=(0, 100))
    ax.set_title("More free attackers, fewer successful presses")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2)
    fig.subplots_adjust(bottom=0.32)
    fig.text(0.01, 0.01, DEFINITION + "\n" + FREE_RULE, fontsize=7.5, color=INK2, va="bottom")
    fig.savefig(out / "success_by_free_attackers.png")
    plt.close(fig)


def _dot_axes(ax, n_rows: int) -> None:
    """Cleveland dot plot styling: light horizontal guide per row, no vertical grid lines."""
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(-0.7, n_rows - 0.3)
    ax.tick_params(axis="y", length=0)
    ax.spines[["left"]].set_visible(False)


def fig_cleveland_teams(teams: pd.DataFrame, overall: float, out: Path) -> None:
    y = np.arange(len(teams))
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 5.6), sharey=True, gridspec_kw={"wspace": 0.08})

    # left: share of presses that are successful, with 95% CI, sorted
    a.errorbar(teams.share_successful * 100, y, xerr=teams.ci95 * 100, fmt="none", ecolor="#b9b9b9", lw=1.5)
    a.scatter(teams.share_successful * 100, y, s=64, color=WORKED, zorder=3, edgecolor="white", lw=1.5)
    a.axvline(overall * 100, color=INK2, lw=0.8, ls="--")
    a.text(overall * 100, -0.65, f" league {overall:.0%}", color=INK2, fontsize=8.5, va="bottom")
    a.set_yticks(y, [f"{t}  (n={n:,})" for t, n in zip(teams.team, teams.chains)])
    a.set(xlabel="Successful presses (%), with 95% CI")
    a.set_title("Which teams press successfully")
    _dot_axes(a, len(teams))

    # right: free attackers at the pass, successful vs unsuccessful presses, joined per team
    s, u = teams.free_at_pass_successful, teams.free_at_pass_unsuccessful
    b.hlines(y, np.minimum(s, u), np.maximum(s, u), color="#c8c8c8", lw=2, zorder=1)
    b.scatter(s, y, s=64, color=WORKED, zorder=3, edgecolor="white", lw=1.5, label=SUCCESS)
    b.scatter(u, y, s=64, color=FAILED, zorder=3, edgecolor="white", lw=1.5, label=FAIL)
    b.set(xlabel="Attackers left free when the pass is played (mean)")
    b.set_title("Free attackers at the pass")
    _dot_axes(b, len(teams))
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)

    fig.subplots_adjust(bottom=0.24)
    fig.text(0.01, 0.01, DEFINITION + "\n" + FREE_RULE + " Teams are the pressing team; sorted by success rate.",
             fontsize=8.5, color=INK2, va="bottom")
    fig.savefig(out / "cleveland_teams.png")
    plt.close(fig)


def fig_roc(feats: pd.DataFrame, table: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.plot([0, 1], [0, 1], color=BASE, lw=1, ls=":", label="Chance (AUC 0.50)")
    auc = table.set_index("features")["CV AUC"]
    for name, color, lw in [("Context only", BASE, 2), ("Free attackers only", MID, 2),
                            ("Context + free attackers", WORKED, 2.5)]:
        fpr, tpr, _ = roc_curve(feats.defense_won, cv_predictions(feats, FEATURE_SETS[name]))
        ax.plot(fpr, tpr, color=color, lw=lw, label=f"{name} (AUC {auc[name]:.2f})")
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xlabel="False positive rate",
           ylabel="True positive rate")
    ax.set_title("Predicting a successful press: logistic regression ROC", pad=34)
    ax.text(0, 1.012, "Success = SkillCorner pressing_chain_end_type is regain or disruption\n"
            f"{len(feats):,} pressing chains, 5-fold cross-validation grouped by match",
            transform=ax.transAxes, fontsize=8.5, color=INK2, va="bottom")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "roc_curve.png")
    plt.close(fig)


# ---------------------------------------------------------------- entry point

def report(run: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    chains = pd.read_csv(run / "chains.csv.gz")
    frames = pd.read_csv(run / "frames.csv.gz")

    feats = chain_features(frames, chains)
    tables = {
        "summary": pd.DataFrame([{
            "matches": chains.match_id.nunique(), "pressing chains": len(chains),
            "successful presses (regain or disruption)": chains.defense_won.mean(),
            "frames analyzed": len(frames), "free attackers per frame": frames[frames.t >= 0].n_free.mean(),
        }]),
        "outcome_by_free_attackers": outcome_by_free(feats),
        "teams": team_table(feats),
        "logistic_regression_auc": logistic_table(feats),
    }
    pd.set_option("display.width", 200)
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False)
        print(f"\n== {name}\n{df.round(3).to_string(index=False)}")
    fig_success_by_free(tables["outcome_by_free_attackers"], out)
    fig_cleveland_teams(tables["teams"], chains.defense_won.mean(), out)
    fig_roc(feats, tables["logistic_regression_auc"], out)
    print(f"\nsaved tables and figures to {out}")
