"""Tables and figures from a press_model run: does the matching's free-attacker field predict the press?

Validation uses only labels the matching never sees:
- the pressing chain's outcome: regain or disruption (the press worked) vs the attack keeping the ball;
- SkillCorner's passing options: does the attacker get the pass, and how easy is it?

Figures (outputs/press_model/):
- press_outcomes.png   bars: how presses end, and success vs failure by free attackers at the pass
- roc_curve.png        ROC of the logistic regression, with and without the free-attacker features
- risk_over_time.png   free attackers and risk through the press, for successful vs unsuccessful presses
- cleveland_teams.png  Cleveland dot plots by team: success rate, and free attackers at the pass
- cleveland_free_by_third.png  Cleveland dot plot: success rate by free attackers, within each pitch third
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

# reference palette (dataviz skill): worked = slot 1 blue, failed = slot 2 orange, baseline = gray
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


# ---------------------------------------------------------------- tables

def chain_features(frames: pd.DataFrame, chains: pd.DataFrame) -> pd.DataFrame:
    """One row per chain: free-attacker and risk summaries from the first engagement on, plus context."""
    live = frames[frames.t >= 0]
    keys = ["match_id", "chain"]
    agg = live.groupby(keys).agg(
        mean_free=("n_free", "mean"), mean_risk=("risk", "mean"), max_risk=("risk", "max"),
        n_att=("n_att", "mean"), n_def=("n_def", "mean"), coverage=("coverage", "mean")).reset_index()
    rel = live[live.release].groupby(keys).agg(release_free=("n_free", "mean"), release_risk=("risk", "mean"))
    agg = agg.merge(rel.reset_index(), how="left", on=keys)
    agg["has_pass"] = agg.release_free.notna()
    agg = agg.fillna({"release_free": 0, "release_risk": 0})
    team = ["defending_team_name"] if "defending_team_name" in chains else []
    agg = agg.merge(chains[["match_id", "chain", "defense_won", "end_type", "third"] + team], on=keys)
    agg["third_att"] = (agg.third == "attacking_third").astype(int)
    agg["third_mid"] = (agg.third == "middle_third").astype(int)
    agg["free_at_pass"] = pd.Categorical(
        np.where(agg.has_pass, agg.release_free.round().clip(upper=3).astype(int).astype(str), None),
        categories=["0", "1", "2", "3"]).rename_categories(FREE_BINS)
    return agg


def cv_predictions(feats: pd.DataFrame, cols: list) -> np.ndarray:
    """Out-of-fold P(press works) from a logistic regression, 5 folds by match so no match is in both."""
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    cv = GroupKFold(n_splits=min(5, feats.match_id.nunique()))
    return cross_val_predict(model, feats[cols].to_numpy(float), feats.defense_won.to_numpy(),
                             groups=feats.match_id.to_numpy(), cv=cv, method="predict_proba")[:, 1]


def logistic_table(feats: pd.DataFrame) -> pd.DataFrame:
    """Cross-validated AUC for each feature set."""
    return pd.DataFrame([{"features": name, "chains": len(feats), "n features": len(cols),
                          "CV AUC": roc_auc_score(feats.defense_won, cv_predictions(feats, cols))}
                         for name, cols in FEATURE_SETS.items()])


def coefficient_table(feats: pd.DataFrame) -> pd.DataFrame:
    """Standardized coefficients of the full model fitted on every chain. The free-attacker features are
    correlated with each other, so read the signs of single coefficients with care."""
    cols = CONTEXT + FREE
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(feats[cols], feats.defense_won)
    coef = model[-1].coef_[0]
    return pd.DataFrame({"feature": cols, "std coefficient": coef, "odds ratio per sd": np.exp(coef)})


def outcome_by_free(feats: pd.DataFrame) -> pd.DataFrame:
    g = feats[feats.has_pass].groupby("free_at_pass", observed=True)
    out = g.agg(chains=("defense_won", "size"), worked=("defense_won", "sum"))
    out["failed"] = out.chains - out.worked
    out["share_worked"] = out.worked / out.chains
    return out.reset_index()


def pass_table(options: pd.DataFrame) -> pd.DataFrame:
    """Passing options split by whether the matching calls the attacker free."""
    out = options.groupby("free").agg(options=("targeted", "size"), share_targeted=("targeted", "mean"),
                                      mean_xpass=("xpass_completion", "mean"),
                                      share_difficult=("difficult_pass_target", "mean"))
    out["received_if_targeted"] = options[options.targeted].groupby("free").received.mean()
    out.index = out.index.map({True: "free", False: "covered"})
    auc = roc_auc_score(options.targeted, -options.slack)
    return out.reset_index(names="matching says").assign(**{"AUC of slack for gets the pass": auc})


def team_table(feats: pd.DataFrame) -> pd.DataFrame:
    """Per defending team: success rate (with a 95% CI) and free attackers at the pass, by outcome."""
    g = feats.groupby("defending_team_name")
    out = g.agg(chains=("defense_won", "size"), share_successful=("defense_won", "mean"))
    out["ci95"] = 1.96 * np.sqrt(out.share_successful * (1 - out.share_successful) / out.chains)
    p = feats[feats.has_pass].pivot_table(index="defending_team_name", columns="defense_won",
                                          values="release_free", aggfunc="mean")
    out["free_at_pass_successful"], out["free_at_pass_unsuccessful"] = p[True], p[False]
    return out.sort_values("share_successful").reset_index(names="team")


def free_by_third(feats: pd.DataFrame) -> pd.DataFrame:
    """Success rate by free attackers at the pass, within the middle and attacking thirds."""
    f = feats[feats.has_pass & feats.third.isin(["middle_third", "attacking_third"])]
    out = f.groupby(["third", "free_at_pass"], observed=True).agg(chains=("defense_won", "size"),
                                                                  share_successful=("defense_won", "mean"))
    out["ci95"] = 1.96 * np.sqrt(out.share_successful * (1 - out.share_successful) / out.chains)
    return out.reset_index()


def risk_quartiles(feats: pd.DataFrame) -> pd.DataFrame:
    """Share of presses that work, by quarter of mean risk, overall and within each pitch third."""
    rows = []
    for group, sub in [("all", feats)] + [(t, s) for t, s in feats.groupby("third") if len(s) >= 500]:
        q = pd.qcut(sub.mean_risk.rank(method="first"), 4, labels=["1 lowest", "2", "3", "4 highest"])
        out = sub.groupby(q, observed=True).agg(chains=("defense_won", "size"), press_worked=("defense_won", "mean"),
                                                risk_min=("mean_risk", "min"), risk_max=("mean_risk", "max"))
        rows.append(out.reset_index(names="risk_quarter").assign(group=group))
    return pd.concat(rows, ignore_index=True)[["group", "risk_quarter", "chains", "press_worked",
                                               "risk_min", "risk_max"]]


# ---------------------------------------------------------------- figures

def fig_outcomes(feats: pd.DataFrame, by_free: pd.DataFrame, out: Path) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.25]})

    # left: how presses end
    counts = feats.end_type.fillna("none").value_counts()
    labels = ["regain", "disruption", "(empty)\nattack kept the ball"]
    vals = [counts.get("regain", 0), counts.get("disruption", 0), counts.get("none", 0)]
    bars = a.bar(labels, vals, color=[WORKED, WORKED, FAILED], width=0.62)
    a.bar_label(bars, [f"{v:,}\n{v / sum(vals):.0%}" for v in vals], padding=3, fontsize=9, color=INK)
    a.set(ylabel="Pressing chains", ylim=(0, max(vals) * 1.22), xlabel="SkillCorner pressing_chain_end_type")
    a.set_title("How presses end")
    a.grid(axis="x", visible=False)
    a.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=WORKED, label=SUCCESS),
                      plt.Rectangle((0, 0), 1, 1, color=FAILED, label=FAIL)], loc="upper left")

    # right: success vs failure by free attackers at the moment of the pass (100% stacked)
    x = np.arange(len(by_free))
    w, f = by_free.share_worked.to_numpy(), 1 - by_free.share_worked.to_numpy()
    b.bar(x, w * 100, 0.62, color=WORKED, label=SUCCESS, edgecolor="white", linewidth=2)
    b.bar(x, f * 100, 0.62, bottom=w * 100, color=FAILED, label=FAIL, edgecolor="white", linewidth=2)
    for xi, wi, fi in zip(x, w, f):
        b.text(xi, wi * 50, f"{wi:.0%}", ha="center", va="center", color="white", fontweight="bold")
        b.text(xi, wi * 100 + fi * 50, f"{fi:.0%}", ha="center", va="center", color="white")
    b.set_xticks(x, [f"{k}\n(n={n:,})" for k, n in zip(by_free.free_at_pass, by_free.chains)])
    b.set(xlabel="Attackers left free by the matching when the pass is played", ylabel="Share of presses (%)",
          ylim=(0, 100))
    b.set_title("More free attackers, fewer successful presses")
    b.grid(axis="x", visible=False)
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.text(0.01, 0.01, DEFINITION, fontsize=8.5, color=INK2, va="bottom")
    fig.savefig(out / "press_outcomes.png")
    plt.close(fig)


def fig_roc(feats: pd.DataFrame, table: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.plot([0, 1], [0, 1], color=BASE, lw=1, ls=":", label="Chance (AUC 0.50)")
    auc = table.set_index("features")["CV AUC"]
    for name, color, lw in [("Context only", BASE, 2), ("Free attackers only", MID, 2),
                            ("Context + free attackers", WORKED, 2.5)]:
        p = cv_predictions(feats, FEATURE_SETS[name])
        fpr, tpr, _ = roc_curve(feats.defense_won, p)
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


def fig_risk_over_time(frames: pd.DataFrame, chains: pd.DataFrame, out: Path) -> None:
    f = frames.merge(chains[["match_id", "chain", "defense_won"]], on=["match_id", "chain"])
    f = f[(f.t >= -1) & (f.t <= 6)].assign(tb=lambda d: (d.t * 2).round() / 2)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
    for ax, col, ylabel, title in [(axes[0], "n_free", "Free attackers (mean)", "Free attackers"),
                                   (axes[1], "risk", "Risk: summed danger of free attackers", "Risk")]:
        for won, color, label in [(True, WORKED, SUCCESS), (False, FAILED, FAIL)]:
            # mean per chain per time bin first, so long chains don't count more
            s = f[f.defense_won == won].groupby(["match_id", "chain", "tb"])[col].mean().groupby("tb")
            m, se, n = s.mean(), s.std() / np.sqrt(s.count()), s.count()
            keep = n >= 100
            m, se = m[keep], se[keep]
            ax.fill_between(m.index, m - 1.96 * se, m + 1.96 * se, color=color, alpha=0.18, lw=0)
            ax.plot(m.index, m.values, color=color, lw=2, label=label)
            ax.text(m.index[-1] + 0.1, m.values[-1], label, color=INK, fontsize=9, va="center")
        ax.axvline(0, color=INK2, lw=0.8, ls="--")
        ax.text(0.08, ax.get_ylim()[1], "first engagement", fontsize=8, color=INK2, va="top")
        ax.set(xlabel="Seconds since the chain's first engagement", ylabel=ylabel, xlim=(-1, 8.4))
        ax.set_title(title)
    fig.suptitle("Unsuccessful presses leave more, and more dangerous, attackers free (bands: 95% CI)",
                 x=0.01, ha="left", fontsize=11, color=INK2)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.text(0.01, 0.01, DEFINITION + "\nDanger of an attacker: 1 within 6 m of the goal they attack, halving every "
             "24 m. Risk: summed danger of the free attackers.", fontsize=8.5, color=INK2, va="bottom")
    fig.savefig(out / "risk_over_time.png")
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
    fig.text(0.01, 0.01, DEFINITION + "\nTeams are the pressing (defending) team; sorted by success rate.",
             fontsize=8.5, color=INK2, va="bottom")
    fig.savefig(out / "cleveland_teams.png")
    plt.close(fig)


def fig_cleveland_free_by_third(fb: pd.DataFrame, out: Path) -> None:
    thirds = [("middle_third", "Middle third", MID), ("attacking_third", "Attacking third", WORKED)]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    y = np.arange(len(FREE_BINS))
    for k, (third, label, color) in enumerate(thirds):
        d = fb[fb.third == third].set_index("free_at_pass").reindex(FREE_BINS)
        yy = y + (0.14 if k else -0.14)
        ax.errorbar(d.share_successful * 100, yy, xerr=d.ci95 * 100, fmt="none", ecolor=color, alpha=0.35, lw=1.5)
        ax.scatter(d.share_successful * 100, yy, s=64, color=color, zorder=3, edgecolor="white", lw=1.5,
                   label=label)
        for yi, v, c, n in zip(yy, d.share_successful, d.ci95, d.chains):
            if pd.notna(v):
                ax.text((v + c) * 100 + 0.6, yi, f"{v:.0%} (n={int(n):,})", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(y, FREE_BINS)
    ax.invert_yaxis()
    ax.set(xlabel="Successful presses (%), with 95% CI",
           ylabel="Attackers left free\nwhen the pass is played")
    ax.set_title("Fewer free attackers, more successful presses, in both thirds")
    _dot_axes(ax, len(FREE_BINS))
    ax.set_ylim(len(FREE_BINS) - 0.4, -0.6)
    ax.set_xlim(left=24, right=75)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.text(0.01, 0.01, "Successful press: SkillCorner's pressing_chain_end_type is regain or disruption.\n"
             "Defensive-third presses (under 1% of chains) are left out.", fontsize=8.5, color=INK2, va="bottom")
    fig.savefig(out / "cleveland_free_by_third.png")
    plt.close(fig)


# ---------------------------------------------------------------- entry point

def report(run: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    chains = pd.read_csv(run / "chains.csv.gz")
    frames = pd.read_csv(run / "frames.csv.gz")
    options = pd.read_csv(run / "options.csv.gz")

    feats = chain_features(frames, chains)
    tables = {
        "summary": pd.DataFrame([{
            "matches": chains.match_id.nunique(), "pressing chains": len(chains),
            "press worked (regain or disruption)": chains.defense_won.mean(),
            "frames analyzed": len(frames), "passing options": len(options),
            "free attackers per frame": frames[frames.t >= 0].n_free.mean(),
        }]),
        "logistic_regression_auc": logistic_table(feats),
        "logistic_regression_coefficients": coefficient_table(feats),
        "outcome_by_free_attackers": outcome_by_free(feats),
        "pass_level_validation": pass_table(options),
        "risk_quartiles": risk_quartiles(feats),
        "free_attackers_by_third": free_by_third(feats),
    }
    if "defending_team_name" in feats:
        tables["teams"] = team_table(feats)
    pd.set_option("display.width", 200)
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False)
        print(f"\n== {name}\n{df.round(3).to_string(index=False)}")
    fig_outcomes(feats, tables["outcome_by_free_attackers"], out)
    fig_roc(feats, tables["logistic_regression_auc"], out)
    fig_risk_over_time(frames, chains, out)
    if "teams" in tables:
        fig_cleveland_teams(tables["teams"], chains.defense_won.mean(), out)
    fig_cleveland_free_by_third(tables["free_attackers_by_third"], out)
    print(f"\nsaved tables and figures to {out}")
