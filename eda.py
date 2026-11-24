"""Small exploratory analysis of SkillCorner data for the 2025 NWSL season (via the API).

Run from the repo root:  python3 eda.py [--cached-only]
Prints summaries to the terminal and saves figures and tables to outputs/.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src import skillcorner_api as sc

OUT_DIR = Path(__file__).resolve().parent / "outputs"
EVENT_TYPE_LABELS = {
    "passing_option": "Passing options",
    "player_possession": "Player possessions",
    "on_ball_engagement": "On-ball engagements (pressing)",
    "off_ball_run": "Off-ball runs",
}
PRESSURE_ORDER = ["no_pressure", "low_pressure", "medium_pressure", "high_pressure", "very_high_pressure"]
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 12)


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def save(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT_DIR / name, dpi=120)
    plt.close(fig)
    print(f"  saved outputs/{name}")


def explore_matches(matches: pd.DataFrame) -> None:
    section("MATCHES")
    print(f"{len(matches)} matches, {matches.date_time.min():%Y-%m-%d} to {matches.date_time.max():%Y-%m-%d}\n")
    print(matches[["id", "date_time", "home_team_short_name", "away_team_short_name"]].head().to_string(index=False))

    appearances = pd.concat([matches.home_team_short_name, matches.away_team_short_name]).value_counts()
    print("\nMatches per team:")
    print(appearances.to_string())


def explore_events(events: pd.DataFrame) -> None:
    section("DYNAMIC EVENTS")
    print(f"{len(events):,} events x {events.shape[1]} columns\n")
    print(events[["match_id", "minute_start", "event_type", "player_name", "team_shortname", "x_start", "y_start"]]
          .head().to_string(index=False))

    counts = (events.event_type.map(EVENT_TYPE_LABELS).value_counts()
              .rename_axis("Event type").reset_index(name="Count"))
    print("\nEvents by type:")
    print(counts.to_string(index=False))
    counts.to_csv(OUT_DIR / "event_type_counts.csv", index=False)
    print("  saved outputs/event_type_counts.csv")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(counts["Event type"], counts["Count"], color="tab:blue")
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(lambda x, _: f"{x / 1000:,.0f}k")
    ax.set(xlabel="Number of events", ylabel="",
           title=f"Dynamic events by type ({events.match_id.nunique()} matches)")
    save(fig, "event_types.png")

    poss = events[events.event_type == "player_possession"]
    print("\nHow player possessions end:")
    print(poss.end_type.value_counts(normalize=True).round(3).to_string())

    passes = poss[poss.pass_outcome.notna()].copy()
    passes["completed"] = passes.pass_outcome == "successful"

    by_team = (passes.groupby("team_shortname")
               .agg(passes=("completed", "size"), completion=("completed", "mean"))
               .sort_values("completion", ascending=False))
    print("\nPass completion by team:")
    print(by_team.round(3).to_string())

    by_pressure = (passes.groupby("overall_pressure_start")
                   .agg(passes=("completed", "size"), completion=("completed", "mean"))
                   .reindex(PRESSURE_ORDER))
    print("\nPass completion by pressure on the passer:")
    print(by_pressure.round(3).to_string())

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([p.replace("_pressure", "").replace("_", " ") for p in by_pressure.index],
           by_pressure.completion, color="tab:orange")
    ax.set(ylim=(0.5, 1), ylabel="Pass completion rate", xlabel="Pressure at start of possession",
           title="Pass completion drops as pressure increases")
    save(fig, "completion_by_pressure.png")


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)

    parser = argparse.ArgumentParser(description="Exploratory analysis of the NWSL 2025 SkillCorner data.")
    parser.add_argument("--cached-only", action="store_true",
                        help="only use matches whose dynamic events are already downloaded")
    args = parser.parse_args()

    matches = sc.load_matches()
    ids = sc.cached_match_ids() if args.cached_only else matches.id.tolist()
    frames, unavailable = [], []
    for match_id in ids:
        try:
            frames.append(sc.load_dynamic_events(match_id).assign(match_id=match_id))
        except sc.DataUnavailable:
            unavailable.append(match_id)
    events = pd.concat(frames, ignore_index=True)
    print(f"Using dynamic events for {len(frames)} of {len(matches)} matches "
          f"({len(unavailable)} unavailable from SkillCorner)")

    explore_matches(matches[matches.id.isin(events.match_id.unique())])
    explore_events(events)


if __name__ == "__main__":
    main()
