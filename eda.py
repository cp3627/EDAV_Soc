"""Small exploratory analysis of the SkillCorner open data.

Run from the repo root:  python3 eda.py
Prints summaries to the terminal and saves figures and tables to outputs/.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src import opendata as od

OUT_DIR = Path(__file__).resolve().parent / "outputs"
EVENT_TYPE_LABELS = {
    "passing_option": "Passing options",
    "player_possession": "Player possessions",
    "on_ball_engagement": "On-ball engagements (pressing)",
    "off_ball_run": "Off-ball runs",
}
PRESSURE_ORDER = ["no_pressure", "low_pressure", "medium_pressure", "high_pressure", "very_high_pressure"]
MIN_MATCHES = 5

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
    events.event_type.value_counts().plot.barh(ax=ax, color="tab:blue")
    ax.invert_yaxis()
    ax.set(xlabel="Number of events", ylabel="", title="Dynamic events by type (20 matches)")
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


def explore_physical(physical: pd.DataFrame) -> None:
    section(f"PHYSICAL AGGREGATES (players with >= {MIN_MATCHES} matches)")
    regulars = physical[physical.count_match >= MIN_MATCHES]
    print(f"{len(regulars)} of {len(physical)} player rows\n")

    metrics = {
        "psv99": "top speed (km/h)",
        "total_metersperminute_full_all": "m/min",
        "sprint_count_full_all": "sprints/match",
        "hi_distance_full_all": "high-intensity m/match",
    }
    by_position = regulars.groupby("position_group")[list(metrics)].median().round(1)
    by_position.columns = list(metrics.values())
    print("Median per position group:")
    print(by_position.sort_values("top speed (km/h)", ascending=False).to_string())

    print("\nFastest players (psv99):")
    print(regulars.nlargest(5, "psv99")[["player_short_name", "team_name", "position_group", "count_match", "psv99"]]
          .to_string(index=False))

    order = regulars.groupby("position_group").psv99.median().sort_values().index
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.boxplot([regulars.loc[regulars.position_group == g, "psv99"] for g in order], vert=False)
    ax.set_yticks(range(1, len(order) + 1), order)
    ax.set(xlabel="psv99 top speed (km/h)", title="Top speed by position")
    save(fig, "top_speed_by_position.png")


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)

    matches = od.load_matches()
    events = pd.concat(
        [od.load_dynamic_events(m).assign(match_id=m) for m in matches.id], ignore_index=True
    )
    physical = od.load_aggregates("physical")

    explore_matches(matches)
    explore_events(events)
    explore_physical(physical)


if __name__ == "__main__":
    main()
