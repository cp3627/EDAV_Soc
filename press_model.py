"""Pressing as a flow problem: run the matching, jump and min-cost flow models on every pressing chain.

Run from the repo root:
    python3 press_model.py run                 # every match in the zip -> data/press_model/*.csv.gz
    python3 press_model.py run --matches 3     # quick test on the first 3 matches
    python3 press_model.py report              # tables and figures -> outputs/press_model/

To use SkillCorner's public A-League data instead of the NWSL zip (see scripts/build_opendata_zip.py):
    EDAV_SOC_DATA_ZIP=data/skillcorner_opendata.zip python3 press_model.py run --competition-edition 870
"""

import argparse
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from src import press_episodes as pe
from src import press_flow as pf
from src import skillcorner_data as sc

ROOT = Path(__file__).resolve().parent
RUN_DIR = ROOT / "data" / "press_model"
TABLES = ["chains", "frames", "options", "pressers"]


def _one(args):
    match_id, params = args
    t0 = time.time()
    try:
        out = pe.run_match(match_id, params)
    except (sc.DataUnavailable, sc.DataMissing) as e:
        return match_id, None, f"skipped ({type(e).__name__})"
    return match_id, out, f"{len(out[0])} chains in {time.time() - t0:.0f}s"


def run(args) -> None:
    params = pf.Params(**{k: getattr(args, k) for k in ("tau", "radius_att", "radius_def", "v_max", "t_react",
                                                        "press_radius", "press_closing", "press_reach", "pass_speed",
                                                        "control_time")}, free_rule=args.free_rule)
    ids = sc.available_match_ids(args.competition_edition)
    if args.matches:
        ids = ids[: args.matches]
    print(f"{len(ids)} matches, {params}")
    results = {t: [] for t in TABLES}
    # spawn, not fork: forked workers would share the parent's open zip file and corrupt each other's reads
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for match_id, out, msg in pool.map(_one, [(m, params) for m in ids]):
            print(f"  {match_id}: {msg}", flush=True)
            if out is not None:
                for t, df in zip(TABLES, out):
                    results[t].append(df)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for t in TABLES:
        pd.concat(results[t], ignore_index=True).to_csv(out_dir / f"{t}.csv.gz", index=False)
    print(f"saved {', '.join(TABLES)} to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the models on every pressing chain")
    r.add_argument("--competition-edition", type=int, default=sc.DEFAULT_COMPETITION_EDITION)
    r.add_argument("--matches", type=int, help="only the first N matches")
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--out", default=str(RUN_DIR))
    for name, value in vars(pf.Params()).items():
        if isinstance(value, float) and name not in ("double_min_danger", "cover_reward", "double_reward"):
            r.add_argument(f"--{name.replace('_', '-')}", type=float, default=value)
    r.add_argument("--free-rule", choices=["ball", "tau"], default=pf.Params().free_rule)
    rep = sub.add_parser("report", help="tables and figures from a run")
    rep.add_argument("--run", default=str(RUN_DIR))
    rep.add_argument("--out", default=str(ROOT / "outputs" / "press_model"))
    args = parser.parse_args()
    if args.cmd == "run":
        run(args)
    else:
        from src import press_report
        press_report.report(Path(args.run), Path(args.out))
        draw_slide_figures(Path(args.run), Path(args.out))


def draw_slide_figures(run_dir: Path, out: Path) -> None:
    """The flow network diagram and the three-model example frame (reads tracking from the data zip)."""
    from src import press_plot as pp
    pp.draw_network(out / "flow_network.png")
    try:
        ex = pp.pick_example(run_dir)
        chains = pd.read_csv(run_dir / "chains.csv.gz")
        team = chains[(chains.match_id == ex.match_id) & (chains.chain == ex.chain)].defending_team.iloc[0]
        titles = {"matching": "1-to-1 matching", "flow": "Flow: double teams",
                  "flow_shadow": "Flow: double teams + shadows"}
        pp.draw_frame(int(ex.match_id), int(ex.frame), int(team), out / "example_frame.png",
                      models=("matching", "flow", "flow_shadow"), titles=titles)
        print(f"example frame: match {ex.match_id}, frame {ex.frame} -> {out / 'example_frame.png'}")
    except (IndexError, FileNotFoundError, sc.DataUnavailable, sc.DataMissing) as e:
        print(f"skipped the example frame ({type(e).__name__}: {e})")


if __name__ == "__main__":
    main()
