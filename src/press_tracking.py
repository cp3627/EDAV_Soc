"""Fast access to the tracking frames a pressing analysis needs, with smoothed velocities.

load_tracking() in skillcorner_data parses all ~55,000 frames of a match into nested pandas columns. Here
we stream the gzipped JSONL once and keep only the frames we ask for, as numpy arrays.
"""

import json
from dataclasses import dataclass

import numpy as np

from src import skillcorner_data as sc

FPS = 10
VEL_HALF_WINDOW = 2  # velocity from positions 2 frames before and after (0.4 s), central difference


@dataclass
class Frame:
    frame: int
    period: int
    ball: np.ndarray        # (x, y), NaN if missing
    ball_z: float
    possession_id: int      # SkillCorner's player in possession, -1 if none
    ids: np.ndarray         # player ids
    xy: np.ndarray          # (n, 2) meters, (0, 0) at the pitch center
    detected: np.ndarray    # bool, camera-detected rather than extrapolated
    v: np.ndarray = None    # (n, 2) m/s, filled by add_velocities


def load_frames(match_id: int, wanted: set[int]) -> dict[int, Frame]:
    """Frames in ``wanted`` (and the frames around them needed for velocities)."""
    need = {f + k for f in wanted for k in range(-VEL_HALF_WINDOW, VEL_HALF_WINDOW + 1)}
    last = max(need)
    frames = {}
    with sc._open(sc.match_path(match_id, "tracking_extrapolated.jsonl")) as fh:
        for line in fh:
            # cheap pre-check on the frame number before parsing the whole line
            row = None
            if line.startswith(b'{"frame":'):
                f = int(line[9:24].split(b",", 1)[0])
            else:  # other key order: parse the whole line
                row = json.loads(line)
                f = row["frame"]
            if f > last:
                break
            if f not in need:
                continue
            row = row or json.loads(line)
            pd_ = row["player_data"]
            if not pd_ or row["period"] is None:
                continue
            ball = row["ball_data"] or {}
            frames[f] = Frame(
                frame=f,
                period=int(row["period"]),
                ball=np.array([ball.get("x") if ball.get("x") is not None else np.nan,
                               ball.get("y") if ball.get("y") is not None else np.nan]),
                ball_z=ball.get("z") or 0.0,
                possession_id=(row.get("possession") or {}).get("player_id") or -1,
                ids=np.array([p["player_id"] for p in pd_]),
                xy=np.array([[p["x"], p["y"]] for p in pd_], dtype=float),
                detected=np.array([bool(p.get("is_detected")) for p in pd_]),
            )
    add_velocities(frames)
    return frames


def add_velocities(frames: dict[int, Frame]) -> None:
    """Central-difference velocity per player, falling back to one-sided differences at gaps."""
    for f, fr in frames.items():
        fr.v = np.zeros_like(fr.xy)
        before = frames.get(f - VEL_HALF_WINDOW) or frames.get(f - 1)
        after = frames.get(f + VEL_HALF_WINDOW) or frames.get(f + 1)
        for nb_before, nb_after in [(before, after), (None, after), (before, None)]:
            a = nb_after or fr
            b = nb_before or fr
            if a is b or a.period != b.period:
                continue
            dt = (a.frame - b.frame) / FPS
            pos_a = dict(zip(a.ids, a.xy))
            pos_b = dict(zip(b.ids, b.xy))
            for k, pid in enumerate(fr.ids):
                if pid in pos_a and pid in pos_b and not fr.v[k].any():
                    fr.v[k] = (pos_a[pid] - pos_b[pid]) / dt
            break
