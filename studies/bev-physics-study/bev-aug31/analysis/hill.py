"""A synthetic out-and-back hill, built identically in both environments.

`physics.build_frame` gives every synthetic link its own single-link journey,
which is the right neutral choice for a sweep but the wrong one here: the whole
point of an out-and-back is that the descent follows the climb *in the same
trip*. A sequence model must see the climb in its lookback window when it is
asked about the descent.

So each hill is one journey of two links — one mile up, then one mile down —
and this module is imported by both `plots.py` (this project's environment) and
`validate_baselines.py` (the routee-powertrain environment) so the two never
drift apart. It depends on numpy and pandas only, deliberately.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MILES_PER_LEG = 1.0
SPEED_MPH = 35.0


def hill_frames(
    speeds_mph: np.ndarray,
    grades_percent: np.ndarray,
    miles_per_leg: float = MILES_PER_LEG,
) -> pd.DataFrame:
    """One journey per (speed, grade): a climb link then the matching descent.

    Columns mirror `physics.build_frame` exactly, so anything that can score a
    sweep frame can score this one. Rows are ordered climb-then-descent within
    each journey, which is the order a lookback window reads.
    """
    speeds_mph = np.asarray(speeds_mph, dtype=float)
    grades_percent = np.asarray(grades_percent, dtype=float)
    speed, grade = (a.ravel() for a in np.meshgrid(speeds_mph, grades_percent, indexing="ij"))

    # Two links per journey: +grade then -grade, at the same speed and length.
    journey = np.repeat(np.arange(len(speed)), 2)
    leg_speed = np.repeat(speed, 2)
    leg_grade = np.empty(2 * len(grade))
    leg_grade[0::2] = grade
    leg_grade[1::2] = -grade

    miles = np.full(leg_grade.shape, float(miles_per_leg))
    hours = np.divide(
        miles, leg_speed, out=np.full(miles.shape, np.nan), where=leg_speed > 0
    )
    seconds = hours * 3600.0
    # The descent starts when the climb ends, so the frame sorts into the right
    # order under this project's `(journey_id, link_start_time)` sort.
    start = np.zeros(len(miles))
    start[1::2] = seconds[0::2]

    return pd.DataFrame(
        {
            "journey_id": journey,
            "road_id": np.arange(len(miles)),
            "miles": miles,
            "speed_mph": leg_speed,
            "grade_percent": leg_grade,
            "grade_dec": leg_grade / 100.0,
            "time_seconds": seconds,
            "link_start_time": start,
            "link_end_time": start + seconds,
            "n_points": np.maximum(np.round(seconds), 1.0),
        }
    )


def leg_masks(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Boolean masks selecting the climb legs and the descent legs."""
    grade = frame["grade_percent"].to_numpy()
    return grade > 0, grade < 0
