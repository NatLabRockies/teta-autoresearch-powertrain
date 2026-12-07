"""The session's physics checks, with three of them corrected.

The session's `physics.py` treats the drivetrain as having one efficiency, its
peak. The simulator behind the training data does not: its motor runs from
0.84 efficient at light load to 0.95 at its best. Driven through the session's
checks, FASTSim itself fails two of them (see physics_fastsim.py). A check the
simulator fails is not a law, so this module replaces those two, and a third
that only passed because of its allowances:

- `round_trip_convexity` -> `hill_round_trip`. A hill and its return leg need
  the same work at the wheels as flat ground, or more if the descent brakes.
  The hill can still cost less at the battery, because the climb does that
  work at a better efficiency than a light flat cruise. The most it can save is
  the gap between the worst and best efficiency, so the pair must cost at least
  ETA_DRIVE_MIN / ETA_DRIVE of the flat pair (88%).
- `regen_ceiling`. A descent also sheds the efficiency penalty the flat cruise
  was paying, so the most it can save is larger by
  resistance * (1 / ETA_DRIVE_MIN - 1 / ETA_DRIVE).
- `absolute_ceiling`. The most a link can demand is its work at the *worst*
  efficiency, not the best.

The other six are unchanged, and are true whatever the efficiency curve looks
like as long as drivetrain losses do not fall as load rises: finite,
flat_energy_positive, monotone_in_grade, energy_grows_with_distance,
climb_floor and absolute_floor.

`physics.py` is the record of what the session was held to and is not edited.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parent.parent / "physics-bounded")
)
import physics as base  # noqa: E402

ETA_MOTOR_MIN = 0.84
"""Bottom of `pt_type.BEV.em.eff_interp_achieved`, which runs 0.84 to 0.95."""

ETA_DRIVE_MIN = base.ETA_RES * ETA_MOTOR_MIN * base.ETA_TRANSMISSION
"""Worst-case battery-to-wheel efficiency, 0.811."""

ROUND_TRIP_FLOOR = ETA_DRIVE_MIN / base.ETA_DRIVE
"""A hill and its return leg cost at least this share of the same flat ground."""

REVISED = ("hill_round_trip", "regen_ceiling", "absolute_ceiling")


def check_physics(predict: base.Predict) -> base.Report:
    """`physics.check_physics`, with the three corrected checks swapped in."""
    report = base.check_physics(predict)
    if any(c.error for c in report.checks):
        return report

    sp, gm, di = (
        a.ravel()
        for a in np.meshgrid(
            base.SPEEDS_MPH, base.GRADES_PCT, base.DISTANCES_MI, indexing="ij"
        )
    )
    flat = base._score(predict, base.build_frame(sp, np.zeros_like(gm), di))
    climb = base._score(predict, base.build_frame(sp, gm, di))
    descent = base._score(predict, base.build_frame(sp, -gm, di))
    context = {"speed_mph": sp, "grade_pct": gm, "distance_mi": di}
    tiled = {k: np.tile(v, 3) for k, v in context.items()}

    metres = di * base.MI_TO_M
    velocity = sp * base.MPH_TO_MS
    potential = base.MASS_KG * base.G * metres * gm / 100.0 / base.J_PER_GGE
    transient = (
        base.TRANSIENT_KINETIC_MULTIPLE
        * 0.5
        * base.EFFECTIVE_MASS_KG
        * velocity**2
        / base.J_PER_GGE
    )
    resistance = (
        (
            base.CRR * base.MASS_KG * base.G
            + 0.5 * base.AIR_DENSITY * base.CDA_M2 * velocity**2
        )
        * metres
        / base.J_PER_GGE
    )
    accessory = base.ACCESSORY_WATTS * metres / velocity / base.J_PER_GGE

    hill_round_trip = base._check(
        "hill_round_trip",
        "a hill and its return leg cannot cost less than "
        f"{ROUND_TRIP_FLOOR:.0%} of the same flat ground",
        climb + descent - ROUND_TRIP_FLOOR * 2 * flat,
        context,
    )

    recoverable = np.minimum(resistance, potential)
    max_saving = (
        recoverable / base.ETA_DRIVE
        + base.ETA_REGEN * (potential - recoverable)
        + resistance * (1.0 / ETA_DRIVE_MIN - 1.0 / base.ETA_DRIVE)
    )
    regen_ceiling = base._check(
        "regen_ceiling",
        "a descent cannot save more than the hill holds plus the flat cruise's "
        "efficiency penalty",
        max_saving - (flat - descent),
        context,
    )

    signed = np.concatenate([np.zeros_like(potential), potential, -potential])
    ceiling = (
        np.maximum(signed, 0.0) + np.tile(transient, 3) + np.tile(resistance, 3)
    ) / ETA_DRIVE_MIN + np.tile(accessory, 3)
    absolute_ceiling = base._check(
        "absolute_ceiling",
        "prediction exceeds the energy the link could possibly demand",
        ceiling - np.concatenate([flat, climb, descent]),
        tiled,
    )

    swap = {
        "round_trip_convexity": hill_round_trip,
        "regen_ceiling": regen_ceiling,
        "absolute_ceiling": absolute_ceiling,
    }
    report.checks = [swap.get(c.name, c) for c in report.checks]
    return report
