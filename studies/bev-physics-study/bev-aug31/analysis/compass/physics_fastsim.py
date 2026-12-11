"""Run FASTSim itself through the physics checks.

    python physics_fastsim.py      # in the FASTSim environment, see fastsim_truth.py

A check the simulator fails is not a law of the simulator. The "model" here is
FASTSim's stock 2017 Bolt driven at a steady speed and grade, which is what a
synthetic sweep link describes. Steady driving costs the same per mile at any
length, so each (speed, grade) is simulated once.

Writes results/physics_fastsim.json.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd

import physics_checks
import fastsim_truth
from physics_checks import base

HERE = pathlib.Path(__file__).resolve().parent
_rate: dict[tuple[float, float], float] = {}


def predict(frame: pd.DataFrame) -> np.ndarray:
    """GGE per mile for each sweep link."""
    out = np.empty(len(frame))
    for i, (speed, grade) in enumerate(
        zip(frame["speed_mph"].to_numpy(), frame["grade_percent"].to_numpy())
    ):
        key = (float(speed), float(grade))
        if key not in _rate:
            # The second half-mile only: the speed dips briefly where the grade
            # starts, and the rate wanted here is the settled one.
            kwh = fastsim_truth.drive(key[0], [key[1]] * 10, 0.1, tolerance_ms=0.5)
            _rate[key] = (kwh[-1] - kwh[4]) / 0.5 / base.KWH_PER_GGE
        out[i] = _rate[key]
    return out


def summarize(report) -> dict:
    return {
        "checks_failed": sum(c.failed for c in report.checks),
        "checks": {
            c.name: {
                "violation_rate": c.violation_rate,
                "worst_margin_gge": c.worst_margin,
                "worst_case": c.worst_case,
            }
            for c in report.checks
        },
    }


def main() -> None:
    out = {
        "vehicle": "FASTSim 2.1.5, 2017 CHEVROLET Bolt, steady speed and grade",
        "session_checks": summarize(base.check_physics(predict)),
        "revised_checks": summarize(physics_checks.check_physics(predict)),
    }
    for which in ("session_checks", "revised_checks"):
        print(which, "failed", out[which]["checks_failed"])
        for name, c in out[which]["checks"].items():
            print(
                f"  {name:28s} {100 * c['violation_rate']:5.1f}%  worst {c['worst_margin_gge']}  {c['worst_case']}"
            )
    with open(HERE / "results" / "physics_fastsim.json", "w") as fh:
        json.dump(out, fh, indent=2)
        fh.write("\n")


if __name__ == "__main__":
    main()
