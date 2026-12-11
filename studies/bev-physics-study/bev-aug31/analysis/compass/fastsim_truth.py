"""FASTSim's own numbers, the truth the models are compared against.

    python fastsim_truth.py      # needs `pip install fastsim==2.1.5`, Python <= 3.12

FASTSim 2 has no build for this folder's Python, so this runs in its own
environment. It writes results/fastsim_truth.json:

- the steady energy rate of FASTSim's stock 2017 Chevrolet Bolt at each speed
  and grade (explain_pb.py draws it);
- the 28 hill-against-flat cases of evaluate.py's hill test, driven at 1 Hz
  (the README's hill error, and registry_models.py).

Every drive first cruises a flat lead-in, so it starts at speed.
"""

from __future__ import annotations

import json
import pathlib

import fastsim as fsim
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
VEHICLE = 17  # "2017 CHEVROLET Bolt" in FASTSim's vehicle database
LEAD_IN_S = 120
MI_TO_M = 1609.344
MPH_TO_MS = 0.44704


INIT_SOC = 0.5


def drive(
    speed_mph: float,
    grades_pct: list[float],
    link_mi: float | list[float],
    tolerance_ms: float = 0.05,
) -> list[float]:
    """Battery kWh used by the end of each edge, lead-in excluded."""
    v = speed_mph * MPH_TO_MS
    # Where each edge ends, in metres from the start of the route.
    ends = np.cumsum(np.broadcast_to(link_mi, len(grades_pct)) * MI_TO_M)
    route_s = int(np.ceil(ends[-1] / v)) + 1
    seconds = np.arange(LEAD_IN_S + route_s + 1, dtype=float)
    speed = np.full_like(seconds, v)
    speed[:30] = np.linspace(0.0, v, 30)
    # Distance into the route at the middle of each one-second step.
    into = (seconds - LEAD_IN_S - 0.5) * v
    edge = np.searchsorted(ends, into, side="right")
    on_route = (into >= 0) & (edge < len(grades_pct))
    grade = np.zeros_like(seconds)
    grade[on_route] = np.asarray(grades_pct)[edge[on_route]] / 100.0
    cycle = fsim.cycle.Cycle.from_dict(
        {
            "time_s": seconds,
            "mps": speed,
            "grade": grade,
            "road_type": np.zeros_like(seconds),
        }
    ).to_rust()
    sim = fsim.simdrive.RustSimDrive(
        cycle, fsim.vehicle.Vehicle.from_vehdb(VEHICLE).to_rust()
    )
    # Start part-charged: FASTSim's default start leaves little room for regen,
    # and a long descent would fill the battery and stop recovering energy.
    sim.sim_drive(INIT_SOC)
    achieved = np.asarray(sim.mps_ach)
    if np.abs(achieved[LEAD_IN_S:] - v).max() > tolerance_ms:
        raise RuntimeError("the car could not hold the route's speed")
    kwh = np.cumsum(np.asarray(sim.ess_kw_out_ach)) / 3600.0
    travelled = (seconds - LEAD_IN_S) * v
    return [
        float(x)
        for x in np.interp(ends, travelled, kwh) - np.interp(0.0, travelled, kwh)
    ]


SPEEDS_MPH = [float(v) for v in range(10, 71, 5)]
GRADES_PCT = np.arange(-12.0, 12.01, 0.25)


def steady_rate(speed_mph: float, grade_pct: float) -> float:
    """kWh per mile once settled at a speed and grade.

    Taken from the second half-mile: the speed dips briefly where the grade
    starts.
    """
    kwh = drive(speed_mph, [grade_pct] * 10, 0.1, tolerance_ms=1.0)
    return (kwh[-1] - kwh[4]) / 0.5


def main() -> None:
    out: dict = {
        "fastsim": fsim.__version__,
        "vehicle": "2017 CHEVROLET Bolt",
        "steady_kwh_per_mi": {
            "grades_pct": [float(g) for g in GRADES_PCT],
            "speeds": {
                f"{v:g}": [steady_rate(v, float(g)) for g in GRADES_PCT]
                for v in SPEEDS_MPH
            },
        },
    }
    # The hill test from evaluate.py, driven in FASTSim: up and over, minus flat.
    hill = json.loads((HERE / "results" / "hill_route.json").read_text())
    n, link = hill["links_each_way"], hill["link_mi"]
    out["hill_minus_flat_kwh"] = {}
    for cell in hill["rf"]["excess_gge"]:
        speed, grade = (float(x.rstrip("mphct")) for x in cell.split("_"))
        up_down = drive(speed, [grade] * n + [-grade] * n, link)[-1]
        out["hill_minus_flat_kwh"][cell] = (
            up_down - drive(speed, [0.0] * 2 * n, link)[-1]
        )
    with open(HERE / "results" / "fastsim_truth.json", "w") as fh:
        json.dump(out, fh, indent=2)
        fh.write("\n")


if __name__ == "__main__":
    main()
