"""Test the physics checks themselves, against FASTSim and against the data.

A check that the simulator behind the data fails is not a law of that
simulator, and a check that the data's own averages fail would flag a perfect
model. So the overlay's `validator/physics.py` is run, per vehicle, on two
"models" that must pass:

- ``fastsim``: FASTSim 3 driving the vehicle file at a steady speed and grade,
  the situation a sweep link describes. Needs the `fastsim` package.
- ``data``: the training data's own averages. Links are binned into sweep
  cells (speed, grade, length); each cell's distance-weighted mean rate is
  what a well-fit model predicts there. Cells with fewer than MIN_LINKS links
  are left out, and so are sweep cases without a full flat/climb/descent
  triple. Only the absolute ceiling and floor are judged this way; they are
  what the allowances are calibrated on. The relational checks (climb against
  flat, and so on) are about steady driving, and cell means are not: a climb
  cell at a given average speed holds more links that slow down on the way
  up than a flat cell does, so its mean already contains released kinetic
  energy. FASTSim at steady speed is the test for those.

    python scripts/check_physics.py fastsim --vehicles <fastsim vehicle dir>
    python scripts/check_physics.py data --runs <validate_training_data dir>
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OVERLAY = HERE.parent / "overlay"
sys.path.insert(0, str(OVERLAY / "validator"))
import physics  # noqa: E402

sys.path.insert(0, str(HERE))
from vehicle_constants import DATASETS  # noqa: E402

KWH_PER_GGE = 33.705
MIN_LINKS = 30
DATA_CHECKS = ("absolute_ceiling", "absolute_floor")


def report_dict(report: physics.Report) -> dict:
    return {
        "passed": report.passed,
        "failed": [c.name for c in report.checks if c.failed],
        "checks": {
            c.name: {
                "violation_rate": round(c.violation_rate, 4),
                "worst_margin_gge": c.worst_margin,
                "worst_case": c.worst_case,
            }
            for c in report.checks
        },
        "implied_eta_drive": report.implied_eta_drive,
        "implied_eta_regen": report.implied_eta_regen,
        "flat_mpge": report.flat_mpge,
    }


# ---------------------------------------------------------------------------
# FASTSim
# ---------------------------------------------------------------------------


def fastsim_rates(
    vehicle_file: Path, speeds, grades
) -> dict[tuple[float, float], float]:
    """Settled GGE per mile at each steady (speed, grade), NaN where not measurable.

    What keeps FASTSim 3.1.0 honest here:

    - **The grade it applied is checked.** `Cycle::init` builds `grade_interp`
      as a constant equal to the first second's grade (`all(g != g0)` where
      `any` is meant, drive_cycle.rs), and FASTSim reads that interpolator
      after any trace miss, however small, so a run with a miss silently
      loses its grade. Flat and climbing runs hold their grade from t = 0, so
      the constant is right; every run is rejected (NaN) if the grade FASTSim
      applied over the measured mile differs from the one asked for, or if
      its speed leaves the trace by more than 2%.
    - **Room to regenerate.** A BEV starts at its maximum SOC and can brake
      only as hard as its battery accepts, so a descent from a full battery
      overspeeds. A descent is preceded by a flat lead-in long enough to make
      room for its regen. (Descents do not miss for lack of power.)
    - **No HEV SOC balancing.** It does not converge on a steady cycle, and the
      net target (fuel plus battery energy) counts the battery anyway.
    - **One process per point.** FASTSim segfaults on some HEV points; a crash
      costs that point (NaN), not the vehicle.
    """
    import multiprocessing as mp

    import fastsim as fs

    veh_dict = fs.Vehicle.from_file(str(vehicle_file)).to_dict()
    for pt in veh_dict["pt_type"].values():
        if isinstance(pt, dict) and "sim_params" in pt:
            pt["sim_params"]["balance_soc"] = False
    params = fs.SimParams.default().to_dict()
    params["trace_miss_opts"] = "Allow"
    mass = veh_dict["mass_kilograms"]

    def rate(speed_mph: float, grade_pct: float) -> float:
        v = speed_mph * physics.MPH_TO_MS
        settle_m, measure_m = 0.3 * physics.MI_TO_M, 1.0 * physics.MI_TO_M
        # Flat lead-in: enough driving to use 1.5x what the descent can regen,
        # at no less than 0.2 mi. Rough per-metre flat cost, to size it.
        regen_j = (
            mass * physics.G * max(-grade_pct, 0.0) / 100.0 * (settle_m + measure_m)
        )
        flat_j_per_m = 0.01 * mass * physics.G + 0.5 * 1.2 * 0.8 * v**2 + 300.0 / v
        lead_m = 1.5 * regen_j / flat_j_per_m if grade_pct < 0 else 0.0
        ramp = 60
        n_lead = int(np.ceil(lead_m / v))
        n_on = int(np.ceil((settle_m + measure_m) / v))
        t = np.arange(ramp + n_lead + n_on + 1, dtype=float)
        speed = np.full_like(t, v)
        speed[: ramp + 1] = np.linspace(0.0, v, ramp + 1)
        grade = np.where((t > ramp + n_lead) | (grade_pct >= 0), grade_pct / 100.0, 0.0)
        cycle = fs.Cycle.from_dict(
            {
                "time_seconds": t.tolist(),
                "speed_meters_per_second": speed.tolist(),
                "grade": grade.tolist(),
            }
        )
        veh = fs.Vehicle.from_dict(veh_dict)
        veh.set_save_interval(1)
        sd = fs.SimDrive(veh, cycle, fs.SimParams.from_dict(params))
        try:
            sd.walk()
        except Exception:  # noqa: BLE001 - FASTSim gave up
            return float("nan")
        df = sd.to_dataframe(allow_partial=False)
        if hasattr(df, "to_pandas"):
            df = df.to_pandas()
        ach = df["veh.history.speed_ach_meters_per_second"].to_numpy(dtype=float)
        applied = df["veh.history.grade_curr"].to_numpy(dtype=float)
        if np.max(np.abs(ach - speed)) > 0.02 * v:
            return float("nan")
        energy = np.zeros(len(df))
        for col in df.columns:
            if col.endswith("fc.history.energy_fuel_joules") or col.endswith(
                "res.history.energy_out_chemical_joules"
            ):
                energy = energy + df[col].to_numpy(dtype=float)
        dist = df["veh.history.dist_meters"].to_numpy(dtype=float)
        start_m = dist[ramp + n_lead] + settle_m
        i0 = int(np.searchsorted(dist, start_m))
        if np.max(np.abs(applied[i0:] - grade_pct / 100.0)) > 1e-9:
            return float("nan")
        miles = (dist[-1] - dist[i0]) / physics.MI_TO_M
        return (energy[-1] - energy[i0]) / physics.J_PER_GGE / miles

    def isolated(speed_mph: float, grade_pct: float) -> float:
        reader, writer = mp.get_context("fork").Pipe(duplex=False)

        def child() -> None:
            writer.send(rate(speed_mph, grade_pct))

        proc = mp.get_context("fork").Process(target=child)
        proc.start()
        proc.join()
        return reader.recv() if proc.exitcode == 0 and reader.poll() else float("nan")

    return {(float(s), float(g)): isolated(s, g) for s in speeds for g in grades}


def run_fastsim(vehicle_dir: Path, only: list[str] | None = None) -> dict:
    results = {}
    signed = np.concatenate([-physics.GRADES_PCT[::-1], [0.0], physics.GRADES_PCT])
    for dataset, name in DATASETS.items():
        if only and dataset not in only:
            continue
        vehicle = physics.load_vehicle(dataset, OVERLAY / "vehicles.toml")
        rates = fastsim_rates(vehicle_dir / f"{name}.yaml", physics.SPEEDS_MPH, signed)
        report, cases = score_rates(vehicle, rates, physics.CHECKS)
        unreachable = sum(np.isnan(r) for r in rates.values())
        print(
            f"\n{dataset}: {cases} sweep cases scored; {unreachable} of {len(rates)} "
            "(speed, grade) points unreachable"
        )
        print(report.format())
        results[dataset] = report_dict(report) | {
            "cases": cases,
            "unreachable": unreachable,
        }
    return results


def score_rates(vehicle, rates, which) -> tuple[physics.Report, int]:
    """Run `physics._checks` on the sweep cases with a full flat/climb/descent triple.

    `rates` maps (speed, signed grade) or (speed, signed grade, distance) to a
    rate in GGE per mile; NaN or missing means no value.
    """
    sp, gm, di = (
        a.ravel()
        for a in np.meshgrid(
            physics.SPEEDS_MPH, physics.GRADES_PCT, physics.DISTANCES_MI, indexing="ij"
        )
    )
    keyed_by_distance = len(next(iter(rates))) == 3

    def get(sign: float) -> np.ndarray:
        out = []
        for s, g, d in zip(sp, gm, di):
            key = (s, sign * g if sign else 0.0) + ((d,) if keyed_by_distance else ())
            out.append(rates.get(key, np.nan))
        return np.array(out, dtype=float)

    flat, climb, descent = get(0.0), get(1.0), get(-1.0)
    full = np.isfinite(flat) & np.isfinite(climb) & np.isfinite(descent)
    sp, gm, di = sp[full], gm[full], di[full]
    names = {n for n, _ in which}
    checks = [
        c
        for c in physics._checks(
            vehicle, sp, gm, di, flat[full] * di, climb[full] * di, descent[full] * di
        )
        if c.name in names
    ]
    return physics.Report(vehicle=vehicle, checks=checks), int(full.sum())


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

SPEED_HALF_WIDTH = 2.5
GRADE_EDGES = np.array([0.25, 0.75, 1.5, 2.5, 3.5, 5.0, 7.0, 9.0, 11.0])
"""Edges of |grade| bins: below 0.25 is flat, then one bin per sweep grade."""
DISTANCE_EDGES = np.array([0.005, 0.03, 0.075, 0.175, 0.375, 0.6])
"""One bin per sweep distance up to 0.5 mi, the most the data reaches."""


def load_links(runs: Path, dataset: str, max_files: int) -> pd.DataFrame:
    files = sorted(
        glob.glob(str(runs / "*" / "training_ready" / dataset / "part_*.parquet"))
    )
    if not files:
        raise FileNotFoundError(f"no training data for {dataset} under {runs}")
    df = pd.concat([pd.read_parquet(f) for f in files[:max_files]], ignore_index=True)
    energy = np.zeros(len(df))
    if "fuel_gge" in df:
        energy += df["fuel_gge"].to_numpy()
    if "electric_kwh" in df:
        energy += df["electric_kwh"].to_numpy() / KWH_PER_GGE
    return pd.DataFrame(
        {
            "speed_mph": df["speed_mph"].to_numpy(),
            "grade_pct": df["grade_pct"].to_numpy(),
            "miles": df["distance_mi"].to_numpy(),
            "energy_gge": energy,
        }
    )


def cell_means(links: pd.DataFrame) -> pd.Series:
    """Distance-weighted mean rate per (speed, signed grade, distance) cell."""
    s_idx = np.abs(links["speed_mph"].to_numpy()[:, None] - physics.SPEEDS_MPH).argmin(
        1
    )
    s_ok = (
        np.abs(links["speed_mph"].to_numpy() - physics.SPEEDS_MPH[s_idx])
        <= SPEED_HALF_WIDTH
    )
    g = links["grade_pct"].to_numpy()
    g_bin = np.searchsorted(GRADE_EDGES, np.abs(g))  # 0 is flat
    g_ok = g_bin < len(GRADE_EDGES)
    g_val = np.where(
        g_bin == 0, 0.0, np.sign(g) * physics.GRADES_PCT[np.clip(g_bin - 1, 0, 7)]
    )
    d_bin = np.searchsorted(DISTANCE_EDGES, links["miles"].to_numpy()) - 1
    d_ok = (d_bin >= 0) & (d_bin < len(DISTANCE_EDGES) - 1)
    keep = s_ok & g_ok & d_ok
    cells = pd.DataFrame(
        {
            "speed": physics.SPEEDS_MPH[s_idx][keep],
            "grade": g_val[keep],
            "dist": physics.DISTANCES_MI[np.clip(d_bin, 0, 9)][keep],
            "energy": links["energy_gge"].to_numpy()[keep],
            "miles": links["miles"].to_numpy()[keep],
        }
    )
    grouped = cells.groupby(["speed", "grade", "dist"])
    agg = grouped.agg(
        n=("energy", "size"), energy=("energy", "sum"), miles=("miles", "sum")
    )
    agg = agg[agg["n"] >= MIN_LINKS]
    return agg["energy"] / agg["miles"]


def run_data(runs: Path, max_files: int) -> dict:
    results = {}
    which = [c for c in physics.CHECKS if c[0] in DATA_CHECKS]
    for dataset in DATASETS:
        vehicle = physics.load_vehicle(dataset, OVERLAY / "vehicles.toml")
        rates = cell_means(load_links(runs, dataset, max_files)).to_dict()
        report, cases = score_rates(vehicle, rates, which)
        print(f"\n{dataset}: {cases} complete sweep cases from the data")
        print(report.format())
        results[dataset] = report_dict(report) | {"cases": cases}
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    f = sub.add_parser("fastsim")
    f.add_argument("--vehicles", type=Path, required=True)
    f.add_argument("--only", nargs="*", help="dataset ids (default: all)")
    d = sub.add_parser("data")
    d.add_argument("--runs", type=Path, required=True)
    d.add_argument("--max-files", type=int, default=2)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.mode == "fastsim":
        results = run_fastsim(args.vehicles, args.only)
    else:
        results = run_data(args.runs, args.max_files)
    if args.out:
        args.out.write_text(json.dumps(results, indent=2, default=float) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
