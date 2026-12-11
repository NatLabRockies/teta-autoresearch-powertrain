"""The published 2017 Bolt models from the routee-powertrain registry, scored here.

    cd ../../../../../../routee-powertrain
    pixi run python ../teta-autoresearch-powertrain/studies/bev-physics-study/bev-aug31/analysis/compass/registry_models.py

Runs in routee-powertrain's own environment, which can load registry models
and also has everything this folder's evaluation needs. Run evaluate.py and
fastsim_truth.py first: this reads results/accuracy.json, results/physics.json
and results/fastsim_truth.json to put our models alongside.

Five models are published for the 2017 Bolt that this data can feed:

- random forests with no lookback: `rf_base_fe510e40` (speed, grade and
  distance) and `rf_base_d8b7ef3c` (the same, plus link time, sinuosity and
  bearing change);
- CNNs that look back over five links in the same trip: `cnn_base_67ae9982`
  (speed and distance), `cnn_base_fe510e40` and `cnn_base_d8b7ef3c` (the two
  feature sets above).

For the physics checks, a CNN's ``cruise`` case puts five identical links in
front of the one scored, so its whole lookback is steady driving.

Each is scored as `Model.predict` returns it, divided by its real-world
adjustment factor (1.3958): the data here is FASTSim's, which the factor is
meant to correct away from. That keeps the published output guardrail, which
clips each link to its physical ceiling.

routee-powertrain does not compute sinuosity or bearing change itself. They are
computed here as in routee-autoresearch's feature pipeline: road length over
chord, and the change in chord bearing from the previous link. If the
published model was trained on a different definition, its error here is
pessimistic; `bearing_change_zero` shows how much that feature matters.

Writes results/registry_models.json.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd
import shapely

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common as C  # noqa: E402
import evaluate as E  # noqa: E402
import routee.powertrain as pt  # noqa: E402
from common import physics  # noqa: E402

PUBLISHED = {
    "reg3": "chevrolet/bolt_bev/2017/rf_base_fe510e40/v1",
    "reg6": "chevrolet/bolt_bev/2017/rf_base_d8b7ef3c/v1",
    "cnn2": "chevrolet/bolt_bev/2017/cnn_base_67ae9982/v1",
    "cnn3": "chevrolet/bolt_bev/2017/cnn_base_fe510e40/v1",
    "cnn6": "chevrolet/bolt_bev/2017/cnn_base_d8b7ef3c/v1",
}
NAMES = {
    "reg3": "Registry RF (speed, grade, distance)",
    "reg6": "Registry RF (+ time, sinuosity, bearing)",
    "cnn2": "Registry CNN (speed, distance)",
    "cnn3": "Registry CNN (speed, grade, distance)",
    "cnn6": "Registry CNN (+ time, sinuosity, bearing)",
}
MILES_PER_DEG = 69.0934


def geometry_features(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Sinuosity and absolute bearing change from the previous link, per row."""
    if "geometry" not in df.columns:
        n = len(df)
        return np.ones(n), np.zeros(n)
    geoms = shapely.from_wkb(df["geometry"].to_numpy())
    start, end = shapely.get_point(geoms, 0), shapely.get_point(geoms, -1)
    lat = np.radians(0.5 * (shapely.get_y(start) + shapely.get_y(end)))
    dx = (shapely.get_x(end) - shapely.get_x(start)) * np.cos(lat) * MILES_PER_DEG
    dy = (shapely.get_y(end) - shapely.get_y(start)) * MILES_PER_DEG
    chord = np.hypot(dx, dy)
    sinuosity = np.where(
        chord > 1e-6, df["miles"].to_numpy() / np.maximum(chord, 1e-6), 1.0
    )
    bearing = pd.Series(np.degrees(np.arctan2(dx, dy)), index=df.index)
    previous = bearing.groupby(df["journey_id"], sort=False).shift(1)
    delta = ((bearing - previous + 180.0) % 360.0 - 180.0).abs().fillna(0.0)
    return np.maximum(sinuosity, 1.0), delta.to_numpy()


class Published:
    """A registry model with this folder's `predict(df) -> GGE per mile`."""

    def __init__(self, path: str, bearing_change_zero: bool = False) -> None:
        self.model = pt.load_model(path)
        self.factor = self.model.metadata.config.real_world_adjustment_factor
        self.bearing_change_zero = bearing_change_zero
        self.lookback = self.model.estimator.input_spec.lookback

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        miles = df["miles"].to_numpy(float)
        speed = df["speed_mph"].to_numpy(float)
        seconds = (
            df["time_seconds"].to_numpy(float)
            if "time_seconds" in df.columns
            else miles / np.maximum(speed, 1e-6) * 3600.0
        )
        sinuosity, bearing = geometry_features(df)
        if self.bearing_change_zero:
            bearing = np.zeros_like(bearing)
        links = pd.DataFrame(
            {
                "speed_mph": speed,
                "grade_pct": df["grade_percent"].to_numpy(float),
                "distance_mi": miles,
                "link_time": seconds,
                "link_sinuosity": sinuosity,
                "link_abs_bearing_delta": bearing,
                # The CNNs read the links before this one within a trip.
                "trip_id": df["journey_id"].to_numpy()
                if "journey_id" in df.columns
                else np.arange(len(df)),
            }
        )
        kwh = self.model.predict(links)["electric_kwh"].to_numpy(float) / self.factor
        return kwh / miles / C.KWH_PER_GGE


def sweep_predict(model: Published, convention: str):
    """Like evaluate.make_sweep_predict, with a full lookback of steady cruise.

    - ``start``: each link is its own trip, so a CNN sees only padding behind it.
    - ``cruise``: each link follows as many identical links as the model looks
      back over, i.e. steady driving partway through a trip.
    """

    def predict(frame: pd.DataFrame) -> np.ndarray:
        sp, gr, mi = (
            frame[c].to_numpy(float) for c in ("speed_mph", "grade_percent", "miles")
        )
        reps = 1 if convention == "start" else model.lookback + 1
        journeys = physics.build_frame(
            np.repeat(sp, reps), np.repeat(gr, reps), np.repeat(mi, reps)
        )
        journeys["journey_id"] = np.repeat(np.arange(len(mi)), reps)
        return model.predict(journeys)[np.arange(len(mi)) * reps + reps - 1]

    return predict


def hill_error_wh(hill: dict, fastsim: dict) -> float:
    """RMS gap to FASTSim of hill-minus-flat energy, over the 28 hill cases."""
    gaps = [
        hill["excess_gge"][cell] * C.KWH_PER_GGE - fastsim[cell] for cell in fastsim
    ]
    return float(1000 * np.sqrt(np.mean(np.square(gaps))))


def main() -> None:
    df = C.load_data()
    test = df[df["is_test"]].reset_index(drop=True)
    published = {k: Published(p) for k, p in PUBLISHED.items()}
    published["reg6_bearing_change_zero"] = Published(PUBLISHED["reg6"], True)

    print("predicting held-out journeys", flush=True)
    preds = {k: m.predict(test) for k, m in published.items()}
    acc = E.accuracy(test, preds)
    y = test[C.TARGET].to_numpy() * test["miles"].to_numpy() * C.KWH_PER_GGE
    for k, p in preds.items():
        acc[k]["link_rmse_kwh"] = float(
            np.sqrt(np.mean((p * test["miles"].to_numpy() * C.KWH_PER_GGE - y) ** 2))
        )
        acc[k]["total_energy_bias_pct"] = float(
            100
            * ((p * test["miles"]).sum() / (test[C.TARGET] * test["miles"]).sum() - 1)
        )
        print(f"  {k}: {acc[k]}", flush=True)

    print("physics checks", flush=True)
    phys = {}
    E.make_sweep_predict = sweep_predict
    for k in PUBLISHED:
        phys[k] = {c: E.physics_summary(published[k], c) for c in E.CONVENTIONS}
        for c in E.CONVENTIONS:
            r = phys[k][c]
            print(f"  {k} {c}: failed {r['checks_failed']}/9", flush=True)

    print("hill routes", flush=True)
    hill = E.hill_route_test({k: published[k] for k in PUBLISHED})
    fastsim = json.loads((C.RESULTS_DIR / "fastsim_truth.json").read_text())[
        "hill_minus_flat_kwh"
    ]
    ours_hill = json.loads((C.RESULTS_DIR / "hill_route.json").read_text())
    hill_error = {k: hill_error_wh(hill[k], fastsim) for k in PUBLISHED}
    hill_error |= {k: hill_error_wh(ours_hill[k], fastsim) for k in ("rf", "dg", "pbl")}
    print(f"  hill error vs FASTSim (Wh): {hill_error}", flush=True)

    with open(C.RESULTS_DIR / "registry_models.json", "w") as fh:
        json.dump(
            {
                "models": PUBLISHED,
                "names": NAMES,
                "real_world_adjustment_factor": published["reg3"].factor,
                "accuracy": acc,
                "physics": phys,
                "hill": {k: hill[k] for k in PUBLISHED},
                "hill_error_wh": hill_error,
            },
            fh,
            indent=2,
        )
        fh.write("\n")


if __name__ == "__main__":
    main()
