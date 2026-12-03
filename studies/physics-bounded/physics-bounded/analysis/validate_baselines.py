"""Run `physics.check_physics` against the retrained RF and CNN Bolt models.

Runs in the `routee-powertrain` environment, like `export_baselines.py`:

    cd ~/repos/routee-powertrain
    pixi run -e gpu python <this file> --out <path>

The models are the ones `train_baselines.py` wrote to `analysis/models/`, and
`export_baselines.load_baseline` checks they need no correction of their
output. The sweep frame is fed to them under the column names they were
trained on; each row is its own single-link journey, which is what the CNN's
lookback window sees too.

Writes one JSON blob holding each model's check-by-check report, plus its
predictions over the sweep grid so `plots.py` can draw them against the band.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import physics  # noqa: E402
from export_baselines import MODELS, TARGET, load_baseline  # noqa: E402
from hill import SPEED_MPH as hill_speed, hill_frames  # noqa: E402


def make_predict(model):
    """A `physics.Predict` for a retrained RouteE model."""

    def predict(frame: pd.DataFrame) -> np.ndarray:
        frame = frame.copy()
        frame["grade_pct"] = frame["grade_percent"].astype(np.float32)
        frame["distance_mi"] = frame["miles"].astype(np.float32)
        frame["speed_mph"] = frame["speed_mph"].astype(np.float32)
        frame["trip_id"] = frame["journey_id"]
        gge = model.predict(frame)[TARGET].to_numpy(dtype=np.float64)
        return gge / frame["miles"].to_numpy(dtype=np.float64)

    return predict


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    sp, gm, di = (
        a.ravel()
        for a in np.meshgrid(
            physics.SPEEDS_MPH, physics.GRADES_PCT, physics.DISTANCES_MI, indexing="ij"
        )
    )

    blob: dict[str, dict] = {}
    models = {name: load_baseline(model_id) for name, model_id in MODELS.items()}
    for name, model_id in MODELS.items():
        predict = make_predict(models[name])

        report = physics.check_physics(predict)
        metrics = report.metrics()
        print(f"\n=== {name} ({model_id}) ===", flush=True)
        print(report.format(), flush=True)

        blob[name] = {
            "model_id": model_id,
            "metrics": metrics,
            "checks": [
                {
                    "name": c.name,
                    "n_tested": c.n_tested,
                    "n_violations": c.n_violations,
                    "worst_margin": c.worst_margin,
                    "error": c.error,
                }
                for c in report.checks
            ],
            # The sweep curves themselves, so the comparison figure can draw
            # them against the same band without re-running the models.
            "sweep": {
                "speed_mph": sp.tolist(),
                "grade_percent": gm.tolist(),
                "miles": di.tolist(),
                "flat_rate": predict(
                    physics.build_frame(sp, np.zeros_like(gm), di)
                ).tolist(),
                "climb_rate": predict(physics.build_frame(sp, gm, di)).tolist(),
                "descent_rate": predict(physics.build_frame(sp, -gm, di)).tolist(),
            },
        }

    # -- the out-and-back hill ----------------------------------------------
    #
    # A real two-link trip, not a sweep cell: the descent follows the climb in
    # the same journey, so the CNN's lookback window holds the climb when it is
    # asked about the descent.
    hill_grades = np.linspace(0.0, 10.0, 21)
    hill = hill_frames(np.array([hill_speed]), hill_grades)
    for name in MODELS:
        predict = make_predict(models[name])
        blob[name]["hill"] = {
            "speed_mph": hill_speed,
            "grades": hill_grades.tolist(),
            "grade_percent": hill["grade_percent"].tolist(),
            "miles": hill["miles"].tolist(),
            "rate": predict(hill).tolist(),
        }

    pathlib.Path(args.out).write_text(json.dumps(blob))
    print(f"\nwrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
