"""Score the three trained models: accuracy, physics, a hill route, and speed.

    pixi run python evaluate.py

Writes results/{accuracy,physics,hill_route,inference}.json, which the README
quotes, and results/predictions.parquet (not committed), which plots.py reads.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

import common as C
import models as M
import physics_checks
from common import physics

CONVENTIONS = ("start", "cruise")


def accuracy(df: pd.DataFrame, preds: dict[str, np.ndarray]) -> dict:
    y = df[C.TARGET].to_numpy()
    miles = df["miles"].to_numpy()
    regen = y < 0
    actual_trip = pd.Series(y * miles).groupby(df["journey_id"].to_numpy()).sum()
    out = {
        "n_links": int(len(df)),
        "n_journeys": int(df["journey_id"].nunique()),
        "share_regen_links": float(regen.mean()),
    }
    for key, p in preds.items():
        trip = pd.Series(p * miles).groupby(df["journey_id"].to_numpy()).sum()
        err = trip - actual_trip
        out[key] = {
            "link_rmse_gge_per_mi": float(np.sqrt(np.mean((p - y) ** 2))),
            "regen_link_rmse_gge_per_mi": float(np.sqrt(np.mean((p - y)[regen] ** 2))),
            "regen_link_bias_gge_per_mi": float(np.mean((p - y)[regen])),
            "trip_rmse_gge": float(np.sqrt(np.mean(err**2))),
            "trip_median_abs_pct": float(
                np.median(np.abs(err) / np.abs(actual_trip)) * 100
            ),
        }
    return out


def make_sweep_predict(model, convention: str):
    def predict(frame: pd.DataFrame) -> np.ndarray:
        sp, gr, mi = (
            frame[c].to_numpy(float) for c in ("speed_mph", "grade_percent", "miles")
        )
        journeys, rows = C.synthetic_journeys(sp, gr, mi, convention)
        return model.predict(journeys)[rows]

    return predict


def physics_summary(model, convention: str) -> dict:
    predict = make_sweep_predict(model, convention)
    report = physics_checks.check_physics(predict)
    session = physics.check_physics(predict)
    checks = {}
    for c in report.checks:
        short = c.n_tested - c.n_long_tested
        checks[c.name] = {
            "violation_rate": c.violation_rate,
            "in_training_range": (c.n_violations - c.n_long_violations) / short
            if short
            else 0.0,
            "beyond_training_range": c.n_long_violations / c.n_long_tested
            if c.n_long_tested
            else 0.0,
            "worst_margin_gge": c.worst_margin,
            "worst_case": c.worst_case,
        }
    return {
        **report.metrics(),
        "checks_failed": sum(c.failed for c in report.checks),
        # Against the session's original, stricter checks, for reference.
        "session_checks_failed": sum(c.failed for c in session.checks),
        "implied_eta_drive": report.implied_eta_drive,
        "implied_eta_regen": report.implied_eta_regen,
        "checks": checks,
    }


class _DGFixedVertices(M.DomainGuidedMLP):
    """Sensitivity: the sweep's straight links have 2 vertices, far fewer per
    mile than any real road. Hold that one input at the training median."""

    def __init__(self, base: M.DomainGuidedMLP, median: float) -> None:
        super().__init__(base.net)
        self.median = median

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        import torch

        x = C.dg_features(df)
        x[:, C.DG_FEATURES.index("vertices_per_mile")] = self.median
        return M._batched(self.net, (torch.tensor(x, dtype=torch.float32),)).astype(
            np.float64
        )


# --- a route over a hill, scored edge by edge as Compass would ---------------

HILL_SPEEDS = [20.0, 35.0, 50.0, 65.0]
HILL_GRADES = [0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0]
HILL_LINK_MI = 0.1
HILL_LINKS_EACH_WAY = 10


def hill_routes() -> pd.DataFrame:
    """One flat route and one up-and-over route per (speed, grade), as journeys."""
    rows = []
    jid = 0
    n = 2 * HILL_LINKS_EACH_WAY
    for v in HILL_SPEEDS:
        for g in HILL_GRADES:
            for kind, grades in (
                ("flat", np.zeros(n)),
                ("hill", np.r_[np.full(n // 2, g), np.full(n // 2, -g)]),
            ):
                rows.append(
                    pd.DataFrame(
                        {
                            "journey_id": jid,
                            "speed_mph": v,
                            "grade_percent": grades,
                            "miles": HILL_LINK_MI,
                            "route": kind,
                            "hill_grade": g,
                        }
                    )
                )
                jid += 1
    return pd.concat(rows, ignore_index=True)


def hill_route_test(trained: dict) -> dict:
    routes = hill_routes()
    out: dict = {
        "link_mi": HILL_LINK_MI,
        "links_each_way": HILL_LINKS_EACH_WAY,
        "law": "the hill route must cost at least "
        f"{physics_checks.ROUND_TRIP_FLOOR:.3f} of the flat route",
    }
    for key, model in trained.items():
        energy = model.predict(routes) * routes["miles"].to_numpy()
        totals = (
            routes.assign(energy=energy)
            .groupby(["speed_mph", "hill_grade", "route"])["energy"]
            .sum()
            .unstack("route")
        )
        excess = totals["hill"] - totals["flat"]
        out[key] = {
            "cells": int(len(excess)),
            "cells_hill_cheaper": int((excess < -physics.TOL).sum()),
            "cells_impossible": int(
                (
                    totals["hill"] < physics_checks.ROUND_TRIP_FLOOR * totals["flat"]
                ).sum()
            ),
            "excess_gge": {
                f"{v:g}mph_{g:g}pct": float(e) for (v, g), e in excess.items()
            },
            "flat_route_gge": {
                f"{v:g}mph_{g:g}pct": float(e) for (v, g), e in totals["flat"].items()
            },
        }
    return out


# --- inference speed ----------------------------------------------------------


def inference(trained: dict, sample: pd.DataFrame) -> dict:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    feeds_all = {
        "rf": {"X": C.rf_features(sample)},
        "dg": {"x": C.dg_features(sample).astype(np.float32)},
        "dgc": {
            "x": C.dg_features(sample).astype(np.float32),
            "raw": C.pb_features(sample)[1],
        },
        "pb": dict(zip(("x", "raw"), M.PhysicsBoundedMLP._x(sample))),
        "pbs": dict(zip(("x", "raw"), M.PhysicsBoundedStrictMLP._x(sample))),
        "pbw": dict(zip(("x", "raw"), M.PhysicsBoundedWideGateMLP._x(sample))),
        "pbe": dict(zip(("x", "raw"), M.PhysicsBoundedEntryCapMLP._x(sample))),
        "pbr": dict(zip(("x", "raw"), M.PhysicsBoundedRegenGrowthMLP._x(sample))),
        "pbl": dict(zip(("x", "raw"), M.PhysicsBoundedLoadMLP._x(sample))),
    }
    out: dict = {
        "runtime": f"onnxruntime {ort.__version__}, one CPU thread",
        "note": "model evaluation only; building the input features is excluded",
    }
    for key, model in trained.items():
        sess = ort.InferenceSession(
            model.to_onnx(), opts, providers=["CPUExecutionProvider"]
        )
        names = [i.name for i in sess.get_inputs()]
        feeds = dict(zip(names, feeds_all[key].values()))
        n_params = None
        if hasattr(model, "net"):
            n_params = int(sum(p.numel() for p in model.net.parameters()))
        res = {"onnx_bytes": len(model.to_onnx()), "parameters": n_params}
        for batch in (1, 512):
            chunk = {k: v[:batch] for k, v in feeds.items()}
            for _ in range(20):
                sess.run(None, chunk)
            reps = 2000 if batch == 1 else 200
            times = []
            for _ in range(5):
                t0 = time.perf_counter()
                for _ in range(reps):
                    sess.run(None, chunk)
                times.append((time.perf_counter() - t0) / (reps * batch))
            res[f"us_per_link_batch_{batch}"] = float(np.median(times) * 1e6)
        out[key] = res
        print(f"  {key}: {res}", flush=True)
    return out


def main() -> None:
    C.RESULTS_DIR.mkdir(exist_ok=True)
    df = C.load_data()
    test = df[df["is_test"]].reset_index(drop=True)
    trained = {cls.key: cls.load() for cls in M.ALL}

    print("predicting held-out journeys", flush=True)
    preds = {k: m.predict(test) for k, m in trained.items()}
    keep = [
        "journey_id",
        "link_start_time",
        "miles",
        "speed_mph",
        "grade_percent",
        C.TARGET,
    ]
    pd.DataFrame(
        {**{c: test[c] for c in keep}, **{f"pred_{k}": p for k, p in preds.items()}}
    ).to_parquet(C.RESULTS_DIR / "predictions.parquet", index=False)
    acc = accuracy(test, preds)
    _write("accuracy.json", acc)
    for k in preds:
        print(f"  {k}: {acc[k]}", flush=True)

    print("physics checks", flush=True)
    vpm = C.dg_features(df[~df["is_test"]])[:, C.DG_FEATURES.index("vertices_per_mile")]
    sens = _DGFixedVertices(trained["dg"], float(np.median(vpm)))
    phys: dict = {}
    for key, model in {**trained, "dg_fixed_vertices": sens}.items():
        phys[key] = {c: physics_summary(model, c) for c in CONVENTIONS}
        for c in CONVENTIONS:
            r = phys[key][c]
            print(
                f"  {key:18s} {c:6s} failed {r['checks_failed']}/9  "
                f"(session's checks {r['session_checks_failed']}/9)  "
                f"violation rate {r['physics_violation_rate']:.3f}  "
                f"eta {r['implied_eta_drive']}",
                flush=True,
            )
    phys["dg_fixed_vertices"]["vertices_per_mile"] = sens.median
    _write("physics.json", phys)

    print("hill routes", flush=True)
    hill = hill_route_test(trained)
    _write("hill_route.json", hill)
    for k in trained:
        print(
            f"  {k}: hill cheaper than flat in {hill[k]['cells_hill_cheaper']}/{hill[k]['cells']}"
            f", impossibly so in {hill[k]['cells_impossible']}"
        )

    print("inference", flush=True)
    sample = test[
        test["journey_id"].isin(test["journey_id"].unique()[:40])
    ].reset_index(drop=True)
    _write("inference.json", inference(trained, sample.iloc[:512]))


def _write(name: str, obj: dict) -> None:
    with open(C.RESULTS_DIR / name, "w") as fh:
        json.dump(obj, fh, indent=2)
        fh.write("\n")


if __name__ == "__main__":
    main()
