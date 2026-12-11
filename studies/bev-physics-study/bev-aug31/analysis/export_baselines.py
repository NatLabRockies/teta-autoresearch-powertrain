"""Score the retrained RouteE RF and CNN Bolt models, for comparison.

Runs in the `routee-powertrain` pixi environment, not this project's — it needs
`routee.powertrain` and onnxruntime:

    cd ~/repos/routee-powertrain
    pixi run -e gpu python <this file> --out <path>

Both models come from `analysis/models/`, written by `train_baselines.py`.
They were trained on exactly the rows `train.py` trains the physics MLP on —
the seed-42 row split from `harness.train_test_split` — so a comparison on the
held-out rows is between models that have seen the same data. Their inputs are
speed, grade and distance, the same three the published `fe510e40` variant
takes; the target is `energy_gge` and the real-world adjustment factor is 1.0,
so no conversion is applied to what they return. Both facts are asserted
rather than assumed.

Predictions are written for every link, keyed by `(journey_id,
link_start_time)`, which is unique in the dataset, so the merge in `plots.py`
does not depend on row ordering. The CNN reads a five-link window per journey,
so it must see whole journeys in time order — which is also why every row is
scored here and the held-out selection happens at plot time. `is_test` is
written too, and `plots.py` asserts it agrees with its own mask.

The earlier version of this file scored the published HuggingFace models
(`chevrolet/bolt_bev/2017/{rf,cnn}_base_fe510e40/v1`). `diagnose_baselines.py`
still does, and still documents why the six-feature variant was never usable.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from train_baselines import MODELS_DIR, load_frame  # noqa: E402

TARGET = "energy_gge"
MODELS = {
    "rf": str(MODELS_DIR / "rf"),
    "cnn": str(MODELS_DIR / "cnn"),
}


def load_baseline(model_id: str):
    """A retrained model, checked to need no correction of its output."""
    import routee.powertrain as pt

    model = pt.load_model(model_id)
    config = model.metadata.config
    target = config.target.targets[0].name
    if target != TARGET:
        raise ValueError(f"{model_id} predicts {target}, expected {TARGET}")
    if config.real_world_adjustment_factor != 1.0:
        raise ValueError(
            f"{model_id} carries a real-world adjustment factor of "
            f"{config.real_world_adjustment_factor}; expected 1.0"
        )
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    df = load_frame()
    print(
        f"rows {len(df):,}  journeys {df['journey_id'].nunique():,}  "
        f"held out {int(df['is_test'].sum()):,}",
        flush=True,
    )

    out = pd.DataFrame(
        {
            "journey_id": df["journey_id"].to_numpy(),
            "link_start_time": df["link_start_time"].to_numpy(),
            "miles": df["miles"].to_numpy(),
            "is_test": df["is_test"].to_numpy(),
            "actual_gge": df[TARGET].to_numpy(),
        }
    )

    for name, model_id in MODELS.items():
        model = load_baseline(model_id)
        print(f"{name}: {model_id}", flush=True)
        out[f"{name}_gge"] = model.predict(df)[TARGET].to_numpy(dtype=np.float64)

        residual = (out["actual_gge"] - out[f"{name}_gge"]) / out["miles"]
        held_out = out["is_test"].to_numpy()
        print(
            f"  rate rmse: all links {np.sqrt(np.mean(residual**2)):.6f}  "
            f"held out {np.sqrt(np.mean(residual[held_out] ** 2)):.6f}  "
            f"training {np.sqrt(np.mean(residual[~held_out] ** 2)):.6f} GGE/mi",
            flush=True,
        )

    out.to_parquet(args.out, index=False)
    print(f"wrote {args.out}  ({len(out):,} rows)", flush=True)


if __name__ == "__main__":
    main()
