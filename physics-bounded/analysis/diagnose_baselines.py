"""Why does the CNN look worse than the RF here when its metadata says otherwise?

Runs in the `routee-powertrain` environment:

    cd ~/repos/routee-powertrain
    pixi run -e gpu python <this file>

Scores all three published feature-set variants of the Bolt RF and CNN on the
same sample of whole journeys, under four metrics, so two questions separate:

- Is the ordering a metric artefact? The metadata reports link RMSE on link
  *energy*; the comparison figure uses energy *rate* (per mile), which divides
  by distance and so weights short links far more heavily.
- Are the six-feature inputs even right? `link_sinuosity` and
  `link_abs_bearing_delta` are reconstructed here from a local script, not from
  the pipeline that trained the published models. If they are wrong, only the
  `d8b7ef3c` variant is affected — `fe510e40` (speed, grade, distance) and
  `67ae9982` (speed, distance) need no geometry at all, so they act as controls.

This is the one script here that still scores the *published* HuggingFace
models; the comparison figures use the retrained ones from
`train_baselines.py`. It stays as the record of why the published six-feature
variant could not be used.
"""

from __future__ import annotations

import math
import pathlib
import sys

import numpy as np
import pandas as pd
from shapely import wkb

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import physics  # noqa: E402
from train_baselines import DATA_PATH  # noqa: E402


def _geometry_features(geometry_hex) -> tuple[float, float]:
    """Sinuosity and absolute bearing, as the published models were trained.

    Copied from `local-scripts.ignore/compare_rf_vs_cnn.py`: planar arithmetic
    on raw lon/lat degrees. That is not a true sinuosity — a degree of longitude
    is shorter than a degree of latitude away from the equator — but it is what
    these models were fit against, so reproducing it is what makes the inputs
    match. This project's own `_sinuosity` does the spherical version instead.
    """
    g = wkb.loads(geometry_hex, hex=True)
    coords = list(g.coords)
    start, end = coords[0], coords[-1]
    dx, dy = end[0] - start[0], end[1] - start[1]
    straight = math.sqrt(dx * dx + dy * dy)
    if straight < 1e-10:
        sinuosity = 1.0
    else:
        road_len = sum(
            math.sqrt(
                (coords[i + 1][0] - coords[i][0]) ** 2
                + (coords[i + 1][1] - coords[i][1]) ** 2
            )
            for i in range(len(coords) - 1)
        )
        sinuosity = road_len / straight
    return sinuosity, math.atan2(dx, dy) * 180.0 / math.pi


VARIANTS = {
    "67ae9982": "speed, distance",
    "fe510e40": "speed, grade, distance",
    "d8b7ef3c": "6 features (geometry)",
}
N_JOURNEYS = 3000
SEED = 0


def main() -> None:
    import routee.powertrain as pt

    df = pd.read_parquet(DATA_PATH)
    df = df.sort_values(["journey_id", "link_start_time"]).reset_index(drop=True)

    # Whole journeys only: the CNN's lookback window is built within a trip, so
    # a sampled subset of links would not be the same input at all.
    rng = np.random.default_rng(SEED)
    journeys = df["journey_id"].unique()
    keep = set(rng.choice(journeys, size=N_JOURNEYS, replace=False).tolist())
    df = df[df["journey_id"].isin(keep)].reset_index(drop=True)
    print(f"{len(df):,} links over {df['journey_id'].nunique():,} journeys\n")

    geometry = df["geometry"].apply(_geometry_features)
    df["link_sinuosity"] = geometry.apply(lambda t: t[0]).astype(np.float32)
    df["_bearing"] = geometry.apply(lambda t: t[1]).astype(np.float32)
    delta = df["_bearing"] - df.groupby("journey_id")["_bearing"].shift(1)
    df["link_abs_bearing_delta"] = (
        (((delta + 180.0) % 360.0) - 180.0).abs().fillna(0.0).astype(np.float32)
    )
    df["grade_pct"] = df["grade_percent"].astype(np.float32)
    df["distance_mi"] = df["miles"].astype(np.float32)
    df["link_time"] = df["time_seconds"].astype(np.float32)
    df["speed_mph"] = df["speed_mph"].astype(np.float32)
    df["trip_id"] = df["journey_id"]

    actual_gge = df["energy_gge"].to_numpy(dtype=np.float64)
    miles = df["miles"].to_numpy(dtype=np.float64)
    journey = df["journey_id"].to_numpy()
    kwh = physics.KWH_PER_GGE

    header = (
        f"{'model':<34}{'link kWh':>11}{'rate GGE/mi':>14}"
        f"{'trip kWh':>11}{'net err':>10}"
    )
    print(header)
    print("-" * len(header))
    for variant, description in VARIANTS.items():
        for kind in ("rf", "cnn"):
            model = pt.load_model(f"chevrolet/bolt_bev/2017/{kind}_base_{variant}/v1")
            config = model.metadata.config
            target = config.target.targets[0].name
            predicted = (
                model.predict(df)[target].to_numpy(dtype=np.float64)
                / config.real_world_adjustment_factor
                / kwh
            )
            residual = actual_gge - predicted
            trip = pd.DataFrame(
                {"j": journey, "a": actual_gge, "p": predicted}
            ).groupby("j", sort=False).sum()
            print(
                f"{kind + ' ' + variant + ' (' + description + ')':<34}"
                f"{np.sqrt(np.mean((residual * kwh) ** 2)):>11.5f}"
                f"{np.sqrt(np.mean((residual / miles) ** 2)):>14.5f}"
                f"{np.sqrt(np.mean(((trip['a'] - trip['p']).to_numpy() * kwh) ** 2)):>11.5f}"
                f"{(predicted.sum() - actual_gge.sum()) / actual_gge.sum():>+10.4f}"
            )
        print()


if __name__ == "__main__":
    main()
