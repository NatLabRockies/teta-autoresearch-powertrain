"""Shared pieces: data, the held-out split, and each model's own input features.

Every model here may read only what RouteE Compass has when it scores an edge:
the edge's own static attributes (length, grade, geometry), its average speed,
and the same for the one edge the search arrived from. Nothing ahead of the
edge, and nothing further back than one edge.

The split holds out whole journeys, not rows. A row split leaves 80% of every
held-out trip in the training set, which makes a trip plot mostly in-sample. It
also means the numbers here are not the ones the sessions reported, which used
the harness's row split.
"""

from __future__ import annotations

import os
import pathlib
import sys

import numpy as np
import pandas as pd
import shapely

HERE = pathlib.Path(__file__).resolve().parent
TREE = HERE.parents[1]  # the session tree: analysis/compass -> bev-aug31
MODELS_DIR = HERE / "models"
RESULTS_DIR = HERE / "results"
IMG_DIR = HERE / "img"

# `physics.py` is the session's fixed checker. Imported, never copied, so the
# checks here are the ones the session was held to.
sys.path.insert(0, str(TREE))
import physics  # noqa: E402

DATA_PATH = pathlib.Path(
    os.environ.get(
        "ROUTEE_BEV_DATA", TREE / "data" / "processed" / "2017_Chevy_Bolt.parquet"
    )
)

TARGET = "energy_rate_gge"
SPLIT_SEED = 42
TEST_FRACTION = 0.2
KWH_PER_GGE = physics.KWH_PER_GGE

MODEL_NAMES = {
    "rf": "Random forest (RouteE today)",
    "dg": "MLP",
    "pb": "Physics-bounded MLP",
}
# Reference palette categorical slots 1-4 (dataviz skill). Slot 4 sits next to
# orange, so the clamped MLP is also drawn dashed.
MODEL_COLORS = {"rf": "#257de0", "dg": "#f47230", "pb": "#00b894", "dgc": "#f2a600"}


def load_data() -> pd.DataFrame:
    """Every link, ordered by journey and time, with `is_test` per journey."""
    df = pd.read_parquet(DATA_PATH)
    df = df.sort_values(["journey_id", "link_start_time"]).reset_index(drop=True)
    journeys = np.sort(df["journey_id"].unique())
    held_out = journeys[
        np.random.default_rng(SPLIT_SEED).random(len(journeys)) < TEST_FRACTION
    ]
    df["is_test"] = df["journey_id"].isin(held_out)
    return df


def _shift(df: pd.DataFrame, column: str, fill: float) -> pd.Series:
    return df.groupby("journey_id", sort=False)[column].shift(1).fillna(fill)


def _kinetic_gge(speed_mph: np.ndarray) -> np.ndarray:
    v = np.asarray(speed_mph, dtype=np.float64) * physics.MPH_TO_MS
    return 0.5 * physics.EFFECTIVE_MASS_KG * v**2 / physics.J_PER_GGE


def _decode(df: pd.DataFrame) -> np.ndarray | None:
    if "geometry" not in df.columns:
        return None
    return shapely.from_wkb(df["geometry"].to_numpy())


# --- domain-guided features: domain-guided/train.py at e315384 ----------------
#
# Transcribed through the US-RSE audit's `features.py`, which reproduced the
# session's reported RMSE with it. Only change: a frame with no geometry (the
# physics sweep) gets the values a straight, two-vertex link would produce.

DG_FEATURES = [
    "speed_mph",
    "grade_percent",
    "miles",
    "prev_speed_mph",
    "ke_delta_per_mile",
    "sinuosity",
    "junction_turn_degrees",
    "prev_grade_percent",
    "prev_miles",
    "prev_sinuosity",
    "vertices_per_mile",
]

EARTH_RADIUS_MILES = 3958.7613


def _dg_heading(coords, tail, head):
    mean_lat = np.radians((coords[head, 1] + coords[tail, 1]) / 2)
    east = (coords[head, 0] - coords[tail, 0]) * np.cos(mean_lat)
    north = coords[head, 1] - coords[tail, 1]
    return np.arctan2(north, east)


def dg_features(df: pd.DataFrame) -> np.ndarray:
    out = pd.DataFrame(index=df.index)
    out["speed_mph"] = df["speed_mph"]
    out["grade_percent"] = df["grade_percent"]
    out["miles"] = df["miles"]
    out["prev_speed_mph"] = _shift(df, "speed_mph", 0.0)
    out["prev_grade_percent"] = _shift(df, "grade_percent", 0.0)
    out["prev_miles"] = _shift(df, "miles", 0.0)
    out["ke_delta_per_mile"] = (df["speed_mph"] ** 2 - out["prev_speed_mph"] ** 2) / (
        2.0 * df["miles"]
    )
    geoms = _decode(df)
    if geoms is None:
        endpoint_miles = df["miles"].to_numpy()
        n_vertices = np.full(len(df), 2.0)
        turn = np.zeros(len(df))
    else:
        coords = shapely.get_coordinates(geoms)
        n_points = shapely.get_num_coordinates(geoms)
        end = np.cumsum(n_points) - 1
        start = end - n_points + 1
        lon1, lat1 = np.radians(coords[start, 0]), np.radians(coords[start, 1])
        lon2, lat2 = np.radians(coords[end, 0]), np.radians(coords[end, 1])
        a = (
            np.sin((lat2 - lat1) / 2) ** 2
            + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
        )
        endpoint_miles = 2.0 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(a))
        n_vertices = n_points.astype(np.float64)
        exit_heading = pd.Series(_dg_heading(coords, end - 1, end), index=df.index)
        prev_exit = exit_heading.groupby(df["journey_id"], sort=False).shift(1)
        raw = _dg_heading(coords, start, start + 1) - prev_exit.to_numpy()
        turn = np.nan_to_num(np.abs(np.degrees(np.arctan2(np.sin(raw), np.cos(raw)))))
    out["sinuosity"] = df["miles"].to_numpy() / np.maximum(endpoint_miles, 1e-4)
    out["vertices_per_mile"] = n_vertices / df["miles"].to_numpy()
    out["prev_sinuosity"] = (
        out["sinuosity"].groupby(df["journey_id"], sort=False).shift(1).fillna(1.0)
    )
    out["junction_turn_degrees"] = turn
    return out[DG_FEATURES].to_numpy(dtype=np.float64)


# --- physics-bounded features, cut to one link of lookback --------------------
#
# The session's model (bev-aug31/train.py) reads two links back and two
# ahead. Compass has one back and none ahead, so every `next_*` and `prev2_*`
# input is dropped. Definitions of what remains are unchanged.

PB_NET_FEATURES = [
    "speed_mph",
    "prev_speed_mph",
    "prev_miles",
    "prev_grade_percent",
    "entry_kinetic_gge",
    "sinuosity",
    "junction_turn_degrees",
    "prev_sinuosity",
]
#: Consumed by the structural algebra in physical units, never by the network.
PB_RAW = ["speed_mph", "grade_percent", "miles", "prev_speed_mph"]

SINUOSITY_CAP = 10.0
EARTH_RADIUS_M = 6371000.0


def pb_features(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    out = pd.DataFrame(index=df.index)
    out["speed_mph"] = df["speed_mph"]
    out["grade_percent"] = df["grade_percent"]
    out["miles"] = df["miles"]
    out["prev_speed_mph"] = _shift(df, "speed_mph", 0.0)
    out["prev_miles"] = _shift(df, "miles", 0.0)
    out["prev_grade_percent"] = _shift(df, "grade_percent", 0.0)
    out["entry_kinetic_gge"] = _kinetic_gge(df["speed_mph"]) - _kinetic_gge(
        out["prev_speed_mph"]
    )
    geoms = _decode(df)
    if geoms is None:
        out["sinuosity"] = 1.0
        out["junction_turn_degrees"] = 0.0
    else:
        s, e = shapely.get_point(geoms, 0), shapely.get_point(geoms, -1)
        lat = np.radians(0.5 * (shapely.get_y(s) + shapely.get_y(e)))
        dx = np.radians(shapely.get_x(e) - shapely.get_x(s)) * np.cos(lat)
        dy = np.radians(shapely.get_y(e) - shapely.get_y(s))
        chord_m = EARTH_RADIUS_M * np.hypot(dx, dy)
        length_m = df["miles"].to_numpy() * physics.MI_TO_M
        out["sinuosity"] = np.clip(
            length_m / np.maximum(chord_m, 1e-6), 1.0, SINUOSITY_CAP
        )

        def bearing(tail, head):
            a, b = shapely.get_point(geoms, tail), shapely.get_point(geoms, head)
            lat = np.radians(0.5 * (shapely.get_y(a) + shapely.get_y(b)))
            dx = np.radians(shapely.get_x(b) - shapely.get_x(a)) * np.cos(lat)
            dy = np.radians(shapely.get_y(b) - shapely.get_y(a))
            return np.degrees(np.arctan2(dx, dy))

        exit_ = pd.Series(bearing(-2, -1), index=df.index)
        previous = exit_.groupby(df["journey_id"], sort=False).shift(1).to_numpy()
        turn = (bearing(0, 1) - previous + 180.0) % 360.0 - 180.0
        out["junction_turn_degrees"] = np.abs(np.nan_to_num(turn))
    out["prev_sinuosity"] = (
        out["sinuosity"].groupby(df["journey_id"], sort=False).shift(1).fillna(1.0)
    )
    return (
        out[PB_NET_FEATURES].to_numpy(dtype=np.float32),
        out[PB_RAW].to_numpy(dtype=np.float64),
    )


# --- random forest: speed and grade; no lookback -------------------------------
#
# As RouteE has deployed its RFs: the forest predicts a per-mile rate from speed
# and grade alone, and length only scales that rate to the link's energy.

RF_FEATURES = ["speed_mph", "grade_percent"]


def rf_features(df: pd.DataFrame) -> np.ndarray:
    return df[RF_FEATURES].to_numpy(dtype=np.float32)


# --- physical bounds, as `physics.check_physics` builds them ------------------


def link_bounds(
    speed_mph: np.ndarray, grade_pct: np.ndarray, miles: np.ndarray
) -> dict[str, np.ndarray]:
    """Potential energy and the absolute ceiling and floor for one link, in GGE."""
    rise_m = miles * physics.MI_TO_M * grade_pct / 100.0
    potential = physics.MASS_KG * physics.G * rise_m / physics.J_PER_GGE
    v = speed_mph * physics.MPH_TO_MS
    transient = physics.TRANSIENT_KINETIC_MULTIPLE * _kinetic_gge(speed_mph)
    resistance = (
        (
            physics.CRR * physics.MASS_KG * physics.G
            + 0.5 * physics.AIR_DENSITY * physics.CDA_M2 * v**2
        )
        * miles
        * physics.MI_TO_M
        / physics.J_PER_GGE
    )
    seconds = np.divide(miles * physics.MI_TO_M, v, out=np.zeros_like(v), where=v > 0)
    accessory = physics.ACCESSORY_WATTS * seconds / physics.J_PER_GGE
    ceiling = (
        np.maximum(potential, 0.0) + transient + resistance
    ) / physics.ETA_DRIVE + accessory
    floor = -physics.ETA_REGEN * (np.maximum(-potential, 0.0) + transient)
    return {
        "potential": potential,
        "resistance": resistance,
        "ceiling": ceiling,
        "floor": floor,
    }


def synthetic_journeys(
    speed_mph: np.ndarray,
    grade_pct: np.ndarray,
    miles: np.ndarray,
    convention: str,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Turn sweep links into journeys a model can score, and say which rows to read.

    - ``start``: each link is its own journey, so it has no previous link. This
      is `physics.build_frame` unchanged, and what the session was checked on.
    - ``cruise``: each link is preceded by an identical link, i.e. steady
      driving partway through a trip, which is what most edges in a Compass
      search look like. The second row is the one scored.
    """
    if convention == "start":
        frame = physics.build_frame(speed_mph, grade_pct, miles)
        return frame, np.arange(len(frame))
    if convention != "cruise":
        raise ValueError(convention)
    n = len(miles)
    frame = physics.build_frame(
        np.repeat(speed_mph, 2), np.repeat(grade_pct, 2), np.repeat(miles, 2)
    )
    frame["journey_id"] = np.repeat(np.arange(n), 2)
    return frame, np.arange(n) * 2 + 1
