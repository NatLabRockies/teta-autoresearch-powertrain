"""The model contract (fixed, do not modify).

What a model is allowed to see, and which rows it is scored on. `train.py`
and the validator both import this module, so the inputs a model is trained
on are built by the same code as the inputs it is scored on.

**The hand-off is an ONNX file.** A model is one graph with

- one input: a float32 tensor of shape `[N, len(INPUT_COLUMNS)]`, the columns
  in `INPUT_COLUMNS` order, exactly as `build_inputs()` returns them;
- a first output holding one prediction of `TARGET` per row, shape `[N]` or
  `[N, 1]`.

A model may ignore columns, but it cannot ask for more: anything derived from
these inputs (a ratio, a clipped value, an interaction) has to be computed
inside the graph. That is what makes the file the whole model. The validator
needs nothing from `train.py` to score it, so the same bytes can be sent to a
validator running somewhere else.

**The split is by journey.** Whole trips are held out, so no link of a test
trip is ever seen in training. A row-level split leaves most of every
"held-out" trip in the training set and flatters trip-level metrics.

This is the teta-routee-powertrain study's contract, laid over the
template's example contract by the study overlay. `validator/metrics.py`
and `domain.md` come with it. Datasets are written by
`scripts/prepare_data.py` in the study repository, which converts
routee-pipeline outputs into the columns named here.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Columns
# ---------------------------------------------------------------------------

TARGET = "energy_rate_gge"

# Identifies the trip a link belongs to, and orders links within it.
JOURNEY = "journey_id"
ORDER = "link_start_time"

# What is known about a link at inference time (see domain.md). Everything
# here is something RouteE Compass has when it scores an edge: the edge's
# average speed, grade, length and geometry (sinuosity: road length over
# straight-line length, 1 for a straight link).
LINK_COLUMNS: tuple[str, ...] = ("speed_mph", "grade_percent", "miles", "sinuosity")

# The angle turned entering the link from the previous one, in degrees
# (0-180). Zero when there is no previous link.
TURN = "turn_degrees"

# One link of lookback: the link columns for the previous link of the trip,
# zero when there is none, and a flag saying which case it is.
PREV_COLUMNS: tuple[str, ...] = tuple(f"prev_{c}" for c in LINK_COLUMNS)
HAS_PREV = "has_prev"

INPUT_COLUMNS: tuple[str, ...] = (*LINK_COLUMNS, TURN, *PREV_COLUMNS, HAS_PREV)

# Values for a link nothing is known about beyond speed, grade and length: a
# straight link entered without turning. Synthetic sweeps use them.
NEUTRAL = {"sinuosity": 1.0, TURN: 0.0}

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

DATA_DIR = Path("data")

# The dataset a tree without a `session.toml` trains on.
REFERENCE_DATASET = "2017_Chevrolet_Bolt"
TEST_SIZE = 0.2
SPLIT_SEED = 42


def data_path(dataset_id: str) -> Path:
    return DATA_DIR / "processed" / f"{dataset_id}.parquet"


def load(dataset_id: str) -> pd.DataFrame:
    """Every row of a dataset, ordered by journey and then by time."""
    df = pd.read_parquet(data_path(dataset_id))
    return df.sort_values([JOURNEY, ORDER]).reset_index(drop=True)


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split into (train, test) by journey: a trip is wholly in one or the other.

    The draw is made over the sorted unique journey ids, so it depends only on
    which journeys exist, not on row order.
    """
    journeys = np.sort(df[JOURNEY].unique())
    rng = np.random.default_rng(SPLIT_SEED)
    held_out = journeys[rng.random(len(journeys)) < TEST_SIZE]
    mask = df[JOURNEY].isin(held_out).to_numpy()
    return df[~mask].reset_index(drop=True), df[mask].reset_index(drop=True)


def load_train(dataset_id: str) -> pd.DataFrame:
    return split(load(dataset_id))[0]


def load_test(dataset_id: str) -> pd.DataFrame:
    return split(load(dataset_id))[1]


def build_inputs(df: pd.DataFrame) -> np.ndarray:
    """The model's input matrix for `df`, one row per link, in `df`'s row order.

    The previous link is found by journey and time, whatever order the rows
    arrive in. A frame without journey columns is treated as unrelated single
    links, none of which has a previous link. A missing sinuosity or turn
    column takes its `NEUTRAL` value; synthetic sweeps use that.
    """
    out = pd.DataFrame(index=df.index)
    for column in LINK_COLUMNS:
        if column in df.columns:
            out[column] = df[column].astype("float32")
        else:
            out[column] = np.float32(NEUTRAL[column])

    if JOURNEY in df.columns and ORDER in df.columns:
        filled = out[list(LINK_COLUMNS)].assign(
            **{JOURNEY: df[JOURNEY], ORDER: df[ORDER]}
        )
        ordered = filled.sort_values([JOURNEY, ORDER], kind="stable")
        previous = ordered.groupby(JOURNEY, sort=False)[list(LINK_COLUMNS)].shift(1)
        has_prev = previous[LINK_COLUMNS[0]].notna()
        previous = previous.fillna(0.0)
        for column, prev_column in zip(LINK_COLUMNS, PREV_COLUMNS, strict=True):
            # Assignment aligns on the index, restoring `df`'s row order.
            out[prev_column] = previous[column].astype("float32")
        out[HAS_PREV] = has_prev.astype("float32")
    else:
        for prev_column in PREV_COLUMNS:
            out[prev_column] = np.float32(0.0)
        out[HAS_PREV] = np.float32(0.0)

    turn = (
        df[TURN].fillna(0.0).astype("float32")
        if TURN in df.columns
        else pd.Series(np.float32(NEUTRAL[TURN]), index=df.index)
    )
    # A first link has nothing to turn from.
    out[TURN] = turn * out[HAS_PREV]

    return out[list(INPUT_COLUMNS)].to_numpy(dtype=np.float32)


def column_indices(names: list[str] | tuple[str, ...]) -> list[int]:
    """Positions of `names` in the input matrix, for models that use a subset."""
    return [INPUT_COLUMNS.index(name) for name in names]
