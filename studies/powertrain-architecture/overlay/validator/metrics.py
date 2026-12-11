"""What "better" means (fixed, do not modify).

The teta-routee-powertrain study's metrics, laid over the template's example
metrics by the study overlay. The validator reads `score_predictions()` and
`checks()`; whatever keys `score_predictions()` returns are what every result
reports.

Two pairs, link level and trip level:

- `rmse` (GGE/mile) and `trip_rmse` (GGE) keep physical units, to read.
- `link_nrmse` and `trip_nrmse` are routee-powertrain's normalized RMSE
  ("Link Norm RMSE", "Trip Norm RMSE"): RMSE of *energy*, divided by the mean
  actual energy. Link energy is rate × miles, so a link's error counts in
  proportion to its length, which is how it adds up along a route; a short
  link's noisy rate does not dominate. Dividing by the mean makes both
  scale-free, so a session's mean across datasets, and a comparison across
  powertrains, weighs each vehicle equally whatever energy it uses.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

import contract

# Scores a frame of rows (with whatever columns `contract.build_inputs` reads)
# and returns one prediction of the target per row, in row order.
Predict = Callable[[pd.DataFrame], np.ndarray]


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Root mean squared error, in the units of its inputs."""
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def nrmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    """RMSE divided by the mean actual value (routee-powertrain's Norm RMSE).

    The mean is signed, as in routee-powertrain: regenerative braking lowers a
    BEV's mean energy, so the same absolute error is a larger fraction of it.
    """
    scale = float(np.mean(actual))
    if scale <= 0.0:
        raise ValueError(f"mean actual energy is {scale}; a normalized RMSE needs > 0")
    return rmse(actual, predicted) / scale


def trip_totals(
    energy: np.ndarray, predicted_energy: np.ndarray, journey_id: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Each trip's (actual, predicted) total energy: sums of link energy."""
    df = pd.DataFrame(
        {"journey_id": journey_id, "actual": energy, "predicted": predicted_energy}
    )
    trip = df.groupby("journey_id", sort=False)[["actual", "predicted"]].sum()
    return trip["actual"].to_numpy(), trip["predicted"].to_numpy()


def evaluate(
    actual_rate: np.ndarray,
    predicted_rate: np.ndarray,
    *,
    journey_id: np.ndarray,
    miles: np.ndarray,
) -> dict[str, float]:
    """Accuracy on held-out links, from rates (GGE/mile) and link lengths.

    `journey_id` and `miles` must align 1:1 with the rates.
    """
    energy = np.asarray(actual_rate) * np.asarray(miles)
    predicted_energy = np.asarray(predicted_rate) * np.asarray(miles)
    actual_trip, predicted_trip = trip_totals(energy, predicted_energy, journey_id)
    return {
        "rmse": rmse(actual_rate, predicted_rate),
        "trip_rmse": rmse(actual_trip, predicted_trip),
        "link_nrmse": nrmse(energy, predicted_energy),
        "trip_nrmse": nrmse(actual_trip, predicted_trip),
    }


def checks(predict: Predict, dataset_id: str) -> tuple[dict[str, float], str]:
    """Model-level checks beyond held-out accuracy. Returns (metrics, detail).

    The physics checks of `validator/physics.py`, over a synthetic sweep of
    links, with this dataset's vehicle constants from `vehicles.toml`. The
    metrics are `physics_pass`, `physics_violation_rate`,
    `long_link_violation_rate` and `length_invariance`; the detail names each
    failed check and its worst case.
    """
    from validator import physics

    report = physics.check_physics(predict, physics.load_vehicle(dataset_id))
    return report.metrics(), report.format()


def score_predictions(test_df: pd.DataFrame, predicted: np.ndarray) -> dict[str, float]:
    return evaluate(
        test_df[contract.TARGET].to_numpy(dtype=np.float64),
        np.asarray(predicted, dtype=np.float64),
        journey_id=test_df[contract.JOURNEY].to_numpy(),
        miles=test_df["miles"].to_numpy(dtype=np.float64),
    )
