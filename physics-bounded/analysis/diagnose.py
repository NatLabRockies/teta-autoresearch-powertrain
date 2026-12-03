"""How much of the real data sits outside the envelope the model is confined to.

`physics.py` calibrates its allowances on sweep-*cell means* holding >= 30 links,
so an individual link is not guaranteed to fit. The model, by construction,
cannot leave the band — so any link whose ground truth sits outside it is error
the model family cannot remove at any capacity. This measures that.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import train  # noqa: E402
from plots import envelope  # noqa: E402


def main() -> None:
    df = train.load_data()
    speed = df["speed_mph"].to_numpy(dtype=float)
    grade = df["grade_percent"].to_numpy(dtype=float)
    miles = df["miles"].to_numpy(dtype=float)
    actual = df["energy_gge"].to_numpy(dtype=float)

    ceiling, floor = envelope(speed, grade, miles)
    over = actual > ceiling
    under = actual < floor
    outside = over | under

    n = len(df)
    print(f"links: {n:,}")
    print(f"  above ceiling: {over.sum():,} ({100 * over.mean():.3f}%)")
    print(f"  below floor:   {under.sum():,} ({100 * under.mean():.3f}%)")
    print(f"  outside band:  {outside.sum():,} ({100 * outside.mean():.3f}%)")

    # The unreachable error: how far outside, in rate terms, squared over all
    # links — the RMSE floor this model family cannot beat.
    excess = np.where(over, actual - ceiling, np.where(under, actual - floor, 0.0))
    rate_excess = excess / miles
    print(f"\nrmse contribution from the unreachable part alone: "
          f"{np.sqrt(np.mean(rate_excess ** 2)):.6f} GGE/mi")
    print(f"(reported model rmse: 0.005915)")

    # Which trips carry it.
    df = df.assign(excess_gge=excess, outside=outside)
    trips = df.groupby("journey_id", sort=False).agg(
        excess_gge=("excess_gge", "sum"),
        outside=("outside", "sum"),
        links=("miles", "size"),
        miles=("miles", "sum"),
        actual_gge=("energy_gge", "sum"),
    )
    worst = trips.reindex(trips["excess_gge"].abs().sort_values().index[::-1]).head(5)
    print("\nworst five trips by energy outside the band:")
    for journey_id, row in worst.iterrows():
        economy = row["actual_gge"] * 33.7 / max(row["miles"], 1e-9)
        print(
            f"  {str(journey_id)[:8]}  {row['miles']:7.1f} mi  "
            f"{row['links']:4.0f} links  actual {row['actual_gge']:8.3f} GGE  "
            f"({economy:6.2f} kWh/mi)  {row['outside']:4.0f} links outside  "
            f"excess {row['excess_gge']:+8.3f} GGE"
        )

    plausible = df.groupby("journey_id", sort=False).agg(
        gge=("energy_gge", "sum"), mi=("miles", "sum")
    )
    kwh_per_mi = plausible["gge"] * 33.7 / plausible["mi"].clip(lower=1e-9)
    print(
        f"\ntrip economy, kWh/mi: median {kwh_per_mi.median():.3f}, "
        f"p99 {kwh_per_mi.quantile(0.99):.3f}, max {kwh_per_mi.max():.3f}"
    )
    print(f"(a 2017 Bolt is about 0.25 kWh/mi)")


if __name__ == "__main__":
    main()
