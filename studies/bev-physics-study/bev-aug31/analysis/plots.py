"""Plot the fitted model against real trips and against the physics sweep.

Run `analysis/fit.py` first to cache a trained model.

Figures written to `analysis/figures/`:

  1_trip_profile.png      one held-out trip, energy accumulating over distance
  2_trip_grid.png         nine trips spanning the trip-error distribution
  3_sweep_envelope.png    synthetic links inside the legal energy band
  4_sweep_laws.png        the grade laws the bounds are built to enforce
  5_reachable.png         real links the band itself puts out of reach
  6_comparison.png        the RouteE RF and CNN, retrained on this split, beside it
  7_trip_models.png       all three models over one real trip
  8_hill.png              all three over a synthetic mile-up, mile-down hill

Figures 6-8 need `baselines.parquet` and `baseline_physics.json`, written by
`export_baselines.py` and `validate_baselines.py` from the routee-powertrain
environment once `train_baselines.py` has fit the two baselines on exactly
this model's training rows; they are skipped if the files are absent. The
baselines' split mask travels with their predictions, and is checked against
this model's before anything is compared.

Palette: slots 1-3 of the data-viz reference palette, used unchanged.
"""

from __future__ import annotations

import json
import pathlib
import sys

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import hill  # noqa: E402
import physics  # noqa: E402
import train  # noqa: E402
from harness import train_test_split  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
FIGURES = HERE / "figures"

ACTUAL = "#2a78d6"  # slot 1, blue
PREDICTED = "#eb6834"  # slot 2, orange
THIRD = "#1baf7a"  # slot 3, aqua
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#8a8984"
BAND = "#e6e5e0"
SURFACE = "#fcfcfb"

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#eceae4",
        "grid.linewidth": 0.8,
        "text.color": INK,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "font.size": 9,
        "axes.titlesize": 10,
        "legend.frameon": False,
        "lines.linewidth": 2.0,
    }
)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def load_model() -> tuple[torch.nn.Module, torch.Tensor, torch.Tensor, torch.device]:
    checkpoint = torch.load(HERE / "model.pt", map_location="cpu")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = train.PhysicsNet(len(train.NET_FEATURES)).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    print(f"loaded model: {checkpoint['epochs']} epochs, {checkpoint['seconds']:.0f}s")
    return model, checkpoint["mean"].to(device), checkpoint["std"].to(device), device


def make_scorers(model, mean, std, device):
    """`score` for frames that already carry derived columns; `predict` for raw."""

    @torch.no_grad()
    def score(frame: pd.DataFrame) -> np.ndarray:
        x, raw = train._columns(frame, device)
        return model((x - mean) / std, raw).cpu().numpy().astype(np.float64)

    def predict(frame: pd.DataFrame) -> np.ndarray:
        return score(train.add_features(frame))

    return score, predict


# ---------------------------------------------------------------------------
# The legal band, mirroring the `absolute_ceiling` / `absolute_floor` algebra
# in `physics.py` (the tiled block around line 583).
# ---------------------------------------------------------------------------


def envelope(
    speed_mph: np.ndarray, grade_percent: np.ndarray, miles: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Ceiling and floor on total link energy, in GGE."""
    velocity = speed_mph * physics.MPH_TO_MS
    potential = (
        physics.MASS_KG
        * physics.G
        * (miles * physics.MI_TO_M * grade_percent / 100.0)
        / physics.J_PER_GGE
    )
    kinetic = 0.5 * physics.EFFECTIVE_MASS_KG * velocity**2 / physics.J_PER_GGE
    transient = physics.TRANSIENT_KINETIC_MULTIPLE * kinetic
    resistance = (
        (physics.CRR * physics.MASS_KG * physics.G)
        + 0.5 * physics.AIR_DENSITY * physics.CDA_M2 * velocity**2
    ) * (miles * physics.MI_TO_M) / physics.J_PER_GGE
    seconds = np.divide(
        miles * physics.MI_TO_M,
        velocity,
        out=np.zeros_like(velocity, dtype=float),
        where=velocity > 0,
    )
    accessory = physics.ACCESSORY_WATTS * seconds / physics.J_PER_GGE

    ceiling = (
        np.maximum(potential, 0.0) + transient + resistance
    ) / physics.ETA_DRIVE + accessory
    floor = -physics.ETA_REGEN * (np.maximum(-potential, 0.0) + transient)
    return ceiling, floor


# ---------------------------------------------------------------------------
# The ABC road-load equation — an analytical reference with nothing learned
# ---------------------------------------------------------------------------
#
# Road-load force in the coastdown form `F = A + B*v + C*v^2`, in newtons with
# `v` in m/s. FASTSim parameterises the Bolt by `wheel_rr_coef` and drag area
# rather than by EPA coastdown coefficients, so A and C are derived from the
# same constants `physics.py` reads out of the vehicle file, and B is zero —
# FASTSim's road-load model has no velocity-linear term. Substituting a real
# measured (A, B, C) triple here is the only change needed to use one.

ABC_A = physics.CRR * physics.MASS_KG * physics.G
"""N — rolling resistance, constant in speed."""

ABC_B = 0.0
"""N per (m/s) — absent from FASTSim's model; present in a real coastdown fit."""

ABC_C = 0.5 * physics.AIR_DENSITY * physics.CDA_M2
"""N per (m/s)^2 — aerodynamic drag."""

MIN_SPEED_MS = 1e-3
"""Floor on speed, so a stationary link cannot divide by zero."""


def abc_energy_gge(
    speed_mph: np.ndarray, grade_percent: np.ndarray, miles: np.ndarray
) -> np.ndarray:
    """Link energy in GGE from the ABC road load, plus grade and accessories.

    Steady state by construction: no acceleration term, because a link average
    hides whatever transients it contains and the equation has no way to know.
    That is the point of showing it — it is what the textbook calculation gives
    before any model is fitted at all.

    Accessories are billed at `PWR_AUX_BASE_WATTS` (250 W), the simulator's own
    baseline draw, not the 2000 W the `physics.py` ceiling allows: this is an
    estimate of the energy, not a bound on it.
    """
    velocity = np.asarray(speed_mph, dtype=float) * physics.MPH_TO_MS
    metres = np.asarray(miles, dtype=float) * physics.MI_TO_M

    road = ABC_A + ABC_B * velocity + ABC_C * velocity**2
    # Same small-angle convention as `physics.py`: grade percent over 100.
    gravity = physics.MASS_KG * physics.G * np.asarray(grade_percent, dtype=float) / 100.0
    wheel_joules = (road + gravity) * metres

    # Tractive work is paid for through the driveline; a net-negative demand is
    # recovered through it, which is why the two efficiencies apply in opposite
    # directions rather than one dividing throughout.
    battery = np.where(
        wheel_joules >= 0.0,
        wheel_joules / physics.ETA_DRIVE,
        wheel_joules * physics.ETA_REGEN,
    )
    seconds = metres / np.maximum(velocity, MIN_SPEED_MS)
    battery = battery + physics.PWR_AUX_BASE_WATTS * seconds
    return battery / physics.J_PER_GGE


def sweep_rate(
    predict, speed_mph: float, grade_percent: np.ndarray, miles: np.ndarray
) -> np.ndarray:
    """Model rate (GGE/mi) over synthetic links, through the sweep's own frame."""
    grade_percent, miles = np.broadcast_arrays(
        np.asarray(grade_percent, dtype=float), np.asarray(miles, dtype=float)
    )
    frame = physics.build_frame(
        np.full(grade_percent.size, float(speed_mph)),
        grade_percent.ravel(),
        miles.ravel(),
    )
    return predict(frame).reshape(grade_percent.shape)


# ---------------------------------------------------------------------------
# Figure 1 & 2 — real trips
# ---------------------------------------------------------------------------


def trip_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per-journey actual and predicted totals, for choosing which to plot."""
    grouped = df.groupby("journey_id", sort=False)
    return pd.DataFrame(
        {
            "links": grouped.size(),
            "miles": grouped["miles"].sum(),
            "actual_gge": grouped["energy_gge"].sum(),
            "predicted_gge": grouped["predicted_gge"].sum(),
            "test_links": grouped["is_test"].sum(),
        }
    )


def plot_trip(journey: pd.DataFrame, journey_id, stats: pd.Series) -> None:
    """One trip: how energy accumulates over its length, predicted vs actual."""
    distance = np.concatenate([[0.0], np.cumsum(journey["miles"].to_numpy())])
    actual = np.concatenate([[0.0], np.cumsum(journey["energy_gge"].to_numpy())])
    predicted = np.concatenate(
        [[0.0], np.cumsum(journey["predicted_gge"].to_numpy())]
    )
    edges = distance
    test = journey["is_test"].to_numpy()

    fig, axes = plt.subplots(
        4, 1, figsize=(9.5, 9.0), sharex=True, height_ratios=[2.4, 2.0, 1.0, 1.0]
    )

    # -- cumulative energy ---------------------------------------------------
    ax = axes[0]
    ax.plot(distance, actual, color=ACTUAL, label="actual", zorder=3)
    ax.plot(distance, predicted, color=PREDICTED, label="model", zorder=4)
    ax.axhline(0.0, color=MUTED, linewidth=0.8, zorder=1)
    ax.set_ylabel("cumulative energy (GGE)")
    ax.legend(loc="upper left")
    ax.annotate(
        f"trip total  actual {stats['actual_gge']:.4f}  "
        f"model {stats['predicted_gge']:.4f} GGE",
        xy=(0.99, 0.04),
        xycoords="axes fraction",
        ha="right",
        color=INK_2,
    )
    ax.set_title(
        f"Trip {str(journey_id)[:8]} — {stats['links']:.0f} links, "
        f"{stats['miles']:.2f} mi ({stats['test_links']:.0f} held out)",
        loc="left",
        pad=10,
    )

    # -- per-link rate -------------------------------------------------------
    ax = axes[1]
    rate_actual = journey["energy_rate_gge"].to_numpy()
    rate_model = journey["predicted_rate"].to_numpy()
    ax.stairs(rate_actual, edges, color=ACTUAL, label="actual", zorder=3)
    ax.stairs(rate_model, edges, color=PREDICTED, label="model", zorder=4)
    ax.axhline(0.0, color=MUTED, linewidth=0.8, zorder=1)
    midpoints = 0.5 * (edges[:-1] + edges[1:])
    ax.plot(
        midpoints[test],
        rate_actual[test],
        linestyle="none",
        marker="o",
        markersize=4.5,
        markerfacecolor=ACTUAL,
        markeredgecolor=SURFACE,
        markeredgewidth=1.2,
        zorder=5,
        label="held-out link",
    )
    ax.set_ylabel("link rate (GGE/mi)")
    ax.legend(loc="upper left", ncols=3)

    # -- context: speed, then grade, on their own axes -----------------------
    ax = axes[2]
    ax.stairs(journey["speed_mph"].to_numpy(), edges, color=INK_2)
    ax.set_ylabel("speed (mph)")

    ax = axes[3]
    ax.stairs(journey["grade_percent"].to_numpy(), edges, color=INK_2, baseline=0.0)
    ax.axhline(0.0, color=MUTED, linewidth=0.8)
    ax.set_ylabel("grade (%)")
    ax.set_xlabel("distance along trip (mi)")

    for ax in axes:
        ax.set_xlim(edges[0], edges[-1])

    fig.suptitle(
        "Energy over distance on one trip: physics-structured model vs simulator",
        x=0.011,
        ha="left",
        fontsize=12,
        y=0.985,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(FIGURES / "1_trip_profile.png", dpi=170)
    plt.close(fig)


def plot_trip_grid(df: pd.DataFrame, trips: pd.DataFrame, chosen: list) -> None:
    """Nine trips across the error distribution, cumulative energy each."""
    fig, axes = plt.subplots(3, 3, figsize=(11.0, 8.0))
    for ax, journey_id in zip(axes.ravel(), chosen):
        journey = df[df["journey_id"] == journey_id]
        distance = np.concatenate([[0.0], np.cumsum(journey["miles"].to_numpy())])
        actual = np.concatenate([[0.0], np.cumsum(journey["energy_gge"].to_numpy())])
        predicted = np.concatenate(
            [[0.0], np.cumsum(journey["predicted_gge"].to_numpy())]
        )
        ax.plot(distance, actual, color=ACTUAL, linewidth=1.6)
        ax.plot(distance, predicted, color=PREDICTED, linewidth=1.6)
        ax.axhline(0.0, color=MUTED, linewidth=0.7)
        stats = trips.loc[journey_id]
        error = stats["predicted_gge"] - stats["actual_gge"]
        ax.set_title(
            f"{stats['miles']:.1f} mi · {stats['links']:.0f} links\n"
            f"error {error:+.4f} GGE",
            loc="left",
            fontsize=8.5,
            color=INK_2,
        )
        ax.tick_params(labelsize=8)
        ax.set_xlim(distance[0], distance[-1])

    for ax in axes[-1]:
        ax.set_xlabel("distance (mi)", fontsize=8.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("cumulative GGE", fontsize=8.5)

    handles = [
        plt.Line2D([], [], color=ACTUAL, linewidth=2, label="actual"),
        plt.Line2D([], [], color=PREDICTED, linewidth=2, label="model"),
    ]
    fig.legend(handles=handles, loc="upper right", ncols=2, bbox_to_anchor=(0.99, 0.99))
    fig.suptitle(
        "Nine trips, ordered by trip-total error — best row to worst row",
        x=0.011,
        ha="left",
        fontsize=12,
        y=0.985,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(FIGURES / "2_trip_grid.png", dpi=170)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3 & 4 — the physics sweep
# ---------------------------------------------------------------------------


def plot_envelope(predict) -> None:
    """Synthetic links: total energy against distance, inside the legal band."""
    speed = 35.0
    grades = [-4.0, 0.0, 4.0]
    miles = np.geomspace(0.01, 5.0, 60)

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.2), sharex=True)
    for ax, grade in zip(axes, grades):
        grade_column = np.full(miles.shape, grade)
        rate = sweep_rate(predict, speed, grade_column, miles)
        energy = rate * miles
        ceiling, floor = envelope(np.full(miles.shape, speed), grade_column, miles)

        ax.fill_between(
            miles, floor, ceiling, color=BAND, linewidth=0, label="physically legal"
        )
        ax.plot(miles, ceiling, color=MUTED, linewidth=1.0, linestyle=(0, (4, 3)))
        ax.plot(miles, floor, color=MUTED, linewidth=1.0, linestyle=(0, (4, 3)))
        ax.plot(miles, energy, color=PREDICTED, label="model", zorder=3)
        ax.axhline(0.0, color=MUTED, linewidth=0.8)
        ax.axvline(physics.TRAINING_MAX_MILES, color=THIRD, linewidth=1.2)
        ax.set_xscale("log")
        ax.set_xlabel("link length (mi, log)")
        ax.set_title(f"grade {grade:+.0f}%", loc="left")

    axes[0].set_ylabel("link energy (GGE)")
    axes[0].annotate(
        "trained\nonly here",
        xy=(0.61, 0.93),
        xycoords="axes fraction",
        ha="right",
        va="top",
        fontsize=8,
        color=THIRD,
    )
    handles = [
        plt.Line2D([], [], color=PREDICTED, linewidth=2, label="model"),
        plt.Rectangle((0, 0), 1, 1, color=BAND, label="physically legal band"),
        plt.Line2D(
            [], [], color=THIRD, linewidth=1.2, label="longest link ever trained on"
        ),
    ]
    fig.legend(handles=handles, loc="upper left", ncols=3, bbox_to_anchor=(0.011, 0.925))
    fig.suptitle(
        f"Synthetic links at {speed:.0f} mph: the model never leaves the legal band, "
        "even 10x past its training range",
        x=0.011,
        ha="left",
        fontsize=12,
        y=0.98,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    fig.savefig(FIGURES / "3_sweep_envelope.png", dpi=170)
    plt.close(fig)


def plot_laws(predict) -> None:
    """The grade laws the sigmoid bounds exist to enforce, plus what they cost."""
    speed = 35.0
    length = 0.25
    grades = np.linspace(-10.0, 10.0, 81)
    k_pot = physics.MASS_KG * physics.G * physics.MI_TO_M / 100.0 / physics.J_PER_GGE

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.0))

    # One call for every grade at this (speed, length), including level ground.
    # The network never sees grade, so a single batch makes the flat baseline
    # and the graded rates share bit-identical head outputs — comparing across
    # two separate calls instead reintroduces float32 batch noise around 1e-10,
    # which is larger than the margins being measured. `physics.py` sidesteps
    # this the same way, by scoring same-shaped flat/climb/descent grids.
    rate = sweep_rate(predict, speed, grades, np.full(grades.shape, length))
    level = int(np.argmin(np.abs(grades)))
    assert abs(grades[level]) < 1e-12, "grid must contain level ground exactly"
    flat = float(rate[level])

    # -- climb floor and grade monotonicity ----------------------------------
    ax = axes[0, 0]
    climbs = grades >= 0
    floor_line = flat + k_pot * grades[climbs]
    # Drawn wide and pale underneath, because the model sits almost exactly on
    # it — a thin dashed line would simply be hidden by the model's own curve.
    ax.plot(
        grades[climbs],
        floor_line,
        color=THIRD,
        linewidth=5.0,
        alpha=0.55,
        solid_capstyle="butt",
        label="climb floor: flat + mgh",
        zorder=2,
    )
    ax.plot(grades, rate, color=PREDICTED, label="model", zorder=3)
    ax.axhline(0.0, color=MUTED, linewidth=0.8)
    ax.set_xlabel("grade (%)")
    ax.set_ylabel("energy rate (GGE/mi)")
    ax.set_title("Steeper is never cheaper, and a climb\nalways pays at least mgh", loc="left")
    ax.legend(loc="upper left")

    # -- how much of the climb headroom is actually used ---------------------
    ax = axes[0, 1]
    margin = rate[climbs] - floor_line
    ax.plot(grades[climbs], margin, color=PREDICTED, zorder=3)
    ax.axhline(0.0, color=THIRD, linewidth=2.0, zorder=2)
    ax.set_xlabel("grade (%)")
    ax.set_ylabel("rate above the climb floor (GGE/mi)")
    ax.set_title(
        "The same curve, floor subtracted:\nthe model rides its own lower bound",
        loc="left",
    )
    ax.annotate(
        f"at +10% grade the model spends\n{margin[-1]:.2e} GGE/mi above bare mgh\n"
        f"({100 * margin[-1] / rate[climbs][-1]:.2f}% of the rate)",
        xy=(0.03, 0.93),
        xycoords="axes fraction",
        va="top",
        fontsize=8.5,
        color=INK_2,
    )

    # -- round-trip convexity ------------------------------------------------
    #
    # The grade grid is symmetric about level ground, so index `level + k` and
    # `level - k` are the two legs of the same hill — read off the one batch
    # rather than scored again.
    ax = axes[1, 0]
    up = grades[level:]
    climb = rate[level:] * length
    descend = rate[level::-1] * length
    ax.plot(up, climb + descend, color=PREDICTED, label="hill, both legs", zorder=3)
    ax.plot(
        up,
        np.full(up.shape, 2.0 * flat * length),
        color=THIRD,
        linewidth=2.0,
        label="same distance, flat",
        zorder=2,
    )
    ax.set_xlabel("hill grade (%)")
    ax.set_ylabel("round-trip energy (GGE)")
    ax.set_title("A hill and its return leg never cost\nless than flat ground", loc="left")
    ax.legend(loc="upper left")

    # -- length invariance, at the sweep cell where it is worst --------------
    #
    # Reproduces `physics.py`'s own statistic: the climb grid only, the spread
    # of the per-mile rate across lengths, scaled by the cell's mean *absolute*
    # rate. Scored as one grid, exactly as `validate` does.
    ax = axes[1, 1]
    sp, gm, di = (
        a.ravel()
        for a in np.meshgrid(
            physics.SPEEDS_MPH, physics.GRADES_PCT, physics.DISTANCES_MI, indexing="ij"
        )
    )
    grid = predict(physics.build_frame(sp, gm, di))
    worst = (None, None, -1.0)
    for cell_speed in np.unique(sp):
        for cell_grade in np.unique(gm):
            mask = (sp == cell_speed) & (gm == cell_grade)
            cell = grid[mask]
            scale = float(np.mean(np.abs(cell)))
            if scale > physics.TOL:
                spread = float(cell.max() - cell.min()) / scale
                if spread > worst[2]:
                    worst = (cell_speed, cell_grade, spread)
    cell_speed, cell_grade, spread = worst

    mask = (sp == cell_speed) & (gm == cell_grade)
    ax.plot(
        di[mask],
        grid[mask],
        color=PREDICTED,
        marker="o",
        markersize=5,
        markeredgecolor=SURFACE,
        markeredgewidth=1.0,
        zorder=3,
    )
    ax.axvline(physics.TRAINING_MAX_MILES, color=THIRD, linewidth=1.2)
    ax.set_xscale("log")
    ax.set_xlabel("link length (mi, log)")
    ax.set_ylabel("energy rate (GGE/mi)")
    ax.set_ylim(bottom=0.0)
    ax.set_title(
        "The open weakness: the per-mile rate still\ndepends on how the route was cut up",
        loc="left",
    )
    ax.annotate(
        f"worst cell: {cell_speed:.0f} mph, {cell_grade:+.1f}% grade\n"
        f"spread {spread:.3f} — this is the reported\nlength_invariance metric",
        xy=(0.97, 0.93),
        xycoords="axes fraction",
        ha="right",
        va="top",
        fontsize=8.5,
        color=INK_2,
    )
    print(f"length_invariance reproduced: {spread:.6f}")

    fig.suptitle(
        f"The grade laws, read off the model at {speed:.0f} mph over a "
        f"{length:.2f} mi link",
        x=0.011,
        ha="left",
        fontsize=12,
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIGURES / "4_sweep_laws.png", dpi=170)
    plt.close(fig)


def plot_reachable(df: pd.DataFrame) -> None:
    """Real links against the band. What sits outside it, the model cannot reach."""
    speed = df["speed_mph"].to_numpy(dtype=float)
    grade = df["grade_percent"].to_numpy(dtype=float)
    miles = df["miles"].to_numpy(dtype=float)
    actual_gge = df["energy_gge"].to_numpy(dtype=float)
    ceiling, floor = envelope(speed, grade, miles)
    over, under = actual_gge > ceiling, actual_gge < floor
    outside = over | under

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))

    # -- where in the speed range the unreachable links sit ------------------
    ax = axes[0]
    edges = np.arange(0.0, 75.0, 2.5)
    index = np.clip(np.digitize(speed, edges) - 1, 0, len(edges) - 2)
    total = np.bincount(index, minlength=len(edges) - 1)
    fraction = np.divide(
        np.bincount(index, weights=outside, minlength=len(edges) - 1),
        total,
        out=np.zeros(len(edges) - 1),
        where=total > 0,
    )
    ax.stairs(100 * fraction, edges, fill=True, color=PREDICTED, alpha=0.85)
    ax.set_xlabel("link average speed (mph)")
    ax.set_ylabel("links outside the band (%)")
    ax.set_title(
        f"{100 * outside.mean():.2f}% of real links fall outside the band\n"
        "the model is confined to — mostly the slow ones",
        loc="left",
    )

    # -- how far outside, against the model's own error ----------------------
    ax = axes[1]
    excess = np.where(over, actual_gge - ceiling, np.where(under, actual_gge - floor, 0.0))
    rate_excess = excess / miles
    residual = df["energy_rate_gge"].to_numpy(dtype=float) - df[
        "predicted_rate"
    ].to_numpy(dtype=float)
    bins = np.linspace(-0.06, 0.06, 121)
    ax.hist(
        residual, bins=bins, color=ACTUAL, alpha=0.85, label="model residual", log=True
    )
    ax.hist(
        rate_excess[outside],
        bins=bins,
        color=PREDICTED,
        alpha=0.85,
        label="unreachable part",
        log=True,
    )
    ax.set_xlabel("GGE/mi")
    ax.set_ylabel("links (log)")
    ax.set_title(
        f"Unreachable error is {np.sqrt(np.mean(rate_excess ** 2)):.6f} GGE/mi rms,\n"
        f"about {100 * np.mean(rate_excess ** 2) / np.mean(residual ** 2):.0f}% of "
        "the model's squared error",
        loc="left",
    )
    ax.legend(loc="upper left")

    fig.suptitle(
        "The price of the guarantee: error the model family cannot remove",
        x=0.011,
        ha="left",
        fontsize=12,
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIGURES / "5_reachable.png", dpi=170)
    plt.close(fig)


def merge_baselines(df: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """Attach the baseline predictions to `df`, link for link.

    `(journey_id, link_start_time)` is unique in the dataset, so this merge
    does not depend on either project's row ordering. Every link must be
    scored, and the baselines' own split mask must be the one drawn here —
    otherwise "held out" would mean different rows for different models.
    """
    merged = df.merge(
        scores[["journey_id", "link_start_time", "is_test", "rf_gge", "cnn_gge"]],
        on=["journey_id", "link_start_time"],
        how="inner",
        suffixes=("", "_baseline"),
        validate="one_to_one",
    )
    if len(merged) != len(df):
        raise ValueError(
            f"baselines cover {len(merged):,} of {len(df):,} links; "
            "rerun export_baselines.py"
        )
    if not np.array_equal(merged["is_test"], merged["is_test_baseline"]):
        raise ValueError(
            "the baselines were trained on a different split from this model; "
            "rerun train_baselines.py"
        )
    return merged.drop(columns=["is_test_baseline"])


def plot_comparison(df: pd.DataFrame, predict) -> None:
    """The RouteE RF and CNN, retrained on this model's split, beside it."""
    baselines = HERE / "baselines.parquet"
    reports = HERE / "baseline_physics.json"
    if not baselines.exists() or not reports.exists():
        print("baseline artefacts missing — skipping comparison figure")
        return

    scores = pd.read_parquet(baselines)
    blob = json.loads(reports.read_text())

    merged = merge_baselines(df, scores)
    held_out = merged[merged["is_test"]].copy()
    print(f"comparison on {len(held_out):,} held-out links")

    miles = held_out["miles"].to_numpy()
    series = {
        "PhysicsMLP\n(this model)": held_out["predicted_rate"].to_numpy(),
        "RouteE RF\n(retrained)": held_out["rf_gge"].to_numpy() / miles,
        "RouteE CNN\n(retrained)": held_out["cnn_gge"].to_numpy() / miles,
    }
    keys = {"PhysicsMLP\n(this model)": None, "RouteE RF\n(retrained)": "rf",
            "RouteE CNN\n(retrained)": "cnn"}
    colors = [PREDICTED, ACTUAL, THIRD]
    actual = held_out[train.TARGET].to_numpy()
    journey = held_out["journey_id"].to_numpy()

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 9.0))

    # -- link-level accuracy -------------------------------------------------
    ax = axes[0, 0]
    link = [float(np.sqrt(np.mean((actual - p) ** 2))) for p in series.values()]
    ax.bar(range(3), link, color=colors, width=0.6)
    for i, value in enumerate(link):
        ax.annotate(
            f"{value:.5f}", xy=(i, value), xytext=(0, 4), textcoords="offset points",
            ha="center", fontsize=9, color=INK,
        )
    ax.set_xticks(range(3), list(series), fontsize=8.5)
    ax.set_ylabel("link rate RMSE (GGE/mi)")
    ax.set_ylim(0, max(link) * 1.18)
    ax.set_title("Link accuracy — lower is better", loc="left")

    # -- trip-level accuracy -------------------------------------------------
    ax = axes[0, 1]
    trip = []
    for pred in series.values():
        frame = pd.DataFrame(
            {
                "journey_id": journey,
                "a": actual * miles,
                "p": pred * miles,
            }
        ).groupby("journey_id", sort=False)[["a", "p"]].sum()
        trip.append(
            float(np.sqrt(np.mean((frame["a"] - frame["p"]).to_numpy() ** 2)))
        )
    ax.bar(range(3), trip, color=colors, width=0.6)
    for i, value in enumerate(trip):
        ax.annotate(
            f"{value:.5f}", xy=(i, value), xytext=(0, 4), textcoords="offset points",
            ha="center", fontsize=9, color=INK,
        )
    ax.set_xticks(range(3), list(series), fontsize=8.5)
    ax.set_ylabel("trip total RMSE (GGE)")
    ax.set_ylim(0, max(trip) * 1.18)
    ax.set_title(
        "Trip accuracy — partial trips, held-out links only", loc="left"
    )

    # -- physics, check by check ---------------------------------------------
    ax = axes[1, 0]
    own = physics.check_physics(predict)
    rates = {"PhysicsMLP\n(this model)": {c.name: c.violation_rate for c in own.checks}}
    for label, key in keys.items():
        if key is not None:
            rates[label] = {
                c["name"]: (c["n_violations"] / c["n_tested"] if c["n_tested"] else 0.0)
                for c in blob[key]["checks"]
            }
    names = [c.name for c in own.checks]
    positions = np.arange(len(names))
    height = 0.26
    for offset, (label, color) in enumerate(zip(series, colors)):
        ax.barh(
            positions + (offset - 1) * height,
            [100 * rates[label].get(n, 0.0) for n in names],
            height=height,
            color=color,
            label=label.replace("\n", " "),
        )
    ax.set_yticks(positions, names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("sweep cases violating the law (%)")
    clean = [
        label.split("\n")[0]
        for label in series
        if all(rate == 0.0 for rate in rates[label].values())
    ]
    if clean == ["PhysicsMLP"]:
        verdict = "this model\nis the only one at zero"
    elif clean:
        verdict = "at zero: " + ", ".join(clean)
    else:
        verdict = "no model\nis at zero"
    ax.set_title(f"Physical law on the synthetic sweep — {verdict}", loc="left")
    ax.legend(fontsize=8, loc="upper right")

    # -- the sweep curve, against the legal band -----------------------------
    ax = axes[1, 1]
    sweep = blob["rf"]["sweep"]
    sp = np.array(sweep["speed_mph"])
    gm = np.array(sweep["grade_percent"])
    di = np.array(sweep["miles"])
    # The cell where the baselines stray furthest outside the band, summed
    # over both of them, so the panel shows what the check table counts
    # rather than a case where they happen to fit. Measured on the climb
    # grid, in GGE, relative to the band at each length.
    band_ceiling, band_floor = envelope(sp, gm, di)
    excursion = np.zeros(sp.shape)
    for key in ("rf", "cnn"):
        energy = np.array(blob[key]["sweep"]["climb_rate"]) * di
        excursion += np.maximum(energy - band_ceiling, 0.0) + np.maximum(
            band_floor - energy, 0.0
        )
    cells = pd.DataFrame({"speed": sp, "grade": gm, "excess": excursion})
    worst_cell = cells.groupby(["speed", "grade"])["excess"].sum().idxmax()
    speed, grade = (float(v) for v in worst_cell)
    mask = (sp == speed) & (gm == grade)
    order = np.argsort(di[mask])
    lengths = di[mask][order]

    ceiling, floor = envelope(
        np.full(lengths.shape, speed), np.full(lengths.shape, grade), lengths
    )
    ax.fill_between(lengths, floor, ceiling, color=BAND, linewidth=0, zorder=1)
    ax.plot(lengths, ceiling, color=MUTED, linewidth=1.0, linestyle=(0, (4, 3)))
    ax.plot(lengths, floor, color=MUTED, linewidth=1.0, linestyle=(0, (4, 3)))

    mine = sweep_rate(
        predict, speed, np.full(lengths.shape, grade), lengths
    ) * lengths
    ax.plot(lengths, mine, color=PREDICTED, zorder=4, label="PhysicsMLP")
    for key, color, label in (("rf", ACTUAL, "RouteE RF"), ("cnn", THIRD, "RouteE CNN")):
        rate = np.array(blob[key]["sweep"]["climb_rate"])[mask][order]
        ax.plot(lengths, rate * lengths, color=color, zorder=3, label=label)
    ax.axvline(physics.TRAINING_MAX_MILES, color=MUTED, linewidth=1.0)
    ax.set_xscale("log")
    ax.set_xlabel("link length (mi, log)")
    ax.set_ylabel("link energy (GGE)")
    ax.set_title(
        f"A {grade:.1f}% climb at {speed:.0f} mph, the cell where the baselines\n"
        "leave the band furthest; the structured model cannot leave it",
        loc="left",
    )
    ax.legend(fontsize=8.5, loc="upper left")

    fig.suptitle(
        "RouteE RF and CNN, retrained on the same data, vs the physics-structured model",
        x=0.011,
        ha="left",
        fontsize=13,
        y=0.99,
    )
    fig.text(
        0.011,
        0.005,
        "Baselines fit by analysis/train_baselines.py with routee-powertrain on exactly "
        "this model's training links (the seed-42 row split; the CNN's five-link windows "
        "come from the unsplit journeys, as this\nmodel's neighbour features do), and "
        "scored on the same held-out links. Inputs are speed, grade and distance, as in the "
        "published fe510e40 variant; target energy_gge, no real-world\nadjustment. "
        "Hyperparameters are routee-powertrain's defaults, with the CNN at 200 epochs and "
        "batch 4096 as its docs prescribe for this dataset. This model also sees neighbour "
        "speeds and geometry.",
        fontsize=7.5,
        color=INK_2,
        va="bottom",
    )
    fig.tight_layout(rect=(0, 0.045, 1, 0.965))
    fig.savefig(FIGURES / "6_comparison.png", dpi=170)
    plt.close(fig)


def plot_trip_models(journey: pd.DataFrame, journey_id, scores: pd.DataFrame) -> None:
    """All three models against the simulator on one real trip."""
    merged = merge_baselines(journey, scores)

    miles = merged["miles"].to_numpy()
    edges = np.concatenate([[0.0], np.cumsum(miles)])
    actual = merged["energy_gge"].to_numpy()
    abc = abc_energy_gge(
        merged["speed_mph"].to_numpy(),
        merged["grade_percent"].to_numpy(),
        miles,
    )
    series = {
        "PhysicsMLP": (merged["predicted_gge"].to_numpy(), PREDICTED),
        "RouteE RF": (merged["rf_gge"].to_numpy(), ACTUAL),
        "RouteE CNN": (merged["cnn_gge"].to_numpy(), THIRD),
        "ABC road load": (abc, INK_2),
    }

    fig, axes = plt.subplots(
        3, 1, figsize=(9.5, 8.0), sharex=True, height_ratios=[2.4, 2.0, 1.0]
    )

    # -- cumulative energy ---------------------------------------------------
    ax = axes[0]
    ax.plot(
        edges, np.concatenate([[0.0], np.cumsum(actual)]),
        color=INK, linewidth=2.4, label="actual (simulator)", zorder=5,
    )
    for label, (values, color) in series.items():
        ax.plot(
            edges, np.concatenate([[0.0], np.cumsum(values)]),
            color=color, label=label, zorder=4,
            linestyle=(0, (5, 2)) if label.startswith("ABC") else "-",
        )
    ax.axhline(0.0, color=MUTED, linewidth=0.8, zorder=1)
    ax.set_ylabel("cumulative energy (GGE)")
    ax.legend(loc="upper left", ncols=2)
    ax.set_title(
        f"Trip {str(journey_id)[:8]} — {len(merged)} links, {miles.sum():.2f} mi",
        loc="left", pad=10,
    )

    # -- running error, which is what a router would accumulate --------------
    ax = axes[1]
    for label, (values, color) in series.items():
        ax.plot(
            edges, np.concatenate([[0.0], np.cumsum(values - actual)]),
            color=color, label=label, zorder=3,
            linestyle=(0, (5, 2)) if label.startswith("ABC") else "-",
        )
    ax.axhline(0.0, color=INK, linewidth=1.4, zorder=2)
    ax.set_ylabel("cumulative error (GGE)")
    short = {
        "PhysicsMLP": "MLP",
        "RouteE RF": "RF",
        "RouteE CNN": "CNN",
        "ABC road load": "ABC",
    }
    ax.set_title(
        "Running error against the simulator — trip totals "
        + ",  ".join(
            f"{short[label]} {values.sum() - actual.sum():+.4f}"
            for label, (values, _) in series.items()
        )
        + " GGE",
        loc="left", fontsize=9,
    )

    # -- context -------------------------------------------------------------
    ax = axes[2]
    ax.stairs(merged["grade_percent"].to_numpy(), edges, color=INK_2, baseline=0.0)
    ax.axhline(0.0, color=MUTED, linewidth=0.8)
    ax.set_ylabel("grade (%)")
    ax.set_xlabel("distance along trip (mi)")

    for ax in axes:
        ax.set_xlim(edges[0], edges[-1])

    fig.suptitle(
        "Three models and the ABC road load over one real trip",
        x=0.011, ha="left", fontsize=12, y=0.985,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(FIGURES / "7_trip_models.png", dpi=170)
    plt.close(fig)


def plot_hill(predict) -> None:
    """One mile up and one mile back down, as a single two-link trip."""
    reports = HERE / "baseline_physics.json"
    if not reports.exists():
        print("baseline artefacts missing — skipping hill figure")
        return
    blob = json.loads(reports.read_text())
    if "hill" not in blob.get("rf", {}):
        print("baseline hill predictions missing — skipping hill figure")
        return

    speed = blob["rf"]["hill"]["speed_mph"]
    grades = np.array(blob["rf"]["hill"]["grades"])
    frame = hill.hill_frames(np.array([speed]), grades)
    up, down = hill.leg_masks(frame)
    miles = frame["miles"].to_numpy()

    rates = {"PhysicsMLP": predict(frame)}
    for key, label in (("rf", "RouteE RF"), ("cnn", "RouteE CNN")):
        rates[label] = np.array(blob[key]["hill"]["rate"])
    # The analytical reference, as a rate so it slots in beside the models.
    rates["ABC road load"] = (
        abc_energy_gge(
            frame["speed_mph"].to_numpy(), frame["grade_percent"].to_numpy(), miles
        )
        / miles
    )
    colors = {
        "PhysicsMLP": PREDICTED,
        "RouteE RF": ACTUAL,
        "RouteE CNN": THIRD,
        "ABC road load": INK_2,
    }
    styles = {label: ((0, (5, 2)) if label.startswith("ABC") else "-") for label in rates}

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))

    # -- the profile over one representative hill ---------------------------
    ax = axes[0]
    target = 4.0
    pick = int(np.argmin(np.abs(grades - target)))
    grade = grades[pick]
    legs = slice(2 * pick, 2 * pick + 2)
    edges = np.array([0.0, miles[legs][0], miles[legs].sum()])
    for label, rate in rates.items():
        energy = rate[legs] * miles[legs]
        ax.plot(
            edges, np.concatenate([[0.0], np.cumsum(energy)]),
            color=colors[label], marker="o", markersize=5,
            markeredgecolor=SURFACE, markeredgewidth=1.0, label=label, zorder=3,
            linestyle=styles[label],
        )
    ax.axhline(0.0, color=MUTED, linewidth=0.8)
    ax.axvline(miles[legs][0], color=MUTED, linewidth=1.0, linestyle=(0, (4, 3)))
    ax.annotate(
        f"crest\n{grade:.0f}% up, then {grade:.0f}% down",
        xy=(miles[legs][0], 0.09), xycoords=("data", "axes fraction"),
        ha="center", va="bottom", fontsize=8.5, color=INK_2,
    )
    ax.set_xlabel("distance along the out-and-back (mi)")
    ax.set_ylabel("cumulative energy (GGE)")
    ax.set_title(
        f"A {grade:.0f}% hill at {speed:.0f} mph: energy up, then\n"
        "what comes back on the way down",
        loc="left",
    )
    ax.legend(loc="upper left")

    # -- the round trip against flat ground, over every grade ---------------
    #
    # Plotted as the margin the `round_trip_convexity` check actually measures:
    # the hill's total minus the same trip at 0% grade, per model, so each is
    # judged against its own level ground rather than a shared reference.
    ax = axes[1]
    level = grades == 0.0
    for label, rate in rates.items():
        total = (rate * miles).reshape(-1, 2).sum(axis=1)
        ax.plot(
            grades, total - float(total[level][0]),
            color=colors[label], label=label, zorder=3,
            linestyle=styles[label],
        )
    ax.axhline(0.0, color=INK, linewidth=1.6, zorder=2)
    ax.annotate(
        "flat ground — below this line the hill is free",
        xy=(1.0, 0.0), xycoords=("axes fraction", "data"),
        xytext=(-4, -6), textcoords="offset points",
        ha="right", va="top", fontsize=8.5, color=INK,
    )
    ax.set_xlabel("hill grade (%)")
    ax.set_ylabel("round trip minus flat ground (GGE)")
    ax.set_title(
        "What the hill costs over and above flat ground.\n"
        "Negative is energy from nowhere",
        loc="left",
    )
    ax.legend(loc="upper left", fontsize=8.5)

    fig.suptitle(
        "One mile up, one mile down — scored as a single two-link trip",
        x=0.011, ha="left", fontsize=12, y=0.98,
    )
    fig.text(
        0.011, 0.005,
        "Both legs live in one journey, so the CNN's five-link lookback holds the "
        "climb when it is asked about the descent; its window is zero-padded "
        "before the climb.\nThe flat-ground reference on the right is the same "
        "two-link trip at 0% grade, scored per model — each model is compared "
        "against its own level ground.",
        fontsize=7.5, color=INK_2, va="bottom",
    )
    fig.tight_layout(rect=(0, 0.055, 1, 0.95))
    fig.savefig(FIGURES / "8_hill.png", dpi=170)
    plt.close(fig)


# ---------------------------------------------------------------------------


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    model, mean, std, device = load_model()
    score, predict = make_scorers(model, mean, std, device)

    df = train.add_features(train.load_data())
    # The same mask `harness.train_test_split` draws, so a link can be labelled
    # held-out without splitting the frame — a trip needs all of its links in
    # time order, and neighbour features must come from the unsplit frame.
    df = df.reset_index(drop=True)
    df["is_test"] = np.random.default_rng(42).random(len(df)) < 0.2

    train_df, test_df = train_test_split(df, test_size=0.2, random_seed=42)
    predicted = score(test_df)
    actual = test_df[train.TARGET].to_numpy(dtype=np.float64)
    print(f"held-out link rmse: {np.sqrt(np.mean((actual - predicted) ** 2)):.6f}")

    df["predicted_rate"] = score(df)
    df["predicted_gge"] = df["predicted_rate"] * df["miles"].to_numpy()

    trips = trip_table(df)
    # A trip worth plotting: long enough to have shape, short enough to read,
    # and with real held-out coverage.
    eligible = trips[
        (trips["links"].between(40, 160))
        & (trips["miles"] > 2.0)
        & (trips["test_links"] >= 8)
    ].copy()
    eligible["error"] = eligible["predicted_gge"] - eligible["actual_gge"]
    ordered = eligible.reindex(eligible["error"].abs().sort_values().index)
    print(f"{len(ordered)} eligible trips")

    # The median-error trip: typical, not cherry-picked.
    typical = ordered.index[len(ordered) // 2]
    journey = df[df["journey_id"] == typical]
    plot_trip(journey, typical, trips.loc[typical])

    # Nine trips walking the error distribution from best to worst.
    positions = np.linspace(0, len(ordered) - 1, 9).round().astype(int)
    plot_trip_grid(df, trips, list(ordered.index[positions]))

    plot_envelope(predict)
    plot_laws(predict)
    plot_reachable(df)
    plot_comparison(df, predict)
    if (HERE / "baselines.parquet").exists():
        plot_trip_models(journey, typical, pd.read_parquet(HERE / "baselines.parquet"))
    plot_hill(predict)
    print(f"figures written to {FIGURES}")


if __name__ == "__main__":
    main()
