"""Draw the figures the README shows, into img/.

    pixi run python plots.py

Needs the trained models (train.py) and results/ (evaluate.py).

- compass-trips.png     one held-out trip: cumulative energy, with elevation
- compass-physics.png   what each model charges for a climb as the link gets longer
- compass-scorecard.png link error and trip error side by side
"""

from __future__ import annotations

import sys

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

import common as C  # noqa: E402
import models as M  # noqa: E402

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
BAD = "#f3e3e3"  # recessive wash for the physically impossible region
#: The physics-bounded variant the figures show; the README tabulates the rest.
FINAL_PB = "pbl"
KEYS = ["rf", "dg", FINAL_PB]
#: Set a journey id to draw a particular trip; None picks one by rule.
TRIP: str | None = None
SHORT = {
    "rf": "Random forest",
    "dg": "MLP",
    "dgc": "Clamped MLP",
    FINAL_PB: "Physics-bounded MLP",
}
COLOR = {
    "rf": C.MODEL_COLORS["rf"],
    "dg": C.MODEL_COLORS["dg"],
    "dgc": C.MODEL_COLORS["dgc"],
    FINAL_PB: C.MODEL_COLORS["pb"],
}

#: Line style per model. The clamped MLP ("dgc", not drawn for now) is dashed,
#: since it sits on the plain MLP almost everywhere.
STYLE = {k: (0, (4, 2)) if k == "dgc" else "-" for k in [*KEYS, "dgc"]}

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": TEXT_2,
        "axes.labelcolor": TEXT,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "legend.frameon": False,
        "lines.linewidth": 2.0,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)


#: Figures are stored small: at most this wide, in this many colours. Charts
#: have few distinct colours, so a palette PNG stays sharp at a fraction of the size.
MAX_WIDTH_PX = 1600
COLOURS = 48


def _save(fig, name: str) -> None:
    C.IMG_DIR.mkdir(exist_ok=True)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png")
    plt.close(fig)
    image = Image.open(buffer).convert("RGB")
    if image.width > MAX_WIDTH_PX:
        height = round(image.height * MAX_WIDTH_PX / image.width)
        image = image.resize((MAX_WIDTH_PX, height), Image.Resampling.LANCZOS)
    image.quantize(
        colors=COLOURS, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
    ).save(C.IMG_DIR / name, optimize=True)
    print(f"wrote {C.IMG_DIR / name}")


# ---------------------------------------------------------------------------
# 1. Trips
# ---------------------------------------------------------------------------


def _running(t: pd.DataFrame, column: str) -> np.ndarray:
    """Cumulative kWh along a trip, starting at zero."""
    return np.r_[0, np.cumsum(t[column] * t["miles"])] * C.KWH_PER_GGE


def pick_trip(pred: pd.DataFrame) -> str:
    """The 8-45 mile trip where the RF strays furthest mid-trip, beyond what
    either MLP does, and still ends close to the truth. Scored as a share of
    the trip's energy.

    Chosen to show one effect, so it is the clearest case, not a typical one.
    """
    best, best_score = "", -np.inf
    for jid, t in pred.groupby("journey_id", sort=False):
        if not 8 <= t["miles"].sum() <= 45:
            continue
        t = t.sort_values("link_start_time")
        actual = _running(t, C.TARGET)
        err = {k: _running(t, f"pred_{k}") - actual for k in KEYS}
        score = (
            np.abs(err["rf"]).max()
            - max(np.abs(err[k]).max() for k in KEYS if k != "rf")
            - abs(err["rf"][-1])
        ) / actual[-1]
        if score > best_score:
            best, best_score = jid, score
    return best


def fig_trips(pred: pd.DataFrame) -> None:
    jid = TRIP or pick_trip(pred)
    t = pred[pred["journey_id"] == jid].sort_values("link_start_time")
    x = np.r_[0, t["miles"].cumsum().to_numpy()]
    actual = _running(t, C.TARGET)
    est = {k: _running(t, f"pred_{k}") for k in KEYS}
    fig, (top, low) = plt.subplots(
        2, 1, figsize=(8.5, 6.2), sharex=True, height_ratios=[3, 1.2]
    )

    top.plot(x, actual, color=TEXT, lw=2.6, label="Simulated (truth)")
    for k in KEYS:
        top.plot(x, est[k], color=COLOR[k], ls=STYLE[k], label=SHORT[k])
    top.set_ylabel("Cumulative energy (kWh)")
    top.set_title(f"One held-out trip, {x[-1]:.1f} mi: cumulative energy")
    top.legend(loc="upper left")
    top.text(
        0.98,
        0.04,
        "error at the end of the trip\n"
        + "\n".join(f"{SHORT[k]}: {(est[k] - actual)[-1]:+.2f} kWh" for k in KEYS),
        transform=top.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
        color=TEXT_2,
    )

    elev = np.r_[0, np.cumsum(t["grade_percent"] / 100 * t["miles"] * 5280)]
    low.fill_between(x, elev, elev.min(), color="#cfcfcf", lw=0)
    low.plot(x, elev, color=TEXT_2, lw=1.2)
    low.set_xlabel("Distance (mi)")
    low.set_ylabel("Elevation (ft,\nrelative)")
    fig.tight_layout()
    _save(fig, "compass-trips.png")


# ---------------------------------------------------------------------------
# 2. Physics: a climb as the link gets longer
# ---------------------------------------------------------------------------

SPEED = 35.0
GRADE = 4.0


def _rate(model, speed, grade, miles, convention="cruise") -> np.ndarray:
    frame, rows = C.synthetic_journeys(
        np.asarray(speed, float),
        np.asarray(grade, float),
        np.asarray(miles, float),
        convention,
    )
    return model.predict(frame)[rows]


def fig_physics(trained: dict) -> None:
    """A climb as the link gets longer: does the rate stay above the energy
    it takes to lift the car?"""
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    miles = np.geomspace(0.01, 5, 60)
    b = C.link_bounds(np.full_like(miles, SPEED), np.full_like(miles, GRADE), miles)
    lift = b["potential"] / miles * C.KWH_PER_GGE
    ax.axvspan(0.5, 5, color="#f4f4f4", lw=0)
    ax.text(
        4.5,
        0.97,
        "longer than any\ntraining link",
        transform=ax.get_xaxis_transform(),
        va="top",
        ha="right",
        fontsize=8.5,
        color=TEXT_2,
    )
    ax.fill_between(miles, 0, lift, color=BAD, lw=0)
    ax.plot(miles, lift, color=TEXT_2, lw=1, ls="--")
    ax.text(
        0.0115,
        lift[0] * 0.5,
        "impossible: less than the energy\nneeded to lift the car up the grade",
        fontsize=8.5,
        color=TEXT_2,
        va="center",
        ha="left",
    )
    top = 0.0
    for k in KEYS:
        rate = (
            _rate(
                trained[k],
                np.full_like(miles, SPEED),
                np.full_like(miles, GRADE),
                miles,
            )
            * C.KWH_PER_GGE
        )
        top = max(top, rate.max())
        ax.plot(miles, rate, color=COLOR[k], ls=STYLE[k], label=SHORT[k])
    ax.set_xscale("log")
    ax.set_ylim(0, top * 1.3)
    ax.set_xlim(0.01, 5)
    ax.set_xlabel("Link length (mi, log scale)")
    ax.set_ylabel("Energy rate (kWh/mi)")
    ax.set_title(f"A {GRADE:g}% climb at {SPEED:g} mph, by link length")
    ax.legend(loc="upper left", ncol=3, bbox_to_anchor=(0.0, -0.16))
    _save(fig, "compass-physics.png")


# ---------------------------------------------------------------------------
# 3. Scorecard
# ---------------------------------------------------------------------------


def rmse(pred: pd.DataFrame, key: str) -> tuple[float, float]:
    """RMSE of energy in kWh: per link, and per trip."""
    rate_error = (pred[f"pred_{key}"] - pred[C.TARGET]) * C.KWH_PER_GGE
    link_error = rate_error * pred["miles"]
    link = np.sqrt((link_error**2).mean())
    trip_error = link_error.groupby(pred["journey_id"]).sum()
    return float(link), float(np.sqrt((trip_error**2).mean()))


def fig_scorecard(pred: pd.DataFrame) -> None:
    scores = {k: rmse(pred, k) for k in KEYS}
    panels = [
        ("Link error (RMSE, kWh)", [scores[k][0] for k in KEYS], "{:.3f}"),
        ("Trip error (RMSE, kWh)", [scores[k][1] for k in KEYS], "{:.3f}"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    y = np.arange(len(KEYS))[::-1]
    for ax, (title, vals, fmt) in zip(axes, panels):
        ax.barh(y, vals, color=[COLOR[k] for k in KEYS], height=0.6)
        for yi, v in zip(y, vals):
            ax.text(v, yi, " " + fmt.format(v), va="center", fontsize=9, color=TEXT)
        ax.set_yticks(y, [SHORT[k] for k in KEYS] if ax is axes[0] else [])
        ax.set_title(title, fontsize=10)
        ax.set_axisbelow(True)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(vals) * 1.25)
        ax.locator_params(axis="x", nbins=4)
    fig.suptitle(
        "2017 Chevrolet Bolt, held-out trips",
        x=0.01,
        ha="left",
        fontsize=10,
        color=TEXT_2,
    )
    fig.tight_layout()
    _save(fig, "compass-scorecard.png")
    print({SHORT[k]: [round(v, 4) for v in scores[k]] for k in KEYS})


def main() -> None:
    pred = pd.read_parquet(C.RESULTS_DIR / "predictions.parquet")
    trained = {cls.key: cls.load() for cls in M.ALL if cls.key in KEYS}
    if "--scorecard" not in sys.argv:
        fig_trips(pred)
        fig_physics(trained)
    fig_scorecard(pred)


if __name__ == "__main__":
    main()
