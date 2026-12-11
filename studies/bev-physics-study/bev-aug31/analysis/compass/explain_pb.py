"""How the physics-bounded MLP prices a link, drawn from the trained model.

    pixi run python explain_pb.py

Reads each term straight from the network (`_PBNet.parts`), so the figure is
the model, not a re-derivation of it.

- top: the equation, each term marked fixed physics or learned
- one link of each kind, broken into its terms
- climbing and descending: the physics line the model cannot cross
- the dials the network sets, across speed

Writes img/compass-pb-explained.png.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

import common as C  # noqa: E402
import models as M  # noqa: E402
import plots as P  # noqa: E402
from common import physics  # noqa: E402

LINK_MI = 0.1
SPEED = 35.0
#: One colour per term, reference palette slots 1-5 in order.
TERM = {
    "cruise": ("Cruise", "#257de0"),
    "climb": ("Climb", "#f47230"),
    "descent": ("Descent saving", "#00b894"),
    "speed_up": ("Speed-up charge", "#f2a600"),
    "braking": ("Braking credit", "#ee7fac"),
}
SIGN = {"cruise": 1, "climb": 1, "descent": -1, "speed_up": 1, "braking": -1}
KWH = C.KWH_PER_GGE


@torch.no_grad()
def parts(model, prev, cur) -> dict[str, np.ndarray]:
    """Each term for links `cur`, each following the matching link in `prev`.

    `prev` and `cur` are (speed mph, grade %, miles) arrays of equal length.
    Rates come back in kWh per mile; dials as they are, 0 to 1.
    """

    def both(k: int) -> np.ndarray:
        return np.stack([prev[k], cur[k]], axis=1).ravel()

    frame = physics.build_frame(both(0), both(1), both(2))
    frame["journey_id"] = np.repeat(np.arange(len(cur[0])), 2)
    x, raw = model._x(frame)
    out = model.net.parts(torch.tensor(x[1::2]), torch.tensor(raw[1::2]))
    return {
        k: v.numpy() * (1.0 if k.startswith("dial_") else KWH) for k, v in out.items()
    }


def steady(n: int, speed, grade, miles=LINK_MI):
    s, g = np.broadcast_to(speed, n).astype(float), np.broadcast_to(grade, n)
    return (s, g.astype(float), np.full(n, miles))


def draw_equation(ax) -> None:
    ax.set_axis_off()
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.text(
        0.0,
        0.92,
        "Energy for a link = a physics formula; the network only sets the dials",
        fontsize=14,
        fontweight="bold",
        color=P.TEXT,
        va="top",
    )
    pieces = [
        ("energy\nper mile", None, ""),
        ("=", None, ""),
        ("cruise", "cruise", "air + rolling resistance\nfor this speed (fixed)"),
        ("+", None, ""),
        ("climb", "climb", "weight × height gained\n(fixed)"),
        ("−", None, ""),
        ("descent\nsaving", "descent", "at most the height lost\n(fixed)"),
        ("+", None, ""),
        (
            "speed-up\ncharge",
            "speed_up",
            "kinetic energy at this speed\n÷ link miles (fixed)",
        ),
        ("−", None, ""),
        (
            "braking\ncredit",
            "braking",
            "kinetic energy shed since\nthe last link ÷ miles (fixed)",
        ),
    ]
    widths = [0.07 if t is None else 0.03 for _, t, _ in pieces]
    widths = [
        0.075,
        0.025,
        0.125,
        0.025,
        0.125,
        0.025,
        0.125,
        0.025,
        0.155,
        0.025,
        0.155,
    ]
    x = 0.0
    for (label, term, note), w in zip(pieces, widths):
        if term is None:
            ax.text(
                x + w / 2,
                0.55,
                label,
                ha="center",
                va="center",
                fontsize=14 if len(label) == 1 else 12,
                color=P.TEXT,
                fontweight="bold" if len(label) == 1 else "normal",
            )
        else:
            color = TERM[term][1]
            ax.add_patch(
                FancyBboxPatch(
                    (x + 0.004, 0.40),
                    w - 0.008,
                    0.30,
                    boxstyle="round,pad=0,rounding_size=0.02",
                    facecolor=color,
                    alpha=0.16,
                    edgecolor="none",
                )
            )
            ax.add_patch(
                FancyBboxPatch(
                    (x + 0.004, 0.40),
                    w - 0.008,
                    0.035,
                    boxstyle="square,pad=0",
                    facecolor=color,
                    edgecolor="none",
                )
            )
            ax.text(
                x + w / 2,
                0.585,
                label,
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
                color=P.TEXT,
            )
            ax.text(
                x + w / 2,
                0.31,
                f"× a learned dial\n{note}",
                ha="center",
                va="top",
                fontsize=8.5,
                color=P.TEXT_2,
                linespacing=1.3,
            )
        x += w


def draw_links(ax, model) -> None:
    """Five 0.1-mile links, each split into its terms, in watt-hours."""
    cases = [
        ("Flat\n35 mph", (35, 0), (35, 0)),
        ("4% climb\n35 mph", (35, 4), (35, 4)),
        ("4% descent\n35 mph", (35, -4), (35, -4)),
        ("Speed-up\n25→45", (25, 0), (45, 0)),
        ("Slow-down\n45→25", (45, 0), (25, 0)),
    ]
    prev = tuple(np.array(v) for v in zip(*[(s, g, LINK_MI) for _, (s, g), _ in cases]))
    cur = tuple(np.array(v) for v in zip(*[(s, g, LINK_MI) for _, _, (s, g) in cases]))
    p = parts(model, prev, cur)
    wh = {k: 1000 * LINK_MI * p[k] * SIGN[k] for k in TERM}
    x = np.arange(len(cases))
    up, down = np.zeros(len(cases)), np.zeros(len(cases))
    for k, (name, color) in TERM.items():
        v = wh[k]
        base = np.where(v >= 0, up, down)
        ax.bar(
            x,
            v,
            bottom=base,
            width=0.6,
            color=color,
            edgecolor="white",
            linewidth=1.5,
            label=name,
        )
        up += np.maximum(v, 0)
        down += np.minimum(v, 0)
    total = sum(wh.values())
    ax.scatter(x, total, s=60, color=P.TEXT, zorder=5, label="Total the model charges")
    for xi, t, hi in zip(x, total, up):
        ax.annotate(
            f"{t:+.0f} Wh",
            (xi, hi),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            fontsize=9.5,
            color=P.TEXT,
            fontweight="bold",
        )
    # What physics allows for the change in speed itself.
    gained = 1000 * (C._kinetic_gge(45.0) - C._kinetic_gge(25.0)) * KWH
    limits = [
        (3, up[3], -gained / M.ETA, f"needs at least {gained / M.ETA:.0f} Wh"),
        (4, down[4], -M.ETA * gained, f"can return at most {M.ETA * gained:.0f} Wh"),
    ]
    for xi, low, level, text in limits[1:]:
        ax.plot(
            [xi - 0.42, xi + 0.42], [level, level], color=P.TEXT, lw=1.5, ls=(0, (3, 2))
        )
        ax.annotate(
            f"physics: the slow-down\n{text}",
            (xi, low),
            xytext=(0, -6),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=8.5,
            color=P.TEXT,
        )
    level = gained / M.ETA
    ax.plot([2.58, 3.42], [level, level], color=P.TEXT, lw=1.5, ls=(0, (3, 2)))
    ax.annotate(
        f"physics: the speed-up\nneeds at least {level:.0f} Wh",
        (2.58, level),
        xytext=(-6, 0),
        textcoords="offset points",
        ha="right",
        va="center",
        fontsize=8.5,
        color=P.TEXT,
    )
    ax.axhline(0, color=P.TEXT_2, lw=1)
    ax.set_xticks(x, [c[0] for c in cases], fontsize=9)
    ax.set_ylabel("watt-hours for a 0.1-mile link")
    ax.set_title("One 0.1-mile link of each kind, split into its terms")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(down.min() * 1.45, up.max() * 1.2)
    ax.legend(loc="lower left", fontsize=8.5, ncol=1)


def draw_grade(ax, model, forest, truth) -> None:
    """Rate against grade at steady 35 mph, with the line physics draws."""
    grades = np.linspace(-8, 8, 161)
    n = len(grades)
    p = parts(model, steady(n, SPEED, grades), steady(n, SPEED, grades))
    total = sum(SIGN[k] * p[k] for k in TERM)
    frame = physics.build_frame(np.full(n, SPEED), grades, np.full(n, LINK_MI))
    rf = forest.predict(frame) * KWH
    k_pot = M.K_POT * KWH
    flat = float(np.interp(0, grades, total))
    up = np.clip(grades, 0, None)
    lift = flat + k_pot * up
    fs = np.interp(grades, truth["grades_pct"], truth["speeds"][f"{SPEED:g}"])

    ax.fill_between(
        grades[grades >= 0],
        -1.5,
        lift[grades >= 0],
        color=P.BAD,
        label="Impossible for the model:\nbelow flat + lifting the car",
    )
    ax.plot(grades, fs, color=P.TEXT, lw=3.0, label="FASTSim")
    ax.plot(grades, rf, color=P.COLOR["rf"], lw=2.0, label="Random forest")
    ax.plot(
        grades, total, color=P.COLOR[P.FINAL_PB], lw=2.0, label="Physics-bounded MLP"
    )
    ax.axhline(0, color=P.TEXT_2, lw=1)
    ax.set(
        xlabel="grade (%)",
        ylabel="kWh per mile",
        title=f"A climb costs at least the lift ({SPEED:g} mph)",
        ylim=(-0.6, 1.0),
    )
    ax.legend(loc="upper left", fontsize=8.5)


def draw_dials(ax, model) -> None:
    """The dials across speed, for steady driving on 0.1-mile links."""
    speeds = np.linspace(5, 75, 141)
    n = len(speeds)
    p = parts(model, steady(n, speeds, 0.0), steady(n, speeds, 0.0))
    lines = [
        ("dial_cruise", "cruise", "-", "cruise: where between\nits floor and ceiling"),
        ("dial_climb_loss", "climb", "-", "climb: extra\ndrivetrain loss"),
        ("dial_descent_gentle", "descent", "-", "gentle descent:\nshare saved"),
        (
            "dial_descent_steep",
            "descent",
            (0, (4, 2)),
            "steep descent:\nshare recovered",
        ),
        ("dial_speed_up", "speed_up", "-", "speed-up: share\nof kinetic energy"),
    ]
    ends = []
    for key, term, style, label in lines:
        y = p[key]
        ax.plot(speeds, y, color=TERM[term][1], lw=2.0, ls=style)
        ends.append((float(y[-1]), label))
    # Labels at the right end, nudged apart from the top down.
    ends.sort(reverse=True)
    at = [min(e[0], 1.0) for e in ends]
    for i in range(1, len(at)):
        at[i] = min(at[i], at[i - 1] - 0.12)
    for (value, label), y in zip(ends, at):
        ax.annotate(
            label,
            (speeds[-1], value),
            xytext=(speeds[-1] + 3, y),
            textcoords="data",
            va="center",
            fontsize=8.5,
            color=P.TEXT,
            arrowprops={"arrowstyle": "-", "color": P.TEXT_2, "lw": 0.6},
        )
    ax.set(
        xlabel="speed (mph)",
        ylabel="dial setting (0 to 1)",
        title="The dials the network sets, by speed",
        xlim=(0, 108),
        ylim=(-0.05, 1.05),
        xticks=range(0, 80, 20),
    )


def main() -> None:
    model = M.PhysicsBoundedLoadMLP.load()
    forest = M.RandomForest.load()
    truth = json.loads((C.RESULTS_DIR / "fastsim_truth.json").read_text())
    truth = truth["steady_kwh_per_mi"]

    fig = plt.figure(figsize=(16, 9))  # 16:9, for a wide slide
    outer = fig.add_gridspec(2, 1, height_ratios=[0.42, 1.0], hspace=0.12)
    row = outer[1].subgridspec(1, 3, width_ratios=[1.15, 1.0, 1.05], wspace=0.3)
    draw_equation(fig.add_subplot(outer[0]))
    draw_links(fig.add_subplot(row[0, 0]), model)
    draw_grade(fig.add_subplot(row[0, 1]), model, forest, truth)
    draw_dials(fig.add_subplot(row[0, 2]), model)
    fig.text(
        0.01,
        0.005,
        "2017 Chevrolet Bolt. Every term is read from the trained model (variant pbl); "
        "FASTSim is the simulator's steady energy rate.",
        fontsize=8.5,
        color=P.TEXT_2,
    )
    P._save(fig, "compass-pb-explained.png")


if __name__ == "__main__":
    main()
