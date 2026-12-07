"""A least-energy choice between two roads, priced by each model.

    python route_fastsim.py             # once, in a FASTSim environment
    pixi run python route_search.py

Two towns joined by two roads of the same length, driven at the same speed:
one climbs over a long hill, the other stays in the valley. The only
difference between them is the hill.

The search prices links the way RouteE Compass does: one edge at a time, given
the edge it arrived from. A search state is therefore a directed edge, not a
node. Edge energies can be negative (regen), so the search is label-correcting
rather than Dijkstra.

The truth comes from FASTSim, the simulator the training data came from:
route_fastsim.py tabulates its steady energy rate by speed and grade. The same
search run on that table gives the true least-energy road, and the table
prices whichever road a model picks.

Writes results/route_search.json and ../img/compass-route-search.png.
"""

from __future__ import annotations

import json
from collections import deque

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402

import common as C  # noqa: E402
import models as M  # noqa: E402
import plots as P  # noqa: E402
from common import physics  # noqa: E402

HILL_FT = 450.0
HILL_SIGMA_MI = (1.7, 0.8)  # half-widths of the hill, east-west and north-south
HILL_AT = (0.0, 1.2)  # miles
TARGET_LINK_MI = 0.3
SPEEDS = [20.0, 35.0, 50.0, 65.0]
FIGURE_SPEED = 20.0
FT_PER_MI = 5280.0

START = (-3.0, 0.0)
END = (3.0, 0.0)
_NORTH = [(-1.8, 0.75), (-0.6, 1.15), (0.6, 1.2), (1.8, 0.8)]
#: Two roads, as points each one passes through (miles). They are mirror
#: images, so they are the same length: one crosses the hill, one stays in the
#: valley.
ROADS = {
    "Hill road": [START, *_NORTH, END],
    "Valley road": [START, *[(x, -y) for x, y in _NORTH], END],
}


# --- the network ---------------------------------------------------------------


def elevation_ft(x_mi: np.ndarray, y_mi: np.ndarray) -> np.ndarray:
    """One long hill, north of the straight line between the towns."""
    r2 = ((x_mi - HILL_AT[0]) / HILL_SIGMA_MI[0]) ** 2 + (
        (y_mi - HILL_AT[1]) / HILL_SIGMA_MI[1]
    ) ** 2
    return HILL_FT * np.exp(-r2 / 2)


def road_points(through: list[tuple[float, float]]) -> np.ndarray:
    """A smooth curve through the given points, cut into near-equal links."""
    pts = np.asarray(through, dtype=float)
    chord = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    fine = CubicSpline(chord, pts, bc_type="natural")(np.linspace(0, chord[-1], 2000))
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(fine, axis=0), axis=1))]
    n_links = max(1, round(along[-1] / TARGET_LINK_MI))
    cuts = np.linspace(0, along[-1], n_links + 1)
    return np.stack([np.interp(cuts, along, fine[:, k]) for k in (0, 1)], axis=1)


def build_network() -> dict:
    """Each road is a chain of two-way links; roads meet at the two ends."""
    xy: list[tuple[float, float]] = [START, END]
    tail, head, miles, road = [], [], [], []
    for name, through in ROADS.items():
        pts = road_points(through)
        ids = [0] + list(range(len(xy), len(xy) + len(pts) - 2)) + [1]
        xy += [tuple(p) for p in pts[1:-1]]
        for a, b, length in zip(
            ids[:-1], ids[1:], np.linalg.norm(np.diff(pts, axis=0), axis=1)
        ):
            tail += [a, b]
            head += [b, a]
            miles += [length, length]
            road += [name, name]
    xy_arr = np.array(xy)
    tail, head, miles = np.array(tail), np.array(head), np.array(miles)
    elev = elevation_ft(xy_arr[:, 0], xy_arr[:, 1])
    grade = (elev[head] - elev[tail]) / (miles * FT_PER_MI) * 100.0
    # (previous edge, edge) pairs a route may contain: no U-turns.
    out_edges = [np.flatnonzero(tail == n) for n in range(len(xy_arr))]
    pairs = np.array(
        [
            (p, e)
            for p in range(len(tail))
            for e in out_edges[head[p]]
            if head[e] != tail[p]
        ]
    )
    return {
        "xy": xy_arr,
        "elev": elev,
        "tail": tail,
        "head": head,
        "miles": miles,
        "road": road,
        "grade": grade,
        "pairs": pairs,
        "origin": 0,
        "dest": 1,
    }


# --- pricing -------------------------------------------------------------------


def price_pairs(model, net: dict, speed: float) -> tuple[np.ndarray, np.ndarray]:
    """kWh for each (previous edge, edge) pair, and for each edge as a first edge.

    The first edge is priced as if the car were already cruising: preceded by
    an identical edge. That keeps a launch from rest out of the comparison.
    """
    g, mi = net["grade"], net["miles"]
    out = []
    for prev, cur in ((net["pairs"][:, 0], net["pairs"][:, 1]), (None, None)):
        if prev is None:
            prev = cur = np.arange(len(g))
        grades = np.stack([g[prev], g[cur]], axis=1).ravel()
        lengths = np.stack([mi[prev], mi[cur]], axis=1).ravel()
        frame = physics.build_frame(np.full(grades.shape, speed), grades, lengths)
        frame["journey_id"] = np.repeat(np.arange(len(cur)), 2)
        rate = model.predict(frame)[1::2]
        out.append(rate * mi[cur] * C.KWH_PER_GGE)
    return out[0], out[1]


# --- the search ----------------------------------------------------------------


def least_energy_route(net: dict, pair_kwh: np.ndarray, first_kwh: np.ndarray):
    """Label-correcting search over directed edges. Returns (edges, kWh)."""
    n_edges = len(net["tail"])
    successors: list[list[tuple[int, float]]] = [[] for _ in range(n_edges)]
    for (p, e), cost in zip(net["pairs"], pair_kwh):
        successors[p].append((int(e), float(cost)))
    best = np.full(n_edges, np.inf)
    parent = np.full(n_edges, -1)
    relaxed = np.zeros(n_edges, dtype=int)
    queue: deque[int] = deque()
    for e in np.flatnonzero(net["tail"] == net["origin"]):
        best[e] = first_kwh[e]
        queue.append(int(e))
    while queue:
        p = queue.popleft()
        relaxed[p] += 1
        if relaxed[p] > n_edges:
            raise RuntimeError("the model prices a loop below zero energy")
        if net["head"][p] == net["dest"]:
            continue
        for e, cost in successors[p]:
            if best[p] + cost < best[e] - 1e-12:
                best[e] = best[p] + cost
                parent[e] = p
                queue.append(e)
    arrivals = np.flatnonzero(net["head"] == net["dest"])
    last = int(arrivals[np.argmin(best[arrivals])])
    route = [last]
    while parent[route[-1]] >= 0:
        route.append(int(parent[route[-1]]))
    return route[::-1], float(best[last])


def route_kwh(net: dict, route: list[int], pair_kwh: np.ndarray, first_kwh) -> float:
    lookup = {(int(p), int(e)): k for k, (p, e) in enumerate(net["pairs"])}
    return float(
        first_kwh[route[0]]
        + sum(pair_kwh[lookup[p, e]] for p, e in zip(route[:-1], route[1:]))
    )


def edge_kwh(net: dict, route: list[int], pair_kwh: np.ndarray, first_kwh) -> list:
    """What the model charged for each edge of a route, in order."""
    lookup = {(int(p), int(e)): k for k, (p, e) in enumerate(net["pairs"])}
    return [float(first_kwh[route[0]])] + [
        float(pair_kwh[lookup[p, e]]) for p, e in zip(route[:-1], route[1:])
    ]


def load_truth() -> dict | None:
    """FASTSim's steady energy rate by speed and grade, from route_fastsim.py."""
    path = C.RESULTS_DIR / "route_fastsim.json"
    if not path.exists():
        return None
    table = json.loads(path.read_text()).get("steady_kwh_per_mi")
    if not table or any(f"{s:g}" not in table["speeds"] for s in SPEEDS):
        return None
    return table


def run(trained: dict, truth: dict) -> dict:
    net = build_network()
    out: dict = {
        "hill_ft": HILL_FT,
        "roads": {
            name: {
                "miles": float(
                    net["miles"][[r == name for r in net["road"]]].sum() / 2
                ),
                "summit_ft": float(
                    net["elev"][net["head"][[r == name for r in net["road"]]]].max()
                ),
                "steepest_link_pct": float(
                    np.abs(net["grade"][[r == name for r in net["road"]]]).max()
                ),
            }
            for name in ROADS
        },
        "speeds": {},
    }

    def describe(route: list[int]) -> dict:
        return {
            "road": net["road"][route[0]],
            "route_nodes": [int(net["tail"][route[0]])]
            + [int(net["head"][e]) for e in route],
            "link_mi": [float(net["miles"][e]) for e in route],
            "grade_pct": [float(net["grade"][e]) for e in route],
            "route_mi": float(net["miles"][route].sum()),
        }

    for speed in SPEEDS:
        # FASTSim's price for every edge. Steady driving has no memory, so an
        # edge costs the same whatever came before it.
        true_edge = (
            np.interp(net["grade"], truth["grades_pct"], truth["speeds"][f"{speed:g}"])
            * net["miles"]
        )
        best, best_kwh = least_energy_route(
            net, true_edge[net["pairs"][:, 1]], true_edge
        )
        res: dict = {
            "best": {
                **describe(best),
                "fastsim_kwh_by_edge": [float(x) for x in true_edge[best]],
                "fastsim_kwh": best_kwh,
            },
            "fastsim_kwh_by_road": {},
        }
        first_of = {net["road"][e]: e for e in np.flatnonzero(net["tail"] == 0)}
        for key, model in trained.items():
            pair, first = price_pairs(model, net, speed)
            route, kwh = least_energy_route(net, pair, first)
            true_kwh = float(true_edge[route].sum())
            res[key] = {
                **describe(route),
                "model_kwh_chosen": kwh,
                "model_kwh_best_route": route_kwh(net, best, pair, first),
                "model_kwh_by_road": {},
                "model_kwh_by_edge": {},
                "fastsim_kwh_by_edge": [float(x) for x in true_edge[route]],
                "fastsim_kwh": true_kwh,
                "extra_over_best_pct": 100 * (true_kwh / best_kwh - 1),
            }
            # Every road end to end, for the comparison table.
            for name, e0 in first_of.items():
                chain = [int(e0)]
                while net["head"][chain[-1]] != net["dest"]:
                    nxt = [int(e) for p, e in net["pairs"] if p == chain[-1]]
                    chain.append(nxt[0])
                res[key]["model_kwh_by_road"][name] = route_kwh(net, chain, pair, first)
                res[key]["model_kwh_by_edge"][name] = edge_kwh(net, chain, pair, first)
                res["fastsim_kwh_by_road"][name] = float(true_edge[chain].sum())
            r = res[key]
            print(
                f"{speed:4.0f} mph {key:4s} {r['road']:12s} {r['route_mi']:.1f} mi  "
                f"FASTSim {true_kwh:.3f} kWh ({r['extra_over_best_pct']:+.1f}% vs best "
                f"{best_kwh:.3f}, {res['best']['road']})  "
                f"model expected {100 * (kwh / r['model_kwh_best_route'] - 1):+.1f}%",
                flush=True,
            )
        out["speeds"][f"{speed:g}"] = res
    return out


# --- the figure ----------------------------------------------------------------

#: Routes that share a road are drawn one on top of another, widest first.
WIDTH = {"rf": 7.5, "dg": 4.0, P.FINAL_PB: 4.0}
ROAD_STYLE = {"Hill road": "-", "Valley road": (0, (5, 2))}


def figure(net: dict, result: dict) -> None:
    res = result["speeds"][f"{FIGURE_SPEED:g}"]
    fig = plt.figure(figsize=(16, 9))  # 16:9, for a wide slide
    outer = fig.add_gridspec(2, 1, height_ratios=[1.15, 1.0], hspace=0.42)
    grid = outer[0].subgridspec(1, 3, width_ratios=[1.25, 1.0, 1.0], wspace=0.2)
    ax_map = fig.add_subplot(grid[0, 0])
    ax_prof = fig.add_subplot(grid[0, 1])
    ax_run = fig.add_subplot(grid[0, 2])
    row = outer[1].subgridspec(1, len(P.KEYS), wspace=0.06)
    ax_models = [fig.add_subplot(row[0, k]) for k in range(len(P.KEYS))]

    # Map: terrain in greys, both roads in white, one route per model.
    x0, x1, y0, y1 = -3.6, 3.6, -2.4, 3.7
    gx, gy = np.meshgrid(np.linspace(x0, x1, 300), np.linspace(y0, y1, 300))
    levels = np.arange(0, HILL_FT + 1, HILL_FT / 6)
    ax_map.contourf(
        gx, gy, elevation_ft(gx, gy), levels=levels, cmap="Greys", alpha=0.45
    )
    lines = ax_map.contour(
        gx, gy, elevation_ft(gx, gy), levels=levels[1:], colors=P.TEXT_2, linewidths=0.4
    )
    ax_map.clabel(lines, levels=levels[1::2], fmt="%d ft", fontsize=7)
    for name, through in ROADS.items():
        pts = road_points(through)
        ax_map.plot(pts[:, 0], pts[:, 1], color=P.TEXT_2, lw=4.4, zorder=1)
        ax_map.plot(pts[:, 0], pts[:, 1], color="white", lw=3.0, zorder=1)
        info = result["roads"][name]
        north = name == "Hill road"
        ax_map.annotate(
            f"{name}\n{info['miles']:.1f} mi, tops out at {info['summit_ft']:.0f} ft",
            pts[len(pts) // 2],
            xytext=(0, 62 if north else -16),
            textcoords="offset points",
            ha="center",
            va="bottom" if north else "top",
            color=P.TEXT,
            fontsize=10,
            zorder=5,
        )
    for key in P.KEYS:
        xy = net["xy"][res[key]["route_nodes"]]
        ax_map.plot(
            xy[:, 0],
            xy[:, 1],
            color=P.COLOR[key],
            lw=WIDTH[key],
            solid_capstyle="round",
            label=P.SHORT[key],
            zorder=3,
        )
    for (x, y), name in ((START, "start"), (END, "end")):
        ax_map.plot(x, y, "o", ms=11, color=P.TEXT, mec="white", mew=2, zorder=4)
        ax_map.annotate(
            name,
            (x, y),
            xytext=(0, 12),
            textcoords="offset points",
            ha="center",
            color=P.TEXT,
            fontweight="bold",
        )
    ax_map.set(
        aspect="equal",
        xlim=(x0, x1),
        ylim=(y0, y1),
        xlabel="miles",
        ylabel="miles",
        title=f"Route each model picks, {FIGURE_SPEED:g} mph on both roads",
    )
    ax_map.grid(False)

    # Each road in profile, and FASTSim's running energy along it.
    truth = load_truth()
    for name in ROADS:
        edges = np.flatnonzero(np.array(net["road"]) == name)[::2]  # start to end
        x = np.r_[0, np.cumsum(net["miles"][edges])]
        nodes = np.r_[net["tail"][edges[0]], net["head"][edges]]
        kwh = (
            np.interp(
                net["grade"][edges],
                truth["grades_pct"],
                truth["speeds"][f"{FIGURE_SPEED:g}"],
            )
            * net["miles"][edges]
        )
        style = {"color": P.TEXT, "ls": ROAD_STYLE[name], "label": name}
        ax_prof.plot(x, net["elev"][nodes], **style)
        ax_run.plot(x, np.r_[0, np.cumsum(kwh)], **style)
        ax_run.annotate(
            f"{kwh.sum():.2f} kWh",
            (x[-1], kwh.sum()),
            xytext=(6, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            color=P.TEXT,
            fontsize=9,
        )
    ax_run.set_xlim(-0.3, x[-1] * 1.25)
    ax_run.set_xticks(range(0, 7))
    ax_prof.legend(loc="upper left", frameon=False, fontsize=9)
    ax_prof.set(
        xlabel="distance along road (mi)",
        ylabel="elevation (ft)",
        title="The two roads",
        ylim=(-15, HILL_FT * 1.1),
    )
    ax_run.set(
        xlabel="distance along road (mi)",
        ylabel="kWh",
        title="Cumulative energy, by FASTSim",
    )
    ax_run.margins(y=0.2)

    # What each model thinks the same two roads cost.
    for ax, key in zip(ax_models, P.KEYS):
        ends = {}
        for name in ROADS:
            edges = np.flatnonzero(np.array(net["road"]) == name)[::2]
            x = np.r_[0, np.cumsum(net["miles"][edges])]
            kwh = np.r_[0, np.cumsum(res[key]["model_kwh_by_edge"][name])]
            ax.plot(x, kwh, color=P.COLOR[key], ls=ROAD_STYLE[name], lw=2.2)
            ends[name] = kwh[-1]
        low = min(ends, key=ends.get)
        for name, v in ends.items():
            ax.annotate(
                f"{v:.2f} kWh",
                (x[-1], v),
                xytext=(6, -3 if name == low else 3),
                textcoords="offset points",
                ha="left",
                va="top" if name == low else "bottom",
                color=P.TEXT,
                fontsize=9,
                fontweight="bold" if name == low else "normal",
            )
        ax.set_xlim(-0.3, x[-1] * 1.3)
        ax.set_xticks(range(0, 7, 2))
        ax.set_title(f"{P.SHORT[key]}:\ntakes the {low.lower()}", fontsize=11)
        ax.set_xlabel("distance along road (mi)")
        ax.sharey(ax_models[0])
        if ax is not ax_models[0]:
            ax.tick_params(labelleft=False)
    ax_models[0].set_ylabel("Cumulative energy,\nby the model (kWh)")
    ax_models[0].margins(y=0.2)

    handles, labels = ax_map.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.99))
    P._save(fig, "compass-route-search.png")


def main() -> None:
    truth = load_truth()
    if truth is None:
        print("no FASTSim energy table: run route_fastsim.py first (see its docstring)")
        return
    trained = {
        k: cls.load()
        for k, cls in zip(
            P.KEYS, (M.RandomForest, M.DomainGuidedMLP, M.PhysicsBoundedLoadMLP)
        )
    }
    result = run(trained, truth)
    C.RESULTS_DIR.mkdir(exist_ok=True)
    with open(C.RESULTS_DIR / "route_search.json", "w") as fh:
        json.dump(result, fh, indent=2)
        fh.write("\n")
    figure(build_network(), result)


if __name__ == "__main__":
    main()
