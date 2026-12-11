"""Physical plausibility checks, for every powertrain (fixed, do not modify).

Held-out accuracy says how close a model is to the data. This module asks
whether the learned function is physically possible, including on links
longer than any in the training data. It needs no ground truth: the model is
scored on a synthetic sweep of links at steady speed and grade.

Descended from bev-physics-study's `physics.py`, with the corrections made
after FASTSim itself was run through it (bev-aug31/analysis/compass), and
generalized from one BEV to BEV, ICE, HEV and both PHEV modes:

- **Constants per vehicle.** Every vehicle constant comes from
  `vehicles.toml`, written from the FASTSim file that simulated the dataset.
- **Efficiency is a range, not a number.** FASTSim's components run between a
  worst and a best efficiency, and an engine's range is wide (about 0.09 to
  0.35 source-to-wheel). Ceilings divide by the worst; floors and the
  round-trip bound use the best.
- **What each powertrain can recover.** A conventional has no regen, so its
  energy is never negative and a descent saves at most what the flat link
  would have spent. Its engine never stops in these files, so it always burns
  its accessory fuel. An electrified powertrain recovers at most its
  wheel-to-battery efficiency times the energy the descent releases.
- **HEV engine charging.** An HEV's engine, once on, runs at no less than its
  peak-efficiency power and stores the surplus. The net target (fuel plus
  battery energy) pays the conversion losses, so the ceiling allows that
  engine's fuel power for the link's duration, a descent may shed it, and a
  climb that diverts charging costs as little as `eta_store_min` of its
  potential energy.
- **Two lookback conventions.** Each sweep link is scored as the first link
  of a trip ("start") and after an identical link ("cruise", what most links
  in a route look like). A model with lookback inputs passes only if it passes
  both: a model whose physics holds per link but not along a route fails.

The target is a rate (GGE per mile), so every bound is compared against
rate * miles, the energy the link costs.

Checks (pass/fail) and diagnostics (descriptive) are reported separately.
`allowances` names the two calibrated slacks that cover what link averaging
hides; they are measured against the data, not tuned to pass models.
"""

from __future__ import annotations

import json
import tomllib
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# Scores a frame of synthetic links and returns the target rate (GGE per
# mile), one value per row, in row order.
Predict = Callable[[pd.DataFrame], "np.ndarray | pd.Series | list[float]"]

VEHICLES_PATH = Path("vehicles.toml")

# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------

G = 9.80665
MI_TO_M = 1609.344
MPH_TO_MS = 0.44704
AIR_DENSITY = 1.225
"""Sea-level density. FASTSim uses about 1.173, so drag here is about 4% high:
safe for the ceilings, and the floors scale it down anyway."""
J_PER_GGE = 1.2132e8
KWH_PER_GGE = J_PER_GGE / 3.6e6

# ---------------------------------------------------------------------------
# Allowances
# ---------------------------------------------------------------------------
#
# A row of the data is a link *average*: a link averaging 20 mph may hold a
# stop, a launch and a coast, and it is billed for all of it. Bounds built from
# steady road load alone flag the ground truth itself. Both allowances are
# calibrated against the data (scripts/check_physics.py --data), as the bev
# study did: bin real links into sweep cells and use each cell's mean energy as
# a perfect model; the allowance must keep that model inside the bounds.

TRANSIENT_KINETIC_MULTIPLE = 3.0
"""Accelerations a link may hide, in units of one stop-to-average-speed launch."""

ACCESSORY_MULTIPLE = 2.0
ACCESSORY_EXTRA_WATTS = 1500.0
"""The ceiling allows ACCESSORY_MULTIPLE * the accessory draw at the energy
source, plus ACCESSORY_EXTRA_WATTS, per second of the link. For the Bolt this
is the 2000 W the bev study calibrated."""

FLOOR_SAFETY_FACTOR = 0.5
"""How far below the real road load the distance-growth and round-trip floors
sit. Lower bounds need constants scaled down, not up."""

# ---------------------------------------------------------------------------
# Sweep geometry
# ---------------------------------------------------------------------------

SPEEDS_MPH = np.array([5.0, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70])
GRADES_PCT = np.array([0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0])
DISTANCES_MI = np.array([0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0])
TRAINING_MAX_MILES = 0.5
"""Training links stop near 0.41 mi. Longer sweep links are extrapolation and
are also counted on their own."""
SHALLOW_GRADE_PCT = 3.0
TOL = 1e-12
REL_TOL = 1e-6
"""A margin counts as violated only beyond this share of the energies it
compares, so float32 rounding of a model's output is not a failure."""

ECONOMY_BAND_MPGE = {"BEV": (50.0, 270.0), "HEV": (15.0, 150.0), "ICE": (8.0, 80.0)}
"""Wide flat-ground economy envelopes per powertrain class, for a diagnostic."""

CONVENTIONS = ("start", "cruise")


# ---------------------------------------------------------------------------
# Vehicles
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Vehicle:
    """The constants one dataset's checks use. See vehicles.toml."""

    name: str
    powertrain: str
    mass_kg: float
    drag_coef: float
    frontal_area_m2: float
    rr_coef: float
    wheel_inertia_kg_m2: float
    num_wheels: int
    wheel_radius_m: float
    aux_watts: float
    aux_source_watts: float
    eta_drive_min: float
    eta_drive_max: float
    eta_regen_max: float
    fc_peak_eff: float = 0.0
    fc_peak_eff_watts: float = 0.0
    eta_store_min: float = 1.0

    @property
    def cda_m2(self) -> float:
        return self.drag_coef * self.frontal_area_m2

    @property
    def effective_mass_kg(self) -> float:
        """Mass plus the wheels' rotational inertia, which FASTSim bills."""
        return (
            self.mass_kg
            + self.num_wheels * self.wheel_inertia_kg_m2 / self.wheel_radius_m**2
        )

    @property
    def engine_always_on(self) -> bool:
        """A conventional's engine never stops in these vehicle files."""
        return self.powertrain == "ICE"

    @property
    def charge_fuel_watts(self) -> float:
        """Fuel power an HEV engine may burn beyond the road's demand, to charge."""
        if self.powertrain != "HEV" or self.fc_peak_eff <= 0:
            return 0.0
        return self.fc_peak_eff_watts / self.fc_peak_eff


def load_vehicle(dataset_id: str, path: Path = VEHICLES_PATH) -> Vehicle:
    with path.open("rb") as handle:
        table = tomllib.load(handle)[dataset_id]
    names = set(Vehicle.__dataclass_fields__) - {"name"}
    return Vehicle(name=dataset_id, **{k: v for k, v in table.items() if k in names})


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass
class Check:
    """The outcome of one physical predicate over the sweep."""

    name: str
    reason: str
    n_tested: int = 0
    n_violations: int = 0
    n_long_tested: int = 0
    n_long_violations: int = 0
    worst_margin: float | None = None
    worst_case: dict[str, float] = field(default_factory=dict)
    error: str | None = None

    @property
    def failed(self) -> bool:
        return self.n_violations > 0 or self.error is not None

    @property
    def violation_rate(self) -> float:
        return self.n_violations / self.n_tested if self.n_tested else 0.0


@dataclass
class Report:
    vehicle: Vehicle
    checks: list[Check] = field(default_factory=list)
    flat_mpge: dict[str, float] = field(default_factory=dict)
    economy_outliers: list[float] = field(default_factory=list)
    implied_eta_drive: float | None = None
    implied_eta_regen: float | None = None
    length_invariance: float | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not any(c.failed for c in self.checks)

    def metrics(self) -> dict[str, float]:
        """Four keys, always present, so a results column means one thing."""
        tested = sum(c.n_tested for c in self.checks)
        violations = sum(c.n_violations for c in self.checks)
        long_tested = sum(c.n_long_tested for c in self.checks)
        long_violations = sum(c.n_long_violations for c in self.checks)
        return {
            "physics_pass": 1.0 if self.passed else 0.0,
            "physics_violation_rate": violations / tested if tested else 1.0,
            "long_link_violation_rate": (
                long_violations / long_tested if long_tested else 1.0
            ),
            "length_invariance": (
                float("nan")
                if self.length_invariance is None
                else self.length_invariance
            ),
        }

    def format(self) -> str:
        v = self.vehicle
        lines = ["=" * 72]
        lines.append(
            f"physics validation: {'PASS' if self.passed else 'FAIL'}   "
            f"{v.name} ({v.powertrain}, {v.mass_kg:.0f} kg, "
            f"eta {v.eta_drive_min:.3f}-{v.eta_drive_max:.3f}, "
            f"regen {v.eta_regen_max:.3f})"
        )
        lines.append("=" * 72)
        for c in self.checks:
            if c.error is not None:
                lines.append(f"{c.name:<34} ERROR    {c.error}")
                continue
            long_rate = (
                c.n_long_violations / c.n_long_tested if c.n_long_tested else 0.0
            )
            lines.append(
                f"{c.name:<34} {'fail' if c.failed else 'pass':<8} "
                f"{100 * c.violation_rate:6.1f}%   long {100 * long_rate:6.1f}%"
            )
            if c.failed:
                where = ", ".join(f"{k}={val:g}" for k, val in c.worst_case.items())
                lines.append(f"{'':<34} {c.reason}")
                lines.append(f"{'':<34} worst {c.worst_margin:.6g} GGE at {where}")
        lines.append("-" * 72)
        if self.implied_eta_drive is not None:
            lines.append(f"{'implied eta_drive':<34} {self.implied_eta_drive:.3f}")
        if self.implied_eta_regen is not None:
            lines.append(f"{'implied eta_regen':<34} {self.implied_eta_regen:.3f}")
        if self.length_invariance is not None:
            lines.append(f"{'length invariance':<34} {self.length_invariance:.4f}")
        if self.flat_mpge:
            lines.append(f"{'flat economy MPGe':<34} {json.dumps(self.flat_mpge)}")
        if self.economy_outliers:
            speeds = ", ".join(f"{s:g}" for s in self.economy_outliers)
            lines.append(f"{'economy out of band at':<34} {speeds} mph")
        lines.extend(f"note: {n}" for n in self.notes)
        lines.append("=" * 72)
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# The sweep
# ---------------------------------------------------------------------------


def build_frame(
    speed_mph: np.ndarray,
    grade_percent: np.ndarray,
    miles: np.ndarray,
    convention: str = "start",
) -> tuple[pd.DataFrame, np.ndarray]:
    """Synthetic links as a frame, and the rows to read predictions from.

    - ``start``: each link is its own journey, with no previous link.
    - ``cruise``: each link follows an identical link in the same journey;
      the second row is the one read.

    Only the physically determined columns are filled. `checks()` in
    metrics.py adds neutral values for any other column the contract reads
    (a straight link, no turn).
    """
    n = len(miles)
    reps = 1 if convention == "start" else 2
    if convention not in CONVENTIONS:
        raise ValueError(convention)
    speed = np.repeat(speed_mph, reps).astype(float)
    grade = np.repeat(grade_percent, reps).astype(float)
    dist = np.repeat(miles, reps).astype(float)
    seconds = np.divide(
        dist * 3600.0, speed, out=np.full(dist.shape, np.nan), where=speed > 0
    )
    frame = pd.DataFrame(
        {
            "journey_id": np.repeat(np.arange(n), reps),
            "link_start_time": np.tile(np.arange(reps, dtype=float), n),
            "speed_mph": speed,
            "grade_percent": grade,
            "miles": dist,
            "seconds": seconds,
        }
    )
    read = np.arange(n) * reps + (reps - 1)
    return frame, read


def _score(predict: Predict, sp, gm, di, convention: str) -> np.ndarray:
    """Predicted energy per link, GGE: the rate times the distance."""
    frame, read = build_frame(sp, gm, di, convention)
    rate = np.asarray(predict(frame), dtype=float).reshape(-1)
    if rate.shape[0] != len(frame):
        raise ValueError(
            f"predict returned {rate.shape[0]} values for {len(frame)} rows"
        )
    return rate[read] * di


def _check(
    name: str,
    reason: str,
    margin,
    context: Mapping[str, np.ndarray],
    scale=0.0,
) -> Check:
    """Summarize one predicate; `margin` is negative exactly where it fails.

    `scale` is the size of the energies the margin compares, for REL_TOL.
    """
    margin = np.asarray(margin, dtype=float)
    finite = np.isfinite(margin)
    tol = TOL + REL_TOL * np.abs(np.asarray(scale, dtype=float))
    violated = ~finite | (margin < -tol)
    is_long = np.asarray(context["distance_mi"]) > TRAINING_MAX_MILES
    check = Check(
        name=name,
        reason=reason,
        n_tested=int(margin.size),
        n_violations=int(violated.sum()),
        n_long_tested=int(is_long.sum()),
        n_long_violations=int((violated & is_long).sum()),
    )
    if check.n_violations:
        worst = int(np.argmin(np.where(finite, margin, -np.inf)))
        check.worst_margin = float(margin[worst])
        check.worst_case = {k: float(v[worst]) for k, v in context.items()}
    return check


@dataclass
class Terms:
    """Physical terms of one sweep link, in GGE."""

    potential: np.ndarray  # signed by the grade it is computed for
    kinetic: np.ndarray
    resistance: np.ndarray
    seconds: np.ndarray


def terms(v: Vehicle, sp: np.ndarray, gm: np.ndarray, di: np.ndarray) -> Terms:
    meters = di * MI_TO_M
    velocity = sp * MPH_TO_MS
    potential = v.mass_kg * G * meters * gm / 100.0 / J_PER_GGE
    kinetic = 0.5 * v.effective_mass_kg * velocity**2 / J_PER_GGE
    resistance = (
        (v.rr_coef * v.mass_kg * G + 0.5 * AIR_DENSITY * v.cda_m2 * velocity**2)
        * meters
        / J_PER_GGE
    )
    seconds = np.divide(
        meters, velocity, out=np.zeros_like(velocity), where=velocity > 0
    )
    return Terms(potential, kinetic, resistance, seconds)


def bounds(v: Vehicle, t: Terms) -> tuple[np.ndarray, np.ndarray]:
    """(ceiling, floor) on one link's energy, in GGE, for a signed potential."""
    transient = TRANSIENT_KINETIC_MULTIPLE * t.kinetic
    accessory = (
        (ACCESSORY_MULTIPLE * v.aux_source_watts + ACCESSORY_EXTRA_WATTS)
        * t.seconds
        / J_PER_GGE
    )
    charging = v.charge_fuel_watts * t.seconds / J_PER_GGE
    ceiling = (
        (np.maximum(t.potential, 0.0) + transient + t.resistance) / v.eta_drive_min
        + accessory
        + charging
    )
    if v.eta_regen_max > 0:
        floor = -v.eta_regen_max * (np.maximum(-t.potential, 0.0) + transient)
    else:
        # No regen: fuel is never negative. An engine that never stops burns at
        # least its accessory fuel.
        floor = np.zeros_like(ceiling)
        if v.engine_always_on:
            floor = FLOOR_SAFETY_FACTOR * v.aux_source_watts * t.seconds / J_PER_GGE
    return ceiling, floor


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

CHECKS = (
    ("finite", "predictions must not be NaN or infinite"),
    ("flat_energy_positive", "level-ground energy must be positive"),
    ("monotone_in_grade", "energy must not decrease as grade increases"),
    (
        "hill_round_trip",
        "a hill and its return cannot cost less than the pair's road load",
    ),
    (
        "energy_grows_with_distance",
        "a longer link must cost at least the added road load",
    ),
    ("climb_floor", "a climb must cost at least its potential energy more than flat"),
    ("regen_ceiling", "a descent cannot save more than the vehicle can recover"),
    ("absolute_ceiling", "more energy than the link could demand"),
    ("absolute_floor", "more energy returned than the link could give back"),
)


def check_physics(predict: Predict, vehicle: Vehicle) -> Report:
    """Check a model against physical law over the sweep, both conventions."""
    report = Report(vehicle=vehicle)
    sp, gm, di = (
        a.ravel()
        for a in np.meshgrid(SPEEDS_MPH, GRADES_PCT, DISTANCES_MI, indexing="ij")
    )
    per_convention = []
    for convention in CONVENTIONS:
        try:
            flat = _score(predict, sp, np.zeros_like(gm), di, convention)
            climb = _score(predict, sp, gm, di, convention)
            descent = _score(predict, sp, -gm, di, convention)
        except Exception as exc:  # noqa: BLE001 - any failure is a failed check
            report.checks = [
                Check(name=n, reason=r, error=f"{type(exc).__name__}: {exc}")
                for n, r in CHECKS
            ]
            report.notes.append(
                "the model could not score the synthetic sweep; a model that cannot "
                "be asked about an arbitrary link cannot be used in a router"
            )
            return report
        per_convention.append(
            (convention, _checks(vehicle, sp, gm, di, flat, climb, descent))
        )
        if convention == "start":
            with warnings.catch_warnings():
                # All-NaN predictions make empty means; `finite` reports them.
                warnings.simplefilter("ignore", RuntimeWarning)
                _add_diagnostics(report, vehicle, sp, gm, di, flat, climb, descent)

    # A check fails if it fails under either convention; counts add up.
    merged: list[Check] = []
    for i, (name, reason) in enumerate(CHECKS):
        parts = [checks[i] for _, checks in per_convention]
        m = Check(name=name, reason=reason)
        for (convention, _), c in zip(per_convention, parts):
            m.n_tested += c.n_tested
            m.n_violations += c.n_violations
            m.n_long_tested += c.n_long_tested
            m.n_long_violations += c.n_long_violations
            if c.worst_margin is not None and (
                m.worst_margin is None or c.worst_margin < m.worst_margin
            ):
                m.worst_margin = c.worst_margin
                m.worst_case = {**c.worst_case, "cruise": float(convention == "cruise")}
        merged.append(m)
    report.checks = merged
    return report


def _checks(v: Vehicle, sp, gm, di, flat, climb, descent) -> list[Check]:
    context = {"speed_mph": sp, "grade_pct": gm, "distance_mi": di}
    tiled = {k: np.tile(x, 3) for k, x in context.items()}
    everything = np.concatenate([flat, climb, descent])
    up = terms(v, sp, gm, di)
    level = terms(v, sp, np.zeros_like(gm), di)
    down = terms(v, sp, -gm, di)
    pot = up.potential  # positive: the height a climb gains
    res = up.resistance

    out = [
        _check(*CHECKS[0], np.where(np.isfinite(everything), 0.0, np.nan), tiled),
        _check(*CHECKS[1], flat, context, flat),
        _check(
            *CHECKS[2],
            np.minimum(climb - flat, flat - descent),
            context,
            np.abs(climb) + np.abs(flat) + np.abs(descent),
        ),
    ]

    # A hill and its return need at least the flat pair's road load at the
    # wheels, so at the source at least that over the best efficiency. The
    # pair may still cost less than the flat pair itself, because the climb
    # runs at a better efficiency than a light cruise: by at most the ratio of
    # worst to best efficiency.
    ratio = v.eta_drive_min / v.eta_drive_max
    pair_floor = np.maximum(
        ratio * 2.0 * flat, FLOOR_SAFETY_FACTOR * 2.0 * res / v.eta_drive_max
    )
    out.append(
        _check(
            *CHECKS[3],
            climb + descent - pair_floor,
            context,
            np.abs(climb) + np.abs(descent) + np.abs(pair_floor),
        )
    )

    out.append(
        _check(
            *CHECKS[4],
            _distance_growth(v, sp, gm, di, flat, climb),
            {k: np.tile(x, 2) for k, x in context.items()},
            2.0 * np.abs(np.concatenate([flat, climb])),
        )
    )

    # Lifting the vehicle is work no drivetrain can avoid, and no source
    # delivers more than one unit of work per unit of energy. An HEV is the
    # exception in the net target's accounting: when its engine is charging
    # the battery, a climb can be paid for by storing less, and stored energy
    # counts one for one, so the climb costs as little as eta_store_min of
    # its potential energy.
    out.append(
        _check(
            *CHECKS[5],
            (climb - flat) - v.eta_store_min * pot,
            context,
            np.abs(climb) + np.abs(flat),
        )
    )

    # A descent saves (a) the road load gravity now carries: the flat link paid
    # res at as little as the worst efficiency, and what is left to pay costs
    # at least (res - carried) at the best; and (b) what regen recovers from
    # the rest of the potential energy. (a) assumes nothing about whether
    # efficiency rises or falls with load.
    carried = np.minimum(res, pot)
    max_saving = (
        res / v.eta_drive_min
        - (res - carried) / v.eta_drive_max
        + v.eta_regen_max * (pot - carried)
    )
    if v.eta_regen_max > 0:
        # Regen can power the accessories directly, sparing the battery loss
        # the flat link paid on them.
        max_saving = (
            max_saving + (v.aux_source_watts - v.aux_watts) * up.seconds / J_PER_GGE
        )
    # The flat link may also hold an HEV engine's charging losses, which a
    # descent, with the engine off, sheds.
    max_saving = max_saving + v.charge_fuel_watts * up.seconds / J_PER_GGE
    if v.eta_regen_max <= 0:
        # Without regen a descent cannot cost less than nothing, so it saves
        # at most the flat link's own energy (also covered by absolute_floor).
        max_saving = np.minimum(max_saving, np.maximum(flat, 0.0))
    out.append(
        _check(
            *CHECKS[6],
            max_saving - (flat - descent),
            context,
            np.abs(flat) + np.abs(descent),
        )
    )

    ceilings, floors = zip(*(bounds(v, t) for t in (level, up, down)))
    out.append(
        _check(*CHECKS[7], np.concatenate(ceilings) - everything, tiled, everything)
    )
    out.append(
        _check(*CHECKS[8], everything - np.concatenate(floors), tiled, everything)
    )
    return out


def _distance_growth(v: Vehicle, sp, gm, di, flat, climb) -> np.ndarray:
    """Per-case margin: each longer link adds at least half its road load."""
    velocity = sp * MPH_TO_MS
    margins = []
    for values, grade in ((flat, np.zeros_like(gm)), (climb, gm)):
        force = FLOOR_SAFETY_FACTOR * (
            v.rr_coef * v.mass_kg * G
            + 0.5 * AIR_DENSITY * v.cda_m2 * velocity**2
            + v.mass_kg * G * grade / 100.0
        )
        per_meter = np.maximum(force, 0.0) / J_PER_GGE
        margin = np.zeros_like(values)
        for speed in np.unique(sp):
            for g in np.unique(gm):
                idx = np.flatnonzero((sp == speed) & (gm == g))
                if idx.size < 2:
                    continue
                order = idx[np.argsort(di[idx])]
                added_m = np.diff(di[order]) * MI_TO_M
                margin[order[1:]] = (
                    np.diff(values[order]) - per_meter[order[1:]] * added_m
                )
        margins.append(margin)
    return np.concatenate(margins)


def _fit_slope(x: np.ndarray, y: np.ndarray) -> float | None:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 2 or np.ptp(x[mask]) < TOL:
        return None
    return float(np.polyfit(x[mask], y[mask], 1)[0])


def _add_diagnostics(
    report: Report, v: Vehicle, sp, gm, di, flat, climb, descent
) -> None:
    for speed in np.unique(sp):
        mask = sp == speed
        rate = float(np.nanmean(flat[mask] / di[mask]))
        if not np.isfinite(rate) or rate <= TOL:
            continue
        mpge = 1.0 / rate
        report.flat_mpge[f"{speed:g}"] = round(mpge, 2)
        low, high = ECONOMY_BAND_MPGE[v.powertrain]
        if not low <= mpge <= high:
            report.economy_outliers.append(float(speed))

    potential = terms(v, sp, gm, di).potential
    shallow = (gm > TOL) & (gm <= SHALLOW_GRADE_PCT)
    if shallow.any():
        slope = _fit_slope(potential[shallow], (climb - flat)[shallow])
        if slope is not None and slope > TOL:
            report.implied_eta_drive = 1.0 / slope
        report.implied_eta_regen = _fit_slope(
            potential[shallow], (flat - descent)[shallow]
        )

    spreads = []
    for speed in np.unique(sp):
        for g in np.unique(gm):
            mask = (sp == speed) & (gm == g)
            rate = climb[mask] / di[mask]
            scale = float(np.nanmean(np.abs(rate)))
            if np.isfinite(scale) and scale > TOL:
                spreads.append(float(np.nanmax(rate) - np.nanmin(rate)) / scale)
    if spreads:
        report.length_invariance = float(np.max(spreads))
