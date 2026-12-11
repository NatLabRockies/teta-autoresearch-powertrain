"""Write the vehicle constants the physics checks and models read.

Reads the FASTSim 3 vehicle files the training data was simulated from and
writes `overlay/vehicles.toml`, one table per dataset. Every number there
comes from a vehicle file, except the derived efficiencies, which are products
of component efficiencies read from the same file.

    pixi run python scripts/vehicle_constants.py \
        /projects/teta/data/routee-pipeline/fastsim_vehicles/07_31_26

What FASTSim does with these numbers (fastsim-core, read at 6a07d4d):

- Road load uses tan(grade) for gravity, rolling resistance times
  cos(atan(grade)), and a fixed air density near 1.173 kg/m^3.
- Efficiencies are 1-D in the fraction of rated output power. Motor
  efficiency on regen is clamped to its value at zero power.
- A conventional's engine is always on (no stop/start, no DFCO in these
  files). Accessories run off the engine, so fuel at zero demand is
  aux / eta_fc(aux / P_max).
- An HEV's engine, when on, runs at no less than its peak-efficiency power
  and charges the battery with the surplus.
- A PHEV is split by routee-pipeline: Charge Depleting is a BEV built from
  the PHEV's battery, motor and transmission; Charge Sustaining is the PHEV
  run as an HEV with SOC balancing.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "overlay" / "vehicles.toml"

# Dataset id -> FASTSim vehicle file name (without .yaml).
DATASETS = {
    "2017_Chevrolet_Bolt": "2017 Chevrolet Bolt",
    "2022_Tesla_Model_3_RWD": "2022 Tesla Model 3 RWD",
    "2017_Toyota_Prius_Prime_Charge_Depleting": "2017 Toyota Prius Prime Charge Depleting",
    "2017_Toyota_Prius_Prime_Charge_Sustaining": "2017 Toyota Prius Prime Charge Sustaining",
    "2016_Chevrolet_Volt_Charge_Depleting": "2016 Chevrolet Volt Charge Depleting",
    "2016_Chevrolet_Volt_Charge_Sustaining": "2016 Chevrolet Volt Charge Sustaining",
    "2016_Toyota_Prius_Two_FWD": "2016 Toyota Prius Two FWD",
    "2022_Toyota_RAV4_Hybrid_LE": "2022 Toyota RAV4 Hybrid LE",
    "2016_Toyota_Camry_4cyl_2WD": "2016 Toyota Camry 4cyl 2WD",
    "2022_Toyota_RAV4_XLE": "2022 Toyota RAV4 XLE",
}


def _curve(interp: dict) -> tuple[list[float], list[float]]:
    data = interp["data"]
    grid = data["grid"][0]
    values = data["values"]
    grid = grid["data"] if isinstance(grid, dict) else grid
    values = values["data"] if isinstance(values, dict) else values
    return [float(x) for x in grid], [float(v) for v in values]


def _scalar(interp: object) -> float:
    if isinstance(interp, dict):
        if "Constant" in interp:
            return float(interp["Constant"])
        if "data" in interp:
            return float(interp["data"])
    return float(interp)  # type: ignore[arg-type]


def _min_marginal(grid: list[float], eff: list[float]) -> float:
    """Least d(output)/d(fuel) along an efficiency curve, as FASTSim
    interpolates it (efficiency linear in power fraction).

    Physically this cannot exceed the peak efficiency, and never 1. FASTSim
    interpolates efficiency rather than fuel, which can make it larger.
    Reported as the largest marginal efficiency (output gained per unit of
    fuel added), sampled finely along each segment.
    """
    worst = 0.0
    for (x0, e0), (x1, e1) in zip(zip(grid, eff), zip(grid[1:], eff[1:])):
        slope = (e1 - e0) / (x1 - x0)
        for i in range(1, 101):
            x = x0 + (x1 - x0) * i / 100
            e = e0 + slope * (x - x0)
            # fuel f = x / e, df/dx = (e - x*slope) / e^2
            dfdx = (e - x * slope) / e**2
            if dfdx > 0:
                worst = max(worst, 1.0 / dfdx)
    return worst


def constants(path: Path) -> dict[str, object]:
    import yaml

    d = yaml.safe_load(path.read_text())
    ((pt_name, pt),) = d["pt_type"].items()
    c = d["chassis"]
    out: dict[str, object] = {
        "source": path.name,
        "powertrain": {"BEV": "BEV", "Conv": "ICE", "HEV": "HEV"}[pt_name],
        "mass_kg": float(d["mass_kilograms"]),
        "drag_coef": float(c["drag_coef"]),
        "frontal_area_m2": float(c["frontal_area_square_meters"]),
        "rr_coef": float(c["wheel_rr_coef"]),
        "wheel_inertia_kg_m2": float(c["wheel_inertia_kilogram_square_meters"]),
        "num_wheels": int(c["num_wheels"]),
        "wheel_radius_m": float(c["wheel_radius_meters"]),
        "aux_watts": float(d["pwr_aux_base_watts"]),
    }
    trans = _scalar(pt["transmission"]["eff_interp"])
    battery_path = None
    if "em" in pt:
        res = _scalar(pt["res"]["eff_interp"])
        _, em_eff = _curve(pt["em"]["eff_interp_achieved"])
        battery_path = (res * min(em_eff) * trans, res * max(em_eff) * trans)
        # Regen runs at the motor's zero-power efficiency (FASTSim clamps
        # negative power fractions to the first grid point). Regen that powers
        # the accessories never passes through the battery, so the most a
        # descent can recover leaves out the battery's efficiency.
        out["eta_regen_max"] = em_eff[0] * trans
        out["em_max_watts"] = float(pt["em"]["pwr_out_max_watts"])
        em_grid, _ = _curve(pt["em"]["eff_interp_achieved"])
        out["em_max_marginal_eff"] = round(_min_marginal(em_grid, em_eff), 4)
        if pt_name == "HEV":
            # Engine output diverted from charging the battery to the wheels
            # stops storing em * res of it: what a climb then costs the net
            # target, per unit of potential energy, at the least.
            out["eta_store_min"] = min(em_eff) * res
    else:
        out["eta_regen_max"] = 0.0
    fuel_path = None
    if "fc" in pt:
        fc = pt["fc"]
        grid, eff = _curve(fc["eff_interp_from_pwr_out"])
        fc_max = float(fc["pwr_out_max_watts"])
        peak = max(range(len(eff)), key=eff.__getitem__)
        fuel_path = (min(eff) * trans, max(eff) * trans)
        out["fc_max_watts"] = fc_max
        out["fc_idle_fuel_watts"] = float(fc["pwr_idle_fuel_watts"])
        out["fc_peak_eff"] = eff[peak]
        out["fc_peak_eff_watts"] = grid[peak] * fc_max
        out["fc_max_marginal_eff"] = round(_min_marginal(grid, eff), 4)
    paths = [p for p in (battery_path, fuel_path) if p is not None]
    out["eta_drive_min"] = min(p[0] for p in paths)
    out["eta_drive_max"] = max(p[1] for p in paths)
    if out["powertrain"] == "ICE":
        # Accessories run off the engine (alt_eff 1.0 in these files), at the
        # engine's efficiency for that small load.
        grid, eff = _curve(pt["fc"]["eff_interp_from_pwr_out"])
        frac = out["aux_watts"] / out["fc_max_watts"]  # type: ignore[operator]
        e = _interp(frac, grid, eff)
        out["aux_source_watts"] = max(out["aux_watts"] / e, out["fc_idle_fuel_watts"])  # type: ignore[operator]
    else:
        res = _scalar(pt["res"]["eff_interp"])
        out["aux_source_watts"] = out["aux_watts"] / res  # type: ignore[operator]
    for key, value in list(out.items()):
        if isinstance(value, float):
            out[key] = round(value, 6)
    return out


def _interp(x: float, grid: list[float], values: list[float]) -> float:
    for (x0, v0), (x1, v1) in zip(zip(grid, values), zip(grid[1:], values[1:])):
        if x0 <= x <= x1:
            return v0 + (v1 - v0) * (x - x0) / (x1 - x0)
    return values[-1]


def to_toml(tables: dict[str, dict[str, object]]) -> str:
    lines = [
        "# Vehicle constants for the physics checks and physics-structured models.",
        "# Written by studies/powertrain-architecture/scripts/vehicle_constants.py from the",
        "# FASTSim 3 vehicle files the training data was simulated from. Do not edit by hand.",
        "#",
        "# eta_drive_min / eta_drive_max: worst and best source-to-wheel efficiency over every",
        "#   energy source in the target (battery: res*em*trans; fuel: fc*trans).",
        "# eta_regen_max: wheel-to-electrical efficiency on regen (em at zero power * trans); 0 for",
        "#   a conventional.",
        "# aux_source_watts: accessory draw at the energy source (battery or fuel).",
        "# fc_peak_eff_watts / fc_peak_eff: an HEV engine, once on, runs at least here.",
        "# eta_store_min: HEV only; the least the battery stores per unit of engine output",
        "#   sent to it (em * res). A climb that diverts charging costs the net target this much.",
        "# fc_max_marginal_eff, em_max_marginal_eff: the most output FASTSim's engine or motor",
        "#   curve gains per unit of input added. FASTSim interpolates efficiency linearly in",
        "#   power, so this can exceed the curve's peak; above 1.0 it creates energy, and FASTSim",
        "#   itself then fails climb_floor at those loads.",
        "",
    ]
    for name, table in tables.items():
        lines.append(f"[{name}]")
        for key, value in table.items():
            if isinstance(value, str):
                lines.append(f'{key} = "{value}"')
            else:
                lines.append(f"{key} = {value}")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("vehicle_dir", type=Path)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    tables = {
        dataset: constants(args.vehicle_dir / f"{name}.yaml")
        for dataset, name in DATASETS.items()
    }
    args.out.write_text(to_toml(tables))
    print(f"wrote {args.out} ({len(tables)} datasets)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
