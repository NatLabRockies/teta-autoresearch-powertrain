"""Tests for validator/physics.py and vehicles.toml."""

import tomllib
import unittest

import numpy as np
import pandas as pd

from validator import physics

DATASETS = list(tomllib.load(open(physics.VEHICLES_PATH, "rb")))


def road_load_model(v: physics.Vehicle):
    """Steady-state physics at the best efficiency, plus accessories.

    A model any correct checker must pass: wheel work over eta_drive_max when
    positive, regen at eta_regen_max when negative, accessories at the source.
    """

    def predict(frame: pd.DataFrame) -> np.ndarray:
        sp = frame["speed_mph"].to_numpy()
        gm = frame["grade_percent"].to_numpy()
        di = frame["miles"].to_numpy()
        t = physics.terms(v, sp, gm, di)
        wheel = t.resistance + t.potential
        energy = (
            np.where(wheel >= 0, wheel / v.eta_drive_max, v.eta_regen_max * wheel)
            + v.aux_source_watts * t.seconds / physics.J_PER_GGE
        )
        return energy / di

    return predict


def failed(report: physics.Report) -> set[str]:
    return {c.name for c in report.checks if c.failed}


class VehicleTests(unittest.TestCase):
    def test_every_dataset_loads_with_sane_constants(self) -> None:
        self.assertEqual(len(DATASETS), 10)
        for dataset in DATASETS:
            v = physics.load_vehicle(dataset)
            with self.subTest(dataset):
                self.assertIn(v.powertrain, ("BEV", "HEV", "ICE"))
                self.assertLess(0, v.eta_drive_min)
                self.assertLessEqual(v.eta_drive_min, v.eta_drive_max)
                self.assertLess(v.eta_drive_max, 1.0)
                self.assertEqual(v.eta_regen_max == 0.0, v.powertrain == "ICE")
                self.assertEqual(v.charge_fuel_watts > 0, v.powertrain == "HEV")
                self.assertGreater(v.mass_kg, 1000)


class OracleTests(unittest.TestCase):
    def test_steady_road_load_passes_for_every_vehicle(self) -> None:
        for dataset in DATASETS:
            v = physics.load_vehicle(dataset)
            with self.subTest(dataset):
                report = physics.check_physics(road_load_model(v), v)
                self.assertEqual(failed(report), set(), report.format())


class FailureTests(unittest.TestCase):
    bolt = physics.load_vehicle("2017_Chevrolet_Bolt")
    camry = physics.load_vehicle("2016_Toyota_Camry_4cyl_2WD")

    def test_a_constant_rate_ignores_grade(self) -> None:
        report = physics.check_physics(lambda f: np.full(len(f), 0.02), self.bolt)
        self.assertIn("climb_floor", failed(report))

    def test_nan_is_a_failure(self) -> None:
        report = physics.check_physics(lambda f: np.full(len(f), np.nan), self.bolt)
        self.assertIn("finite", failed(report))

    def test_an_exception_fails_every_check(self) -> None:
        def broken(frame: pd.DataFrame) -> np.ndarray:
            raise RuntimeError("no")

        report = physics.check_physics(broken, self.bolt)
        self.assertEqual(failed(report), {name for name, _ in physics.CHECKS})

    def test_a_conventional_cannot_regenerate(self) -> None:
        # The BEV's physics, credited to a Camry: descents go negative.
        report = physics.check_physics(road_load_model(self.bolt), self.camry)
        self.assertIn("absolute_floor", failed(report))

    def test_energy_that_stops_growing_past_training_lengths(self) -> None:
        good = road_load_model(self.bolt)

        def saturating(frame: pd.DataFrame) -> np.ndarray:
            capped = frame.assign(miles=np.minimum(frame["miles"], 0.5))
            return good(capped) * capped["miles"].to_numpy() / frame["miles"].to_numpy()

        report = physics.check_physics(saturating, self.bolt)
        self.assertIn("energy_grows_with_distance", failed(report))
        check = next(c for c in report.checks if c.name == "energy_grows_with_distance")
        self.assertEqual(check.n_violations, check.n_long_violations)

    def test_a_model_wrong_only_mid_route_fails(self) -> None:
        good = road_load_model(self.bolt)

        def mid_route_bug(frame: pd.DataFrame) -> np.ndarray:
            rate = good(frame)
            second = frame["link_start_time"].to_numpy() > 0
            return np.where(second, -rate, rate)

        start_only = physics.check_physics(lambda f: good(f), self.bolt)
        self.assertEqual(failed(start_only), set())
        self.assertIn(
            "flat_energy_positive",
            failed(physics.check_physics(mid_route_bug, self.bolt)),
        )

    def test_float32_rounding_is_not_a_failure(self) -> None:
        good = road_load_model(self.bolt)
        report = physics.check_physics(
            lambda f: good(f).astype(np.float32).astype(float), self.bolt
        )
        self.assertEqual(failed(report), set())


class MetricsTests(unittest.TestCase):
    def test_metric_keys_are_fixed(self) -> None:
        v = physics.load_vehicle("2017_Chevrolet_Bolt")
        metrics = physics.check_physics(road_load_model(v), v).metrics()
        self.assertEqual(
            set(metrics),
            {
                "physics_pass",
                "physics_violation_rate",
                "long_link_violation_rate",
                "length_invariance",
            },
        )
        self.assertEqual(metrics["physics_pass"], 1.0)


if __name__ == "__main__":
    unittest.main()
