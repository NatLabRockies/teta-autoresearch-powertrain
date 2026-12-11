"""Tests for the study's contract.py and validator/metrics.py.

Replaces the template's tests of its example problem. The template's
`test_validator.py` tests the validator's handling of model files and holds
for this contract unchanged.
"""

import unittest

import numpy as np
import pandas as pd

import contract
from validator.metrics import evaluate, nrmse, rmse, score_predictions, trip_totals


def trip_rmse(
    actual: np.ndarray,
    predicted: np.ndarray,
    journey_id: np.ndarray,
    miles: np.ndarray,
) -> float:
    """Trip energy RMSE as `evaluate` computes it, for the hand-worked cases."""
    return evaluate(actual, predicted, journey_id=journey_id, miles=miles)["trip_rmse"]


class RmseTests(unittest.TestCase):
    def test_zero_when_exact(self) -> None:
        actual = np.array([1.0, 2.0, 3.0])
        self.assertEqual(rmse(actual, actual.copy()), 0.0)

    def test_known_value(self) -> None:
        # errors of +1, -1, +1, -1 -> sqrt(mean(1,1,1,1)) == 1.0
        actual = np.array([1.0, 2.0, 3.0, 4.0])
        predicted = np.array([2.0, 1.0, 4.0, 3.0])
        self.assertAlmostEqual(rmse(actual, predicted), 1.0)


class TripRmseTests(unittest.TestCase):
    """Trip energy is sum(rate * miles) over the links of a journey."""

    def test_hand_computed_two_journeys(self) -> None:
        journey_id = np.array(["A", "A", "B", "B"])
        miles = np.array([2.0, 3.0, 1.0, 4.0])
        actual = np.array([0.10, 0.20, 0.50, 0.25])
        predicted = np.array([0.15, 0.20, 0.50, 0.20])

        # A actual = 0.10*2 + 0.20*3 = 0.80 ; A pred = 0.15*2 + 0.20*3 = 0.90
        # B actual = 0.50*1 + 0.25*4 = 1.50 ; B pred = 0.50*1 + 0.20*4 = 1.30
        # diffs = -0.10, +0.20 -> sqrt(mean(0.01, 0.04)) = sqrt(0.025)
        expected = float(np.sqrt(0.025))
        self.assertAlmostEqual(
            trip_rmse(actual, predicted, journey_id, miles), expected
        )

    def test_offsetting_link_errors_cancel_within_a_trip(self) -> None:
        """The bias/variance split that motivates tracking both metrics."""
        journey_id = np.array(["A", "A"])
        miles = np.array([1.0, 1.0])
        actual = np.array([0.10, 0.20])
        predicted = np.array([0.15, 0.15])

        self.assertAlmostEqual(trip_rmse(actual, predicted, journey_id, miles), 0.0)
        self.assertGreater(rmse(actual, predicted), 0.0)

    def test_journey_order_does_not_matter(self) -> None:
        """Grouping is by id, not by adjacency — interleaved rows are fine."""
        journey_id = np.array(["A", "B", "A", "B"])
        miles = np.array([2.0, 1.0, 3.0, 4.0])
        actual = np.array([0.10, 0.50, 0.20, 0.25])
        predicted = np.array([0.15, 0.50, 0.20, 0.20])
        self.assertAlmostEqual(
            trip_rmse(actual, predicted, journey_id, miles), float(np.sqrt(0.025))
        )


class NrmseTests(unittest.TestCase):
    def test_is_rmse_over_the_mean(self) -> None:
        actual = np.array([1.0, 2.0, 3.0, 4.0])
        predicted = np.array([2.0, 1.0, 4.0, 3.0])
        self.assertAlmostEqual(nrmse(actual, predicted), 1.0 / 2.5)

    def test_a_non_positive_mean_is_an_error(self) -> None:
        with self.assertRaises(ValueError):
            nrmse(np.array([1.0, -1.0]), np.zeros(2))


class EvaluateTests(unittest.TestCase):
    JOURNEYS = np.array(["A", "A", "B", "B"])
    MILES = np.array([2.0, 3.0, 1.0, 4.0])
    ACTUAL = np.array([0.10, 0.20, 0.50, 0.25])
    PREDICTED = np.array([0.15, 0.20, 0.50, 0.20])

    def _evaluate(self, scale: float = 1.0) -> dict[str, float]:
        return evaluate(
            scale * self.ACTUAL,
            scale * self.PREDICTED,
            journey_id=self.JOURNEYS,
            miles=self.MILES,
        )

    def test_names_the_metrics(self) -> None:
        self.assertEqual(
            list(self._evaluate()), ["rmse", "trip_rmse", "link_nrmse", "trip_nrmse"]
        )

    def test_link_nrmse_is_on_energy_not_rate(self) -> None:
        energy = self.ACTUAL * self.MILES  # 0.20, 0.60, 0.50, 1.00
        predicted = self.PREDICTED * self.MILES  # 0.30, 0.60, 0.50, 0.80
        expected = float(np.sqrt((0.1**2 + 0.2**2) / 4) / energy.mean())
        self.assertAlmostEqual(self._evaluate()["link_nrmse"], expected)
        self.assertAlmostEqual(self._evaluate()["link_nrmse"], nrmse(energy, predicted))

    def test_trip_nrmse_is_trip_rmse_over_mean_trip_energy(self) -> None:
        # trips: actual 0.80 and 1.50 GGE, mean 1.15
        result = self._evaluate()
        self.assertAlmostEqual(result["trip_nrmse"], result["trip_rmse"] / 1.15)

    def test_normalized_metrics_do_not_depend_on_scale(self) -> None:
        """A vehicle using ten times the energy, predicted ten times as badly,
        scores the same, so a mean across vehicles weighs them equally."""
        small, large = self._evaluate(), self._evaluate(scale=10.0)
        self.assertAlmostEqual(large["trip_rmse"], 10 * small["trip_rmse"])
        self.assertAlmostEqual(large["link_nrmse"], small["link_nrmse"])
        self.assertAlmostEqual(large["trip_nrmse"], small["trip_nrmse"])

    def test_journey_id_and_miles_are_keyword_only(self) -> None:
        """Positional misuse must fail loudly rather than silently mis-score."""
        arr = np.array([1.0, 2.0])
        with self.assertRaises(TypeError):
            evaluate(arr, arr, arr, arr)  # type: ignore[misc]

    def test_trip_totals_sum_link_energy(self) -> None:
        actual, predicted = trip_totals(
            np.array([1.0, 2.0, 3.0]),
            np.array([1.0, 1.0, 1.0]),
            np.array(["A", "A", "B"]),
        )
        np.testing.assert_allclose(actual, [3.0, 3.0])
        np.testing.assert_allclose(predicted, [2.0, 1.0])

    def test_score_predictions_reads_the_contract_columns(self) -> None:
        frame = pd.DataFrame(
            {
                contract.JOURNEY: self.JOURNEYS,
                "miles": self.MILES,
                contract.TARGET: self.ACTUAL,
            }
        )
        self.assertEqual(score_predictions(frame, self.PREDICTED), self._evaluate())


def _links(journeys: int = 50, links: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    count = journeys * links
    return pd.DataFrame(
        {
            "journey_id": np.repeat([f"j{i:03d}" for i in range(journeys)], links),
            "link_start_time": np.tile(np.arange(links, dtype=float), journeys),
            "speed_mph": rng.uniform(5, 70, count),
            "grade_percent": rng.uniform(-5, 5, count),
            "miles": rng.uniform(0.01, 0.5, count),
            "sinuosity": rng.uniform(1.0, 1.5, count),
            "turn_degrees": rng.uniform(0, 90, count),
            "energy_rate_gge": rng.uniform(-0.01, 0.05, count),
        }
    )


class SplitTests(unittest.TestCase):
    def test_no_journey_is_on_both_sides(self) -> None:
        train, test = contract.split(_links())
        self.assertEqual(set(train["journey_id"]) & set(test["journey_id"]), set())
        self.assertEqual(len(train) + len(test), 200)
        self.assertGreater(len(test), 0)

    def test_the_split_does_not_depend_on_row_order(self) -> None:
        df = _links()
        shuffled = df.sample(frac=1.0, random_state=1)
        self.assertEqual(
            set(contract.split(df)[1]["journey_id"]),
            set(contract.split(shuffled)[1]["journey_id"]),
        )


class BuildInputsTests(unittest.TestCase):
    def test_shape_dtype_and_column_order(self) -> None:
        df = _links(journeys=2, links=3)
        matrix = contract.build_inputs(df)
        self.assertEqual(matrix.shape, (6, len(contract.INPUT_COLUMNS)))
        self.assertEqual(matrix.dtype, np.float32)
        speed = contract.INPUT_COLUMNS.index("speed_mph")
        np.testing.assert_allclose(matrix[:, speed], df["speed_mph"], rtol=1e-6)

    def test_previous_link_is_the_one_before_it_in_the_same_journey(self) -> None:
        df = _links(journeys=2, links=3)
        matrix = contract.build_inputs(df)
        prev_speed = contract.INPUT_COLUMNS.index("prev_speed_mph")
        has_prev = contract.INPUT_COLUMNS.index(contract.HAS_PREV)
        speeds = df["speed_mph"].to_numpy(dtype=np.float32)
        # Rows 0 and 3 open their journeys: nothing before them.
        np.testing.assert_array_equal(matrix[:, has_prev], [0, 1, 1, 0, 1, 1])
        np.testing.assert_allclose(
            matrix[:, prev_speed], [0, speeds[0], speeds[1], 0, speeds[3], speeds[4]]
        )

    def test_row_order_of_the_frame_is_kept(self) -> None:
        df = _links(journeys=3, links=4)
        shuffled = df.sample(frac=1.0, random_state=2)
        expected = pd.DataFrame(contract.build_inputs(df), index=df.index)
        np.testing.assert_array_equal(
            contract.build_inputs(shuffled), expected.loc[shuffled.index].to_numpy()
        )

    def test_links_without_a_journey_have_no_previous_link(self) -> None:
        sweep = pd.DataFrame(
            {"speed_mph": [30.0], "grade_percent": [0.0], "miles": [1.0]}
        )
        row = dict(zip(contract.INPUT_COLUMNS, contract.build_inputs(sweep)[0]))
        for column in (*contract.PREV_COLUMNS, contract.HAS_PREV):
            self.assertEqual(row[column], 0.0, column)

    def test_missing_geometry_takes_neutral_values(self) -> None:
        sweep = pd.DataFrame(
            {"speed_mph": [30.0], "grade_percent": [0.0], "miles": [1.0]}
        )
        row = dict(zip(contract.INPUT_COLUMNS, contract.build_inputs(sweep)[0]))
        self.assertEqual(row["sinuosity"], 1.0)
        self.assertEqual(row[contract.TURN], 0.0)

    def test_a_first_link_has_no_turn(self) -> None:
        df = _links(journeys=2, links=3)
        matrix = contract.build_inputs(df)
        turn = matrix[:, contract.INPUT_COLUMNS.index(contract.TURN)]
        self.assertEqual(turn[0], 0.0)
        self.assertEqual(turn[3], 0.0)
        self.assertAlmostEqual(float(turn[1]), df["turn_degrees"].iloc[1], places=4)

    def test_previous_sinuosity_follows_the_journey(self) -> None:
        df = _links(journeys=1, links=3)
        matrix = contract.build_inputs(df)
        prev = matrix[:, contract.INPUT_COLUMNS.index("prev_sinuosity")]
        np.testing.assert_allclose(
            prev[1:], df["sinuosity"].to_numpy(dtype=np.float32)[:2]
        )


if __name__ == "__main__":
    unittest.main()
