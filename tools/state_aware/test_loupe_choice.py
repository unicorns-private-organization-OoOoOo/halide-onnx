"""Synthetic-only behavioral checks for the shared Loupe choice fitter.

Run from the repository root:
    python -m unittest discover -s tools/state_aware -p test_loupe_choice.py
"""
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.special import expit

try:
    from . import loupe_choice as choice
except ImportError:
    import loupe_choice as choice


def decision(features, target, weight=1.0):
    return {"features": np.asarray(features, dtype=np.float64),
            "target": np.asarray(target, dtype=np.float64), "weight": weight}


def raw_model(beta):
    return {"beta": np.asarray(beta, dtype=np.float64),
            "mean": np.zeros(len(beta)), "scale": np.ones(len(beta)), "basis": "linear"}


class ChoiceTests(unittest.TestCase):
    def test_two_choices_are_exactly_bradley_terry(self):
        x = np.array([[2.0, -1.0, 0.5], [-0.2, 0.3, 1.2]])
        beta = np.array([0.4, -0.7, 0.2])
        margin = (x[0] - x[1]) @ beta
        for target in (0.0, 0.3, 0.5, 1.0):
            with self.subTest(target=target):
                loss, gradient = choice.objective_gradient(
                    beta, [decision(x, [target, 1 - target], 7.0)], l2=0.2)
                expected_loss = np.logaddexp(0, margin) - target * margin + 0.1 * (beta @ beta)
                expected_gradient = (expit(margin) - target) * (x[0] - x[1]) + 0.2 * beta
                assert_allclose(loss, expected_loss, rtol=1e-13)
                assert_allclose(gradient, expected_gradient, rtol=1e-13, atol=1e-15)
                assert_allclose(choice.predict_choice(raw_model(beta), x),
                                [expit(margin), expit(-margin)], rtol=1e-13)

    def test_candidate_permutation_equivariance(self):
        row = decision([[-2, 3], [0, -1], [4, 2]], [0.2, 0.7, 0.1], 2.0)
        order = np.array([2, 0, 1])
        permuted = decision(row["features"][order], row["target"][order], row["weight"])
        beta = np.array([0.3, -0.2])
        a = choice.objective_gradient(beta, [row], l2=0.3)
        b = choice.objective_gradient(beta, [permuted], l2=0.3)
        assert_allclose(a[0], b[0], atol=1e-14)
        assert_allclose(a[1], b[1], atol=1e-14)
        model = choice.fit_choice([row], basis="quadratic", l2=0.3)
        other = choice.fit_choice([permuted], basis="quadratic", l2=0.3)
        assert_allclose(model["beta"], other["beta"], atol=1e-10)
        assert_allclose(choice.predict_choice(model, permuted["features"]),
                        choice.predict_choice(model, row["features"])[order], atol=1e-14)

    def test_duplicate_half_weight_decision_is_identical(self):
        first = decision([[-2, 3], [0, -1], [4, 2]], [0, 1, 0], 3.0)
        second = decision([[1, 3], [2, 4]], [0.4, 0.6], 1.0)
        half = dict(first, weight=1.5)
        original, split = [first, second], [half, half, second]
        beta = np.array([0.3, -0.2])
        a = choice.objective_gradient(beta, original, l2=0.15)
        b = choice.objective_gradient(beta, split, l2=0.15)
        assert_allclose(a[0], b[0], atol=1e-14)
        assert_allclose(a[1], b[1], atol=1e-14)
        fitted = choice.fit_choice(original, basis="quadratic", l2=0.15)
        duplicate = choice.fit_choice(split, basis="quadratic", l2=0.15)
        for key in ("beta", "mean", "scale", "train_loss"):
            assert_allclose(fitted[key], duplicate[key], atol=1e-10)

    def test_quadratic_learns_middle_but_linear_cannot(self):
        row = decision([[-1], [0], [1]], [0, 1, 0])
        linear = choice.fit_choice([row], basis="linear", l2=0.01)
        quadratic = choice.fit_choice([row], basis="quadratic", l2=0.01)
        self.assertTrue(linear["converged"])
        self.assertTrue(quadratic["converged"])
        self.assertEqual(linear["beta"].shape, (1,))
        self.assertEqual(quadratic["beta"].shape, (2,))
        assert_allclose(choice.predict_choice(linear, row["features"]), np.full(3, 1 / 3))
        self.assertGreater(choice.predict_choice(quadratic, row["features"])[1], 0.9)
        self.assertLess(quadratic["beta"][1], 0)
        # A scalar linear utility is monotone (or constant), so neither sign
        # of its coefficient can make this interior candidate the best choice.
        for slope in (-100, -1, 0, 1, 100):
            self.assertLessEqual(choice.predict_choice(raw_model([slope]), row["features"])[1], 1 / 3)

    def test_scaler_has_per_decision_mass_and_prediction_is_read_only(self):
        rows = [decision([[0, 4], [2, 4]], [0, 1], 3.0),
                decision([[10, 4], [20, 4], [30, 4]], [0, 1, 0], 1.0)]
        model = choice.fit_choice(rows, basis="quadratic", l2=0.1)
        x = np.concatenate([row["features"] for row in rows])
        weights = np.array([3 / 8, 3 / 8, 1 / 12, 1 / 12, 1 / 12])
        mean = np.average(x, axis=0, weights=weights)
        scale = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=weights))
        scale[1] = 1
        assert_allclose(model["mean"], mean)
        assert_allclose(model["scale"], scale)
        before = {key: model[key].copy() for key in ("mean", "scale", "beta")}
        held_out = np.array([[1000.0, 4], [-1000, 4], [0, 4]])
        features_before = held_out.copy()
        z = (held_out - mean) / scale
        expected_utility = np.concatenate([z, z ** 2], axis=1) @ model["beta"]
        assert_allclose(choice.predict_utility(model, held_out), expected_utility)
        choice.predict_choice(model, held_out)
        for key, value in before.items():
            assert_array_equal(model[key], value)
        assert_array_equal(held_out, features_before)
        # Reproducing the fitted objective requires explicitly transformed data.
        transformed = []
        for row in rows:
            z = (row["features"] - model["mean"]) / model["scale"]
            transformed.append(dict(row, features=np.concatenate([z, z ** 2], axis=1)))
        loss, _ = choice.objective_gradient(model["beta"], transformed, model["l2"])
        assert_allclose(loss, model["train_loss"], atol=1e-14)

    def test_analytic_gradient_matches_finite_differences(self):
        rows = [decision([[-1, 2], [0.5, -0.2], [1.5, 0.7]], [0, 1, 0], 2.0),
                decision([[0.2, -0.1], [1.2, 0.8]], [0.3, 0.7], 0.5)]
        for basis in ("linear", "quadratic"):
            with self.subTest(basis=basis):
                design = [dict(row, features=(row["features"] if basis == "linear" else
                          np.concatenate([row["features"], row["features"] ** 2], axis=1))) for row in rows]
                beta = np.linspace(-0.3, 0.4, design[0]["features"].shape[1])
                _, analytic = choice.objective_gradient(beta, design, l2=0.17)
                numeric = np.empty_like(beta)
                for i in range(len(beta)):
                    delta = np.zeros_like(beta)
                    delta[i] = 1e-6
                    plus = choice.objective_gradient(beta + delta, design, l2=0.17)[0]
                    minus = choice.objective_gradient(beta - delta, design, l2=0.17)[0]
                    numeric[i] = (plus - minus) / 2e-6
                assert_allclose(analytic, numeric, rtol=1e-6, atol=1e-8)

    def test_probabilities_and_loss_are_overflow_stable(self):
        features = np.array([[1000.0], [999.0], [-1000.0]])
        probabilities = choice.predict_choice(raw_model([1.0]), features)
        assert_allclose(probabilities[:2], [expit(1.0), expit(-1.0)])
        self.assertEqual(probabilities[2], 0)
        self.assertTrue(np.all(np.isfinite(probabilities)))
        assert_allclose(probabilities.sum(), 1)
        loss, gradient = choice.objective_gradient([1.0], [decision(features, [0, 0, 1])], l2=0)
        assert_allclose(loss, 2000 + np.logaddexp(0, -1))
        self.assertTrue(np.all(np.isfinite(gradient)))
        # Shared huge offsets must not erase ordinary log probabilities.
        loss, _ = choice.objective_gradient([1.0], [decision([[1e20], [1e20]], [1, 0])], l2=0)
        assert_allclose(loss, np.log(2))

    def test_callback_reports_accepted_iterations_and_limit(self):
        records = []
        row = decision([[-1], [0], [1]], [0, 1, 0])
        model = choice.fit_choice([row], basis="quadratic", l2=0.01, maxiter=1, callback=records.append)
        self.assertEqual(model["n_iter"], 1)
        self.assertFalse(model["converged"])
        self.assertTrue(model["termination_reason"])
        self.assertEqual([record["iteration"] for record in records], [0, 1])
        self.assertEqual(len(records), model["n_iter"] + 1)
        for record in records:
            self.assertEqual(set(record), {"iteration", "max_iterations", "loss", "data_loss",
                                          "regularization", "gradient_norm", "elapsed_s"})
            self.assertEqual(record["max_iterations"], 1)
            self.assertTrue(all(np.isfinite(value) for value in record.values()))
            self.assertGreaterEqual(record["gradient_norm"], 0)
            assert_allclose(record["loss"], record["data_loss"] + record["regularization"])
        self.assertGreaterEqual(records[1]["elapsed_s"], records[0]["elapsed_s"])
        self.assertLess(records[1]["loss"], records[0]["loss"])
        assert_allclose(records[-1]["loss"], model["train_loss"])

    def test_invalid_decisions_are_rejected(self):
        valid = decision([[0], [1]], [0, 1])
        invalid = [[], [{}], [dict(valid, features=[[1]])],
                   [dict(valid, features=[0, 1])], [dict(valid, features=np.empty((2, 0)))],
                   [dict(valid, features=[[np.nan], [1]])], [dict(valid, features=[[0], [np.inf]])],
                   [dict(valid, target=[1])], [dict(valid, target=[[0, 1]])],
                   [dict(valid, target=[0, 0])], [dict(valid, target=[-0.2, 1.2])],
                   [dict(valid, target=[np.nan, 0])], [dict(valid, target=[0, np.inf])],
                   [valid, decision([[0, 1], [1, 2]], [0, 1])]]
        invalid.extend([{key: value for key, value in valid.items() if key != missing}]
                       for missing in ("features", "target", "weight"))
        invalid.extend([dict(valid, weight=weight)] for weight in (0, -1, np.nan, np.inf, True, "1"))
        for rows in invalid:
            with self.subTest(rows=rows):
                with self.assertRaises(ValueError):
                    choice.fit_choice(rows)
                with self.assertRaises(ValueError):
                    choice.objective_gradient([0], rows)

    def test_invalid_parameters_and_predictions_are_rejected(self):
        rows = [decision([[0], [1]], [0, 1])]
        for options in ({"basis": "cubic"}, {"l2": -1}, {"l2": np.nan},
                        {"maxiter": 0}, {"maxiter": -1}, {"maxiter": 1.5},
                        {"maxiter": True}, {"callback": 4}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                choice.fit_choice(rows, **options)
        for beta in ([1, 2], [[1]], [np.nan]):
            with self.subTest(beta=beta), self.assertRaises(ValueError):
                choice.objective_gradient(beta, rows)
        model = raw_model([1])
        for features in ([[1]], [[np.inf], [0]], [[0, 1], [1, 2]], [0, 1]):
            with self.subTest(features=features), self.assertRaises(ValueError):
                choice.predict_choice(model, features)
        with self.assertRaises(ValueError):
            choice.predict_utility(dict(model, scale=[0]), [[1]])
        assert_allclose(choice.predict_utility(model, [[1]]), [1])


if __name__ == "__main__":
    unittest.main()
