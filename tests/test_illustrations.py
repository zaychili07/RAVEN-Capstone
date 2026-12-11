"""Numerical identities for educational illustrations, not model validation.

Run from raven_presentation: python -m unittest discover -s tests -v
"""

import unittest

import numpy as np

from illustrations import (
    evidence_states,
    fractional_pool_weights,
    haar_basis,
    haar_decompose,
    haar_reconstruct,
    huber_loss,
    pair_interactions,
    pairwise_auc,
    synthetic_pattern,
)


class IllustrationIdentities(unittest.TestCase):
    def test_haar_inverse_energy_and_global_mean(self):
        cube = np.random.default_rng(391).normal(size=(4, 4, 4))
        basis = haar_basis()
        coefficients = haar_decompose(cube)
        np.testing.assert_allclose(basis @ basis.T, np.eye(64), atol=1e-14)
        np.testing.assert_allclose(haar_reconstruct(coefficients), cube, atol=1e-14)
        self.assertAlmostEqual(float(np.sum(cube**2)), float(np.sum(coefficients**2)), places=12)
        self.assertAlmostEqual(coefficients[0], 8.0 * cube.mean(), places=13)
        np.testing.assert_allclose(haar_reconstruct(coefficients, "global"), cube.mean(), atol=1e-14)

    def test_coarse_projection_is_eight_block_means(self):
        cube = np.arange(64, dtype=float).reshape(4, 4, 4)**2
        expected = np.empty_like(cube)
        for z in (0, 2):
            for y in (0, 2):
                for x in (0, 2):
                    region = np.s_[z:z+2, y:y+2, x:x+2]
                    expected[region] = cube[region].mean()
        result = haar_reconstruct(haar_decompose(cube), "coarse")
        np.testing.assert_allclose(result, expected, atol=1e-11)

    def test_fractional_conservation_for_odd_dimensions(self):
        for n in (5, 7):
            with self.subTest(n=n):
                weights = fractional_pool_weights(n)
                np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-14)
                np.testing.assert_allclose(weights.sum(axis=0), 4.0/n, atol=1e-14)
                values = np.arange(n, dtype=float)**2 - 2.0
                self.assertAlmostEqual((weights @ values).mean(), values.mean(), places=13)
                np.testing.assert_allclose(
                    weights.reshape(2, 2, n).mean(axis=1),
                    fractional_pool_weights(n, bins=2), atol=1e-14,
                )

    def test_interactions_known_answer_and_factorized_identity(self):
        result = pair_interactions([[2.0, 3.0], [-1.0, 4.0]], [0.5, -2.0])
        np.testing.assert_allclose(result["pair_matrix"], [[0.0, 11.0], [0.0, 0.0]])
        np.testing.assert_allclose(result["allocation"], [5.5, 5.5])
        self.assertAlmostEqual(result["direct_sum"], 11.0)
        self.assertAlmostEqual(result["factorized_sum"], 11.0)
        rng = np.random.default_rng(916)
        result = pair_interactions(rng.normal(size=(3, 7)), [1.2, -0.8, 0.3])
        self.assertAlmostEqual(result["direct_sum"], result["factorized_sum"], places=12)
        self.assertAlmostEqual(result["direct_sum"], result["allocation"].sum(), places=12)
        np.testing.assert_array_equal(np.tril(result["pair_matrix"]), np.zeros((7, 7)))

    def test_auc_ties_and_undefined_class(self):
        auc, matrix = pairwise_auc([1.0, 2.0], [0.0, 1.0, 3.0])
        np.testing.assert_array_equal(matrix, [[1.0, 0.5, 0.0], [1.0, 1.0, 0.0]])
        self.assertAlmostEqual(auc, 7.0/12.0)
        auc, matrix = pairwise_auc([], [0.1, 0.2])
        self.assertTrue(np.isnan(auc))
        self.assertEqual(matrix.shape, (0, 2))

    def test_evidence_normalization_and_pure_endpoints(self):
        joint = [0.1, 0.4, 0.2, 0.3]
        for r in (0.0, 0.7, 1.0):
            for a in (0.0, 0.8, 1.0):
                for u in (0.0, 0.3, 1.0):
                    result = evidence_states(r, a, u, joint)
                    self.assertEqual(len(result), 6)
                    self.assertAlmostEqual(sum(result.values()), 1.0, places=14)
                    self.assertTrue(all(0.0 <= value <= 1.0 for value in result.values()))
        self.assertEqual(evidence_states(0, 1, 0, joint)["UNRELATED"], 1.0)
        self.assertEqual(evidence_states(1, 0, 0, joint)["UNASSESSABLE"], 1.0)
        self.assertEqual(evidence_states(1, 1, 1, joint)["UNCERTAIN"], 1.0)
        self.assertEqual(evidence_states(1, 1, 0, [0, 0, 0, 1])["BOTH_DEFINITE"], 1.0)

    def test_huber_known_values_and_large_linear_branch(self):
        np.testing.assert_allclose(huber_loss([-2, -1, 0, 0.5, 1, 2], 1), [1.5, 0.5, 0, 0.125, 0.5, 1.5])
        self.assertTrue(np.isfinite(huber_loss(1e200, 1.0)))
        self.assertEqual(huber_loss(0.0, 0.5), 0.0)

    def test_synthetic_lattices_and_invalid_inputs(self):
        for kind in ("localized", "two_regions", "diffuse"):
            cube = synthetic_pattern(kind)
            self.assertEqual(cube.shape, (4, 4, 4))
            self.assertTrue(np.all(np.isfinite(cube)))
            np.testing.assert_allclose(haar_reconstruct(haar_decompose(cube)), cube, atol=1e-14)
        invalid_calls = [
            lambda: fractional_pool_weights(0),
            lambda: fractional_pool_weights(5.5),
            lambda: haar_decompose(np.zeros((3, 4, 4))),
            lambda: haar_reconstruct(np.zeros(64), "unknown"),
            lambda: huber_loss([1], 0),
            lambda: pairwise_auc([np.nan], [0]),
            lambda: evidence_states(None, 1, 0, [1, 0, 0, 0]),
            lambda: evidence_states(1, 1, 0, [0.3, 0.3, 0.3, 0.3]),
            lambda: pair_interactions(np.ones((2, 3)), [1]),
        ]
        for call in invalid_calls:
            with self.subTest(call=call), self.assertRaises(ValueError):
                call()


if __name__ == "__main__":
    unittest.main()
