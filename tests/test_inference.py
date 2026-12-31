"""Checks on the likelihood, the best fit, the grid posterior and our MCMC sampler."""

import time
import unittest
import warnings

import numpy as np
from scipy.linalg import solve_triangular

import cosmology as cosmo
import data_loader as dl
import inference as inf

OM_GRID = np.linspace(0.25, 0.42, 200)
M_GRID = np.linspace(23.76, 23.87, 200)


class Week2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.flow = flow = dl.load_hubble_flow()[0]
        cls.L = inf.cholesky_lower(flow.cov)
        cls.sigma = np.sqrt(np.diag(flow.cov))
        cls.data = (flow.z_hd, flow.z_hel, flow.m_obs)
        cls.m_test = cosmo.m_model_flat_lcdm(flow.z_hd, flow.z_hel, 0.30, 23.81)
        cls.full, cls.full_chi2 = cls.fit(cls.L)
        cls.diag, cls.diag_chi2 = cls.fit(np.diag(cls.sigma))
        cls.grid = inf.grid_posterior_flat_lcdm(*cls.data, cls.L, OM_GRID, M_GRID)

    @classmethod
    def fit(cls, L):
        return inf.best_fit(lambda t: inf.log_posterior_flat_lcdm(t, *cls.data, L), [0.30, 23.81])

    # Checkmark 6
    def test_covariance_and_cholesky(self):
        self.assertEqual(self.L.shape, (1590, 1590))
        self.assertLess(np.abs(self.L @ self.L.T - self.flow.cov).max(), 1e-12)
        self.assertEqual(np.count_nonzero(np.triu(self.L, 1)), 0)
        self.assertAlmostEqual(np.median(self.sigma), 0.1537, places=4)

    def test_invalid_covariance_is_refused(self):
        with self.assertRaises(np.linalg.LinAlgError):
            inf.cholesky_lower(np.array([[1.0, 2.0], [2.0, 1.0]]))

    # Checkmark 7
    def test_chi2_value_and_direct_solve(self):
        ours = inf.chi2_correlated(self.flow.m_obs, self.m_test, self.L)
        r = self.flow.m_obs - self.m_test
        self.assertAlmostEqual(ours, 1418.02, places=2)
        self.assertLess(abs(ours - r @ np.linalg.solve(self.flow.cov, r)), 1e-10)

    def test_chi2_by_hand(self):
        # C = [[1, 0.5], [0.5, 1]] and r = (1, 0) give r^T C^-1 r = 4/3.
        L = inf.cholesky_lower(np.array([[1.0, 0.5], [0.5, 1.0]]))
        self.assertAlmostEqual(inf.chi2_correlated(np.array([1.0, 0.0]), np.zeros(2), L), 4 / 3)

    def test_uncorrelated_case_is_the_ordinary_chi2(self):
        ordinary = np.sum(((self.flow.m_obs - self.m_test) / self.sigma) ** 2)
        ours = inf.chi2_correlated(self.flow.m_obs, self.m_test, np.diag(self.sigma))
        self.assertAlmostEqual(ours, ordinary, places=8)

    def test_shuffled_rows_raise_chi2(self):
        r = np.random.default_rng(42).permutation(self.flow.m_obs - self.m_test)
        self.assertAlmostEqual(inf.chi2_correlated(r, 0.0, self.L), 1943, delta=1)

    def test_log_posterior_is_fast(self):
        times = []
        for _ in range(200):
            start = time.perf_counter()
            inf.log_posterior_flat_lcdm((0.30, 23.81), *self.data, self.L)
            times.append(time.perf_counter() - start)
        self.assertLess(np.median(times), 2e-3)

    def test_prior_and_the_half(self):
        inside = inf.log_posterior_flat_lcdm((0.30, 23.81), *self.data, self.L)
        self.assertAlmostEqual(inside, -0.5 * 1418.02, places=1)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for theta in [(-0.1, 23.81), (1.1, 23.81), (0.3, 22.9), (0.3, 24.6)]:
                self.assertEqual(inf.log_posterior_flat_lcdm(theta, *self.data, self.L), -np.inf)

    def test_prior_box_includes_its_corners(self):
        self.assertEqual(inf.log_prior_flat_lcdm(0.0, 23.0), 0.0)
        self.assertEqual(inf.log_prior_flat_lcdm(1.0, 24.5), 0.0)

    # Checkmark 8
    def test_full_covariance_best_fit(self):
        self.assertAlmostEqual(self.full[0], 0.3316, places=3)
        self.assertAlmostEqual(self.full[1], 23.8072, places=3)
        self.assertAlmostEqual(self.full_chi2, 1402.92, places=1)

    def test_diagonal_only_best_fit(self):
        self.assertAlmostEqual(self.diag[0], 0.3505, places=2)
        self.assertAlmostEqual(self.diag_chi2, 1326, delta=1)

    def test_search_must_start_inside_the_prior(self):
        with self.assertRaises(ValueError):
            inf.best_fit(lambda t: inf.log_posterior_flat_lcdm(t, *self.data, self.L), [-0.2, 23.81])

    def test_failed_search_is_reported(self):
        with self.assertRaises(RuntimeError):
            inf.best_fit(lambda theta: theta[0], [1.0])  # rises for ever, so there is no peak

    # Checkmark 9
    def test_grid_matches_the_best_fit(self):
        self.assertAlmostEqual(self.grid.chi2_min, self.full_chi2, places=1)
        self.assertGreaterEqual(self.grid.chi2_min, self.full_chi2 - 1e-6)

    def test_grid_results(self):
        mean, std, (low, mid, high) = inf.summarise(self.grid.Om, self.grid.P_Om)
        self.assertAlmostEqual(mean, 0.332, places=3)
        self.assertAlmostEqual(std, 0.018, places=3)
        for value, target in [(low, 0.314), (mid, 0.332), (high, 0.350)]:
            self.assertAlmostEqual(value, target, delta=0.001)
        mean, std, _ = inf.summarise(self.grid.M, self.grid.P_M)
        self.assertAlmostEqual(mean, 23.807, places=3)
        self.assertAlmostEqual(std, 0.007, places=3)

    def test_grid_curves_are_normalised(self):
        grid = self.grid
        self.assertEqual(grid.delta_chi2.min(), 0.0)
        self.assertAlmostEqual(grid.P_Om.sum() * (grid.Om[1] - grid.Om[0]), 1.0)
        self.assertAlmostEqual(grid.P_M.sum() * (grid.M[1] - grid.M[0]), 1.0)

    def test_grid_is_wide_enough(self):
        P = self.grid.P_2d
        edge = max(P[0].max(), P[-1].max(), P[:, 0].max(), P[:, -1].max())
        self.assertLess(edge / P.max(), 1e-4)

    def test_marginalising_matches_exact_algebra(self):
        # chi2 is a parabola in M_script, so that integral can also be done by hand.
        ones = solve_triangular(self.L, np.ones(1590), lower=True)
        exact = []
        for Om in OM_GRID:
            r = self.flow.m_obs - cosmo.m_model_flat_lcdm(*self.data[:2], Om, 0.0)
            w = solve_triangular(self.L, r, lower=True)
            exact.append(w @ w - (ones @ w) ** 2 / (ones @ ones))
        exact = np.exp(-0.5 * (np.array(exact) - min(exact)))
        exact /= exact.sum() * (OM_GRID[1] - OM_GRID[0])
        self.assertLess(np.abs(exact - self.grid.P_Om).max() / exact.max(), 1e-3)

    def test_error_bar_is_honest_on_simulated_data(self):
        # Make 1,000 fake catalogues with a known Om = 0.30. The 68% interval
        # should contain the truth about 68% of the time.
        fine = np.linspace(0.18, 0.44, 261)
        base = np.column_stack([cosmo.m_model_flat_lcdm(*self.data[:2], Om, 0.0) for Om in fine])
        W = solve_triangular(self.L, np.column_stack([base, np.ones(1590)]), lower=True)
        W_base, ones = W[:, :-1], W[:, -1] / np.linalg.norm(W[:, -1])
        W_base = W_base - np.outer(ones, ones @ W_base)  # removes any constant offset
        truth = np.argmin(np.abs(fine - 0.30))
        noise = np.random.default_rng(42).standard_normal((1590, 1000))
        noise -= np.outer(ones, ones @ noise)
        fake = W_base[:, [truth]] + noise
        chi2 = (fake ** 2).sum(0) - 2 * W_base.T @ fake + (W_base ** 2).sum(0)[:, None]
        hits, means = 0, []
        for column in chi2.T:
            mean, _, (low, _, high) = inf.summarise(fine, np.exp(-0.5 * (column - column.min())))
            hits += low <= 0.30 <= high
            means.append(mean)
        self.assertAlmostEqual(hits / 1000, 0.683, delta=0.045)  # 3 standard errors
        self.assertAlmostEqual(np.mean(means), 0.30, delta=0.003)

    # Checkmark 11
    def test_step_size_decides_the_acceptance(self):
        def log_post(theta):
            return inf.log_posterior_flat_lcdm(theta, *self.data, self.L)

        def accepted(step_scales):
            return inf.run_metropolis_hastings(log_post, [0.30, 23.81], step_scales, 500)[1]

        self.assertGreater(accepted([0.0005, 0.0002]), 0.85)
        self.assertLess(accepted([0.15, 0.08]), 0.05)
        self.assertTrue(0.25 < accepted([0.02, 0.0075]) < 0.45)


class Week4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        flow = dl.load_hubble_flow()[0]
        cls.data = (flow.z_hd, flow.z_hel, flow.m_obs)
        cls.L = inf.cholesky_lower(flow.cov)

    def log_post(self, theta):
        return inf.log_posterior_flat_wcdm(theta, *self.data, self.L)

    # Checkmark 17
    def test_wcdm_best_fit(self):
        (Om, w, M_script), chi2 = inf.best_fit(self.log_post, [0.30, -1.0, 23.81])
        self.assertAlmostEqual(Om, 0.2884, places=3)
        self.assertAlmostEqual(w, -0.894, delta=0.003)
        self.assertAlmostEqual(M_script, 23.811, places=3)
        self.assertAlmostEqual(chi2, 1402.47, delta=0.01)
        # Checkmark 19: wCDM contains LCDM, so it can only fit better, but barely does.
        _, lcdm = inf.best_fit(
            lambda t: inf.log_posterior_flat_lcdm(t, *self.data, self.L), [0.30, 23.81])
        self.assertAlmostEqual(chi2 - lcdm, -0.45, delta=0.01)
        self.assertAlmostEqual(chi2 - lcdm + np.log(1590), 6.92, delta=0.02)

    def test_w_minus_one_gives_the_lcdm_posterior(self):
        for Om, M_script in ((0.30, 23.81), (0.05, 23.7), (0.9, 24.4)):
            self.assertAlmostEqual(
                self.log_post((Om, -1.0, M_script)),
                inf.log_posterior_flat_lcdm((Om, M_script), *self.data, self.L), places=8)

    def test_wcdm_prior_box(self):
        for theta in ((0.0, -3.0, 23.0), (1.0, 0.0, 24.5)):
            self.assertEqual(inf.log_prior_flat_wcdm(*theta), 0.0)
        good = (0.3, -1.0, 23.8)
        for i, bad in ((0, -0.01), (0, 1.01), (1, -3.01), (1, 0.01), (2, 22.99), (2, 24.51)):
            theta = [bad if j == i else value for j, value in enumerate(good)]
            self.assertEqual(self.log_post(theta), -np.inf, theta)

    def test_many_points_at_once_give_the_same_answers(self):
        for log_prior, model, one_point, thetas in (
                (inf.log_prior_flat_lcdm, cosmo.m_model_flat_lcdm, inf.log_posterior_flat_lcdm,
                 [(0.30, 23.81), (-0.1, 23.81), (0.9, 24.4)]),
                (inf.log_prior_flat_wcdm, cosmo.m_model_flat_wcdm, inf.log_posterior_flat_wcdm,
                 [(0.30, -0.9, 23.81), (0.30, 0.1, 23.81), (0.05, -2.5, 23.5)])):
            def many(points):
                return inf.log_posterior_many(np.array(points), log_prior, model, *self.data, self.L)
            np.testing.assert_allclose(
                many(thetas), [one_point(t, *self.data, self.L) for t in thetas], rtol=1e-12)
            self.assertEqual(many(thetas[1:2])[0], -np.inf)  # every point outside the prior

    def test_undefined_model_has_zero_probability(self):
        value = inf.log_likelihood_flat_wcdm(-0.5, -1.0, 23.8, *self.data, self.L)
        self.assertEqual(value, -np.inf)


class BinnedResiduals(unittest.TestCase):
    def test_independent_errors(self):
        # Errors of 1 and 2 give weights 0.8 and 0.2, and a combined error of sqrt(0.8).
        z, r = np.array([0.1, 0.2, 0.9]), np.array([1.0, 2.0, 5.0])
        z_mean, r_mean, error = inf.bin_residuals(z, r, np.diag([1.0, 4.0, 9.0]), [0.05, 0.5, 1.0])
        np.testing.assert_allclose(z_mean, [0.12, 0.9])
        np.testing.assert_allclose(r_mean, [1.2, 5.0])
        np.testing.assert_allclose(error, [np.sqrt(0.8), 3.0])

    def test_shared_errors_do_not_average_out(self):
        # Two supernovae with exactly the same error are no better than one.
        z, r = np.array([0.1, 0.2]), np.array([1.0, 3.0])
        _, r_mean, error = inf.bin_residuals(z, r, np.ones((2, 2)), [0.05, 0.5])
        self.assertAlmostEqual(r_mean[0], 2.0)
        self.assertAlmostEqual(error[0], 1.0)

    def test_point_on_the_last_edge_is_kept(self):
        z = np.array([0.1, 0.9, 1.0, 1.1])  # the last point lies outside all bins
        z_mean, _, _ = inf.bin_residuals(z, z, np.eye(4), [0.05, 0.5, 1.0])
        np.testing.assert_allclose(z_mean, [0.1, 0.95])

    def test_empty_bins_are_left_out(self):
        z = np.array([0.1, 0.9])
        z_mean, _, _ = inf.bin_residuals(z, z, np.eye(2), [0.05, 0.3, 0.6, 1.0])
        np.testing.assert_allclose(z_mean, [0.1, 0.9])


class MetropolisHastings(unittest.TestCase):
    """The sampler on simple targets whose exact answers are known."""

    def test_tilted_bell_curve(self):
        # The same shape as our posterior: unequal widths and a correlation of 0.84.
        mean, width = np.array([0.33, 23.81]), np.array([0.018, 0.007])
        inverse = np.linalg.inv(np.outer(width, width) * [[1.0, 0.84], [0.84, 1.0]])
        chain, _ = inf.run_metropolis_hastings(
            lambda t: -0.5 * (t - mean) @ inverse @ (t - mean), mean, [0.02, 0.0075], 50_000)
        self.assertLess(np.abs((chain.mean(axis=0) - mean) / width).max(), 0.1)
        self.assertLess(np.abs(chain.std(axis=0) / width - 1).max(), 0.06)
        self.assertAlmostEqual(np.corrcoef(chain.T)[0, 1], 0.84, delta=0.03)

    def test_exact_acceptance_rate(self):
        # Theory for a bell curve of width 1 and steps of width s: (2/pi) arctan(2/s).
        _, rate = inf.run_metropolis_hastings(lambda t: -0.5 * t @ t, [0.0], [2.0], 50_000)
        self.assertAlmostEqual(rate, 0.5, delta=0.01)

    def test_walls_of_the_prior(self):
        # A flat box from 0 to 1 has mean 1/2 and standard deviation 1/sqrt(12).
        chain, _ = inf.run_metropolis_hastings(
            lambda t: 0.0 if 0 <= t[0] <= 1 else -np.inf, [0.1], [0.5], 50_000)
        self.assertTrue(chain.min() >= 0 and chain.max() <= 1)
        self.assertAlmostEqual(chain.mean(), 0.5, delta=0.01)
        self.assertAlmostEqual(chain.std(), 12 ** -0.5, delta=0.005)

    def test_rejected_steps_are_stored_as_repeats(self):
        start = [0.5, -0.5]
        chain, rate = inf.run_metropolis_hastings(lambda t: -0.5 * t @ t, start, [2.0, 2.0], 2000)
        self.assertEqual(chain.shape, (2000, 2))
        moved = (np.diff(chain, axis=0, prepend=[start]) != 0).any(axis=1)
        self.assertEqual(moved.mean(), rate)

    def test_same_seed_same_chain(self):
        def run(seed):
            return inf.run_metropolis_hastings(lambda t: -0.5 * t @ t, [0.0], [1.0], 100, seed)[0]
        self.assertTrue(np.array_equal(run(1), run(1)))
        self.assertFalse(np.array_equal(run(1), run(2)))

    def test_walk_must_start_inside_the_prior(self):
        with self.assertRaises(ValueError):
            inf.run_metropolis_hastings(lambda t: -np.inf, [0.0], [1.0], 10)
