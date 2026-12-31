"""Checks on the distance model against exact formulas and astropy."""

import time
import unittest
import warnings

import numpy as np
from astropy.cosmology import FlatLambdaCDM, FlatwCDM
from scipy.integrate import quad

import cosmology as cosmo
import data_loader as dl


def matter_only_exact(z_hd, z_hel):
    """dL_tilde when Om = 1, where the integral can be done by hand."""
    return 2.0 * (1.0 + z_hel) * (1.0 - 1.0 / np.sqrt(1.0 + z_hd))


class DistanceModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        df = dl.load_catalogue()
        df = df[df["zHD"] > dl.Z_MIN]
        cls.z_hd = df["zHD"].to_numpy()
        cls.z_hel = df["zHEL"].to_numpy()

    def test_expansion_rate_is_one_today(self):
        for Om in (0.05, 0.3, 1.0):
            self.assertAlmostEqual(cosmo.E_flat_lcdm(0.0, Om), 1.0, places=15)

    def test_matter_only_matches_the_exact_formula(self):
        ours = cosmo.dL_tilde_flat_lcdm(self.z_hd, self.z_hel, 1.0)
        worst = np.abs(ours - matter_only_exact(self.z_hd, self.z_hel)).max()
        self.assertLess(worst, 1e-5)

    def test_matches_astropy(self):
        # astropy takes one redshift, so z_hd goes in both places here.
        ours = cosmo.mu_flat_lcdm(self.z_hd, self.z_hd, 0.3, H0=70.0)
        theirs = FlatLambdaCDM(H0=70.0, Om0=0.3).distmod(self.z_hd).value
        self.assertLess(np.abs(ours - theirs).max(), 1e-4)

    def test_matches_direct_integration_with_both_redshifts(self):
        for z, zh in zip(self.z_hd[::200], self.z_hel[::200]):
            exact = (1 + zh) * quad(lambda x: 1 / cosmo.E_flat_lcdm(x, 0.3), 0, z)[0]
            self.assertAlmostEqual(cosmo.dL_tilde_flat_lcdm(z, zh, 0.3), exact, places=6)

    def test_h0_and_m_script_only_shift_the_curve(self):
        a = cosmo.mu_flat_lcdm(self.z_hd, self.z_hel, 0.3, H0=70.0)
        b = cosmo.mu_flat_lcdm(self.z_hd, self.z_hel, 0.3, H0=74.0)
        self.assertLess(np.ptp(a - b), 1e-12)
        m = cosmo.m_model_flat_lcdm(self.z_hd, self.z_hel, 0.3, M_script=23.81)
        self.assertLess(np.ptp(m - a), 1e-12)

    def test_more_matter_means_brighter_supernovae(self):
        z = np.array([1.0])
        gap = cosmo.m_model_flat_lcdm(z, z, 1.0) - cosmo.m_model_flat_lcdm(z, z, 0.3)
        self.assertAlmostEqual(gap[0], -0.598, places=3)

    def test_redshift_beyond_the_grid_is_refused(self):
        z = np.array([0.5, 2.6])
        with self.assertRaises(ValueError):
            cosmo.dL_tilde_flat_lcdm(z, z, 0.3)
        with self.assertRaises(ValueError):
            cosmo.dL_tilde_flat_wcdm(z, z, 0.3, -0.9)

    def test_one_evaluation_takes_under_a_millisecond(self):
        times = []
        for _ in range(200):
            start = time.perf_counter()
            cosmo.m_model_flat_lcdm(self.z_hd, self.z_hel, 0.3, 23.81)
            times.append(time.perf_counter() - start)
        self.assertLess(np.median(times), 1e-3)

    # Checkmark 16
    def test_w_minus_one_gives_lcdm_back(self):
        ours = cosmo.m_model_flat_wcdm(self.z_hd, self.z_hel, 0.30, -1.0, 23.81)
        lcdm = cosmo.m_model_flat_lcdm(self.z_hd, self.z_hel, 0.30, 23.81)
        self.assertLess(np.abs(ours - lcdm).max(), 1e-13)

    def test_w_zero_behaves_like_matter(self):
        # Dark energy with w = 0 thins out exactly like matter, so Om stops mattering.
        ours = cosmo.dL_tilde_flat_wcdm(self.z_hd, self.z_hel, 0.3, 0.0)
        self.assertLess(np.abs(ours - matter_only_exact(self.z_hd, self.z_hel)).max(), 1e-5)

    def test_impossible_universe_gives_nan_without_warnings(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            rate = cosmo.E_flat_wcdm(np.array([0.0, 0.5, 2.0]), -0.5, -1.0)
            distance = cosmo.dL_tilde_flat_wcdm(self.z_hd, self.z_hel, -0.5, -1.0)
            magnitude = cosmo.m_model_flat_wcdm(self.z_hd, self.z_hel, -0.5, -1.0)
        self.assertEqual(rate[0], 1.0)
        self.assertTrue(np.isnan(rate[1:]).all())
        self.assertEqual(distance.shape, self.z_hd.shape)
        self.assertTrue(np.isnan(distance).all() and np.isnan(magnitude).all())

    def test_wcdm_matches_astropy(self):
        for Om, w in ((0.29, -0.9), (0.45, -1.4), (0.10, -0.4)):
            ours = cosmo.m_model_flat_wcdm(self.z_hd, self.z_hd, Om, w, 0.0)
            universe = FlatwCDM(H0=70.0, Om0=Om, w0=w)
            theirs = universe.luminosity_distance(self.z_hd).value * 70.0 / cosmo.C_KM_S
            self.assertLess(np.abs(ours - 5.0 * np.log10(theirs)).max(), 1e-4)
