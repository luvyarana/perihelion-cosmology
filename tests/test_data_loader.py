"""Checks on the official data. Run from the project folder:

.venv/bin/python -m unittest discover tests
"""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

import data_loader as dl


class OfficialData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = dl.verify_raw_files()
        cls.df = dl.load_catalogue()
        cls.cov = dl.load_covariance()
        cls.flow = dl.select_hubble_flow(cls.df, cls.cov)

    def test_files_have_official_sizes(self):
        self.assertEqual(self.files, dl.EXPECTED_BYTES)

    def test_catalogue_has_1701_rows_and_47_columns(self):
        self.assertEqual(self.df.shape, (1701, 47))
        dl.validate_catalogue(self.df)

    def test_covariance_header_and_count(self):
        with open(dl.COVARIANCE_PATH) as file:
            self.assertEqual(int(file.readline()), 1701)
            self.assertEqual(sum(len(line.split()) for line in file), 2_893_401)

    def test_covariance_is_1701_by_1701(self):
        self.assertEqual(self.cov.shape, (1701, 1701))
        dl.validate_covariance(self.cov)

    def test_cut_keeps_exactly_1590_rows(self):
        self.assertEqual(self.flow.mask.dtype, bool)
        self.assertEqual(self.flow.mask.shape, (1701,))
        self.assertEqual(self.flow.mask.sum(), 1590)
        self.assertGreater(self.flow.z_hd.min(), 0.01)
        self.assertLessEqual(self.df["zHD"][~self.flow.mask].max(), 0.01)
        dl.validate_selection(self.cov, self.flow)

    def test_original_row_order_is_kept(self):
        expected = [i for i, z in enumerate(self.df["zHD"]) if z > 0.01]
        self.assertEqual(list(self.flow.table.index), expected)

    def test_calibrators_and_repeats_are_kept(self):
        above = self.df["zHD"] > 0.01
        self.assertEqual(self.flow.table["IS_CALIBRATOR"].sum(), 10)
        self.assertEqual(self.flow.table["CID"].duplicated().sum(),
                         self.df.loc[above, "CID"].duplicated().sum())
        self.assertGreater(self.flow.table["CID"].duplicated().sum(), 0)

    def test_covariance_entries_belong_to_the_kept_rows(self):
        kept = np.flatnonzero(self.flow.mask)
        for i, j in [(0, 0), (0, 1589), (700, 3), (1589, 1588)]:
            self.assertEqual(self.flow.cov[i, j], self.cov[kept[i], kept[j]])

    def test_loading_does_not_change_the_files(self):
        self.assertEqual(dl.verify_raw_files(), self.files)


class BadDataIsRejected(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = dl.load_catalogue()
        cls.cov = dl.load_covariance()

    def test_missing_row(self):
        with self.assertRaises(dl.DataValidationError):
            dl.validate_catalogue(self.df.iloc[:-1])

    def test_missing_value(self):
        broken = self.df.copy()
        broken.loc[5, "m_b_corr"] = np.nan
        with self.assertRaises(dl.DataValidationError):
            dl.validate_catalogue(broken)

    def test_calibrators_removed_separately(self):
        flow = dl.select_hubble_flow(self.df, self.cov)
        without = flow.mask & (self.df["IS_CALIBRATOR"] == 0).to_numpy()
        self.assertEqual(without.sum(), 1580)
        with self.assertRaises(dl.DataValidationError):
            dl.validate_selection(self.cov, replace(flow, mask=without))

    def test_rows_reordered_against_the_covariance(self):
        shuffled = self.df.sort_values("m_b_corr").reset_index(drop=True)
        flow = dl.select_hubble_flow(shuffled, self.cov)
        with self.assertRaises(dl.DataValidationError):
            dl.validate_selection(self.cov, flow)

    def test_changed_file(self):
        with tempfile.TemporaryDirectory() as folder:
            copy = Path(folder) / dl.CATALOGUE_PATH.name
            original = dl.CATALOGUE_PATH.read_bytes()
            copy.write_bytes(original[:-2] + b"9" + original[-1:])  # same size, one digit changed
            with mock.patch.object(dl, "CATALOGUE_PATH", copy):
                with self.assertRaisesRegex(dl.DataValidationError, "has changed since download"):
                    dl.load_hubble_flow()

    def test_sorted_catalogue(self):
        # Sorted by redshift again, but rows that share a redshift come out the other way round.
        resorted = self.df.iloc[::-1].sort_values("zHD", kind="stable")
        with mock.patch.object(dl, "load_catalogue", return_value=resorted):
            with self.assertRaisesRegex(dl.DataValidationError, "Row order changed"):
                dl.load_hubble_flow()

    def test_lopsided_covariance(self):
        broken = self.cov.copy()
        broken[0, 1] += 0.01
        with self.assertRaises(dl.DataValidationError):
            dl.validate_covariance(broken)

    def test_truncated_covariance_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "short.cov"
            path.write_text("3\n" + "1.0\n" * 8)
            with self.assertRaises(dl.DataValidationError):
                dl.load_covariance(path)
