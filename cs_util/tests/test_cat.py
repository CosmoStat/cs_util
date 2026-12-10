"""UNIT TESTS FOR CAT SUBPACKAGE.

This module contains unit tests for the cat subpackage.

"""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import healpy as hp
import numpy as np
from astropy.io import fits
from numpy import testing as npt

from unittest import TestCase

from cs_util import cat


class CatTestCase(TestCase):
    """Test case for the ``cat`` module."""

    def setUp(self):
        """Set test parameter values."""
        self._primary_header = {}
        self._keys = ["AUTHOR", "SOFTNAME", "SOFTVERS", "DATE"]

        self._keys_matrix = ["R_", "R_g", "R_S"]
        self._keys_c = ["c"]
        self._R = np.array([[0.5, 0.7], [-0.2, 1.2]])
        self._R_shear = np.array([[0.4, 0.6], [-0.1, 1.1]])
        self._R_select = np.array([[0.1, 0.2], [0.0, -0.15]])
        self._c = np.array([-0.001, 2.1e-5])

        self._bin_edges = np.array([0, 1, 1.3])
        self._bin_centers = np.array([0.5, 1.15])

    def tearDown(self):
        """Unset test parameter values."""
        self._primary_header = None
        self._keys_matrix = None
        self._keys_c = None
        self._R = None
        self._R_shear = None
        self._R_select = None
        self._c = None

        self._out_path = None

    def test_write_header_info_sp(self):
        """Test ``cs_util.cat.write_header_info_sp`` method."""
        primary_header = cat.write_header_info_sp(self._primary_header)
        for key in self._keys:
            self.assertTrue(key in primary_header, msg=key)

    def test_add_shear_bias_to_header(self):
        """Test ``cs_util.cat.add_shear_bias_to_header`` method."""
        primary_header = self._primary_header
        cat.add_shear_bias_to_header(
            primary_header, self._R, self._R_shear, self._R_select, self._c
        )

        for key_base in self._keys_matrix:
            if key_base == "R_":
                key = "R"
            else:
                key = key_base
            self.assertTrue(key in primary_header, msg=key)
            for idx in (1, 2):
                for jdx in (1, 2):
                    key = f"{key_base}{idx}{jdx}"
                    self.assertTrue(key in primary_header, msg=key)

            for idx in (1, 2):
                for jdx in (1, 2):
                    key = f"R_{idx}{jdx}"
                    npt.assert_equal(
                        self._R[idx - 1, jdx - 1],
                        primary_header[key][0],
                        f"Incorrect value for {key}",
                    )

    def test_bin_edges2centers(self):
        """Test ``cs_util.cat.bin_edges2centers`` method."""
        bin_centers = cat.bin_edges2centers(self._bin_edges)
        self.assertTrue(all(bin_centers == self._bin_centers))

    def test_read_hp_mask_ring_and_nested_native(self):
        """Test ``read_hp_mask`` on RING and NESTED FITS masks."""
        nside = 16
        npix = hp.nside2npix(nside)
        ring_in = np.zeros(npix, dtype=np.uint8)
        ring_in[[1, 7, 42, 100]] = 1
        nest_in = hp.reorder(ring_in, r2n=True).astype(np.uint8)

        with TemporaryDirectory() as tmpdir:
            ring_path = Path(tmpdir) / "mask_ring.fits"
            nest_path = Path(tmpdir) / "mask_nest.fits"
            hp.write_map(str(ring_path), ring_in, nest=False, dtype=np.uint8)
            hp.write_map(str(nest_path), nest_in, nest=True, dtype=np.uint8)

            # Native RING read preserves ordering and storage dtype
            m_ring, is_nest, out_nside = cat.read_hp_mask(ring_path)
            self.assertFalse(is_nest)
            self.assertEqual(out_nside, nside)
            self.assertEqual(m_ring.dtype, np.uint8)
            npt.assert_array_equal(m_ring, ring_in)

            # Native NESTED read preserves ordering and storage dtype
            m_nest, is_nest, out_nside = cat.read_hp_mask(str(nest_path))
            self.assertTrue(is_nest)
            self.assertEqual(out_nside, nside)
            self.assertEqual(m_nest.dtype, np.uint8)
            npt.assert_array_equal(m_nest, nest_in)

            # Explicit nest=False reorders NESTED mask into RING and respects dtype
            m_reordered, is_nest, out_nside = cat.read_hp_mask(
                nest_path, nest=False, dtype=np.float32
            )
            self.assertFalse(is_nest)
            self.assertEqual(out_nside, nside)
            self.assertEqual(m_reordered.dtype, np.float32)
            npt.assert_array_equal(m_reordered, ring_in.astype(np.float32))

            # Missing ORDERING header raises ValueError when nest=None
            bad_path = Path(tmpdir) / "mask_no_ordering.fits"
            with fits.open(ring_path) as hdus:
                del hdus[1].header["ORDERING"]
                hdus.writeto(bad_path)
            with self.assertRaises(ValueError):
                cat.read_hp_mask(bad_path)

    def test_mask_area_deg2(self):
        """Test ``mask_area_deg2`` on FITS paths, binary, and fractional masks."""
        nside = 16
        npix = hp.nside2npix(nside)
        pix_area = hp.nside2pixarea(nside, degrees=True)

        # Fractional float mask with UNSEEN, NaN, inf, and negative pixels
        frac = np.full(npix, hp.UNSEEN, dtype=np.float64)
        frac[0] = 0.25
        frac[1] = 0.75
        frac[2] = 1.0
        frac[3] = 0.0
        frac[4] = -0.5
        frac[5] = np.nan
        frac[6] = np.inf
        npt.assert_allclose(cat.mask_area_deg2(frac), 2.0 * pix_area, rtol=1e-12)

        # Boolean mask and all-zero / all-UNSEEN masks
        bool_mask = np.zeros(npix, dtype=bool)
        bool_mask[:5] = True
        npt.assert_allclose(cat.mask_area_deg2(bool_mask), 5.0 * pix_area, rtol=1e-12)
        self.assertEqual(cat.mask_area_deg2(np.zeros(npix, dtype=np.uint8)), 0.0)
        self.assertEqual(cat.mask_area_deg2(np.full(npix, hp.UNSEEN)), 0.0)

        # RING and NESTED FITS files produce identical area
        binary = np.zeros(npix, dtype=np.uint8)
        binary[:6] = 1
        with TemporaryDirectory() as tmpdir:
            ring_path = Path(tmpdir) / "ring.fits"
            nest_path = Path(tmpdir) / "nest.fits"
            hp.write_map(str(ring_path), binary, nest=False, dtype=np.uint8)
            hp.write_map(str(nest_path), binary, nest=True, dtype=np.uint8)
            npt.assert_allclose(cat.mask_area_deg2(ring_path), 6.0 * pix_area, rtol=1e-12)
            npt.assert_allclose(cat.mask_area_deg2(nest_path), 6.0 * pix_area, rtol=1e-12)

    def test_occupied_area_deg2(self):
        """Test ``occupied_area_deg2`` pixel deduplication, weights, and empty input."""
        nside = 64
        pix_area = hp.nside2pixarea(nside, degrees=True)
        # Pixel centers for three distinct pixels, with pixel 0 repeated twice
        ra_centers, dec_centers = hp.pix2ang(nside, [0, 0, 10, 25], lonlat=True)

        npt.assert_allclose(
            cat.occupied_area_deg2(ra_centers, dec_centers, nside=nside),
            3.0 * pix_area,
            rtol=1e-12,
        )
        # Exclude pixel 25 via zero weight and pixel 10 via negative weight
        weights = np.array([1.0, 2.0, -0.1, 0.0])
        npt.assert_allclose(
            cat.occupied_area_deg2(
                ra_centers, dec_centers, nside=nside, weights=weights
            ),
            1.0 * pix_area,
            rtol=1e-12,
        )
        self.assertEqual(cat.occupied_area_deg2([], [], nside=nside), 0.0)
        self.assertEqual(
            cat.occupied_area_deg2(
                ra_centers, dec_centers, nside=nside, weights=np.zeros(4)
            ),
            0.0,
        )
