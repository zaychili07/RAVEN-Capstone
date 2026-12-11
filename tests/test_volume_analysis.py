"""Meaningful checks of real volume arithmetic and safe input boundaries."""

from io import BytesIO
import gzip
import importlib.util
import json
import unittest

import numpy as np

from illustrations import fractional_pool_weights
from volume_analysis import analyze_volume, list_npz_keys, load_volume, slice_view, slice_preview


def npy_bytes(array):
    stream = BytesIO()
    np.save(stream, array)
    return stream.getvalue()


class VolumeAnalysisTests(unittest.TestCase):
    def test_analytic_volume_and_anisotropic_geometry(self):
        z, y, x = np.indices((5, 7, 9))
        array = (z + 2*y + 3*x).astype(np.float32)
        loaded = load_volume(npy_bytes(array), "volume.npy", spacing=(0.5, 1.25, 3.0))
        result = analyze_volume(loaded)
        self.assertEqual(result["shape"], [5, 7, 9])
        self.assertEqual(result["n_voxels"], 315)
        self.assertEqual(result["mean"], 20.0)
        self.assertAlmostEqual(result["std"]**2, 78.0, places=10)
        self.assertEqual(result["axis_support_lengths_mm"], [2.5, 8.75, 27.0])
        self.assertEqual(result["axis_center_spans_mm"], [2.0, 7.5, 24.0])
        self.assertEqual(result["voxel_volume_mm3"], 1.875)
        weights = [fractional_pool_weights(n) for n in array.shape]
        oracle = np.einsum("ai,bj,ck,ijk->abc", *weights, array)
        np.testing.assert_allclose(result["pooled_cube"], oracle, atol=1e-12)
        self.assertAlmostEqual(np.mean(result["pooled_cube"]), array.mean(), places=12)
        energy = result["haar_energy"]
        self.assertAlmostEqual(energy["total"], float(np.sum(oracle**2)), places=9)
        self.assertAlmostEqual(energy["global"] + energy["detail_total"], energy["total"], places=9)
        json.dumps(result, allow_nan=False)

    def test_unknown_spacing_and_zero_energy(self):
        result = analyze_volume(np.zeros((2, 3, 4), dtype=np.uint8))
        self.assertIsNone(result["spacing_mm"])
        self.assertIsNone(result["axis_support_lengths_mm"])
        self.assertEqual(result["coordinate_mode"], "index")
        self.assertEqual(result["haar_energy"]["total"], 0.0)
        self.assertIsNone(result["haar_energy"]["fraction_global"])
        self.assertEqual(result["finite_fraction"], 1.0)
        self.assertEqual(result["missing_fraction"], 0.0)

    def test_npz_explicit_selection_and_slice(self):
        stream = BytesIO()
        first = np.arange(24).reshape(2, 3, 4)
        np.savez_compressed(stream, first=first, second=first+100)
        data = stream.getvalue()
        self.assertEqual(list_npz_keys(data), ["first", "second"])
        with self.assertRaisesRegex(ValueError, "explicit"):
            load_volume(data, "volume.npz")
        loaded = load_volume(data, "volume.npz", npz_key="second")
        np.testing.assert_array_equal(loaded.array, first+100)
        np.testing.assert_array_equal(slice_view(loaded, 1, 2), (first+100)[:, 2, :])
        with self.assertRaises(ValueError):
            slice_view(loaded, 2, 4)

    def test_reject_nonfinite_non3d_object_and_invalid_spacing(self):
        arrays = [np.zeros((2, 2)), np.zeros((2, 2, 2, 1)),
                  np.full((2, 2, 2), np.nan), np.full((2, 2, 2), np.inf),
                  np.full((2, 2, 2), "not safe", dtype=object),
                  np.zeros((2, 2, 2), dtype=complex)]
        for array in arrays:
            with self.subTest(dtype=array.dtype, shape=array.shape), self.assertRaises(ValueError):
                load_volume(npy_bytes(array), "bad.npy")
        for spacing in [(1, 0, 1), (-1, 1, 1), (1, 1), (1, np.inf, 1)]:
            with self.subTest(spacing=spacing), self.assertRaises(ValueError):
                analyze_volume(np.zeros((2, 2, 2)), spacing=spacing)

    def test_limits_and_malformed_files(self):
        payload = npy_bytes(np.zeros((4, 5, 6), dtype=np.float64))
        with self.assertRaisesRegex(ValueError, "byte cap"):
            load_volume(payload, "large.npy", max_bytes=100)
        with self.assertRaisesRegex(ValueError, "voxel cap"):
            load_volume(payload, "large.npy", max_voxels=119)
        for payload, name in [(b"garbage", "bad.npy"), (b"garbage", "bad.npz"),
                              (payload[:30], "truncated.npy")]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                load_volume(payload, name)

    def test_slice_preview_bounds_and_original_index_strides(self):
        # Odd dimensions just above the cap expose ceiling/stride mistakes.
        array = np.arange(2 * 513 * 1025, dtype=np.int32).reshape(2, 513, 1025)
        cases = [
            (0, 1, (2, 3), array[1, ::2, ::3]),
            (1, 123, (1, 3), array[:, 123, ::3]),
            (2, 800, (1, 2), array[:, ::2, 800]),
        ]
        for axis, index, expected_strides, expected in cases:
            with self.subTest(axis=axis):
                preview, strides = slice_preview(array, axis, index)
                self.assertEqual(strides, expected_strides)
                self.assertTrue(all(n <= 512 for n in preview.shape))
                np.testing.assert_array_equal(preview, expected)
                self.assertTrue(np.shares_memory(preview, array))
        small = np.arange(24).reshape(2, 3, 4)
        preview, strides = slice_preview(small, 0, 1)
        self.assertEqual(strides, (1, 1))
        np.testing.assert_array_equal(preview, small[1])
        with self.assertRaisesRegex(ValueError, "positive integer"):
            slice_preview(small, 0, 1, max_per_axis=0)

    def test_float64_overflow_is_reported_not_exported(self):
        with self.assertRaises(ValueError):
            analyze_volume(np.full((4, 4, 4), 1e200))
        with self.assertRaisesRegex(ValueError, "geometry exceeds"):
            analyze_volume(np.zeros((2, 2, 2)), spacing=(1e308, 1, 1))

    @unittest.skipUnless(importlib.util.find_spec("nibabel"), "optional nibabel unavailable")
    def test_nifti_units_affine_gzip_and_4d_rejection(self):
        import nibabel as nib
        array = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        # Native coordinates are metres, including obliquity/shear.
        affine = np.array([[0.001, 0.0005, 0, 0.01], [0, 0.002, 0, 0.02],
                           [0, 0, 0.003, 0.03], [0, 0, 0, 1]])
        image = nib.Nifti1Image(array, affine)
        image.header.set_xyzt_units("meter")
        for filename, payload in [("example.nii", image.to_bytes()),
                                  ("example.nii.gz", gzip.compress(image.to_bytes()))]:
            loaded = load_volume(payload, filename)
            np.testing.assert_allclose(loaded.array, array)
            np.testing.assert_allclose(loaded.spacing_mm, [1, np.sqrt(4.25), 3], rtol=1e-6)
            report = analyze_volume(loaded)
            self.assertAlmostEqual(report["voxel_volume_mm3"], 6.0, places=5)
            self.assertEqual(report["coordinate_mode"], "mm")
            self.assertIsNotNone(report["world_bounds_mm"])
        unknown = nib.Nifti1Image(array, np.eye(4))
        unknown.header.set_xyzt_units("unknown")
        self.assertIsNone(load_volume(unknown.to_bytes(), "unknown.nii").spacing_mm)
        four_d = nib.Nifti1Image(np.zeros((2, 2, 2, 1), dtype=np.float32), np.eye(4))
        with self.assertRaisesRegex(ValueError, "exactly 3D"):
            load_volume(four_d.to_bytes(), "four_d.nii")


if __name__ == "__main__":
    unittest.main()
