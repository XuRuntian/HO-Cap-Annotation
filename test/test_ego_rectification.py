import unittest

import numpy as np

from hocap_annotation.ego_rectification import geometry, paired_indices, rectification_maps


class EgoRectificationTests(unittest.TestCase):
    def setUp(self):
        self.left = dict(camera_model="ds", distortion_model="none",
                         intrinsics=[-0.16, 0.63, 390., 400., 32., 24.],
                         resolution=[64, 48])
        transform = np.eye(4)
        transform[:3, 3] = [-0.1, 0.001, -0.002]
        self.cal = dict(cam0=self.left, cam1=dict(self.left, T_cn_cnm1=transform))

    def test_left_only(self):
        k, rotations, baseline = geometry({"cam0": self.left})
        self.assertEqual(k[0, 0], 536)
        self.assertEqual(baseline, 0)
        mx, my = rectification_maps(self.left, k, rotations[0])
        self.assertEqual(mx.shape, (48, 64))
        self.assertEqual((mx[24, 32], my[24, 32]), (32, 24))
        k[0, 0] = 100
        with self.assertRaisesRegex(ValueError, "bounds"):
            rectification_maps(self.left, k, rotations[0])

    def test_stereo_baseline(self):
        k, (left, right), baseline = geometry(self.cal, stereo=True)
        self.assertEqual(k[0, 0], 565)
        transform = self.cal["cam1"]["T_cn_cnm1"]
        np.testing.assert_allclose(right.T @ transform[:3, :3] @ left, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(right.T @ transform[:3, 3], [-baseline, 0, 0], atol=1e-12)

    def test_timestamp_selection(self):
        left = np.array([0., 0.03, 0.06])
        right = np.array([0.005, 0.028, 0.061])
        np.testing.assert_array_equal(paired_indices(left, right), [[1, 2], [1, 2]])
        for a, b in (([0.], [0.01]), ([0.], [0., 0.001]), ([0., 0.001], [0.])):
            with self.assertRaises(ValueError):
                paired_indices(np.array(a), np.array(b))
