# SPDX-License-Identifier: BSD-3-Clause
import unittest

import numpy as np

from compare_poses import compare


class PoseComparison(unittest.TestCase):
    def test_frame_change_and_rotation_error(self):
        q = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        centers = np.vstack((np.eye(3), [0, 0, 0]))
        a = {str(i): (c, np.eye(3)) for i, c in enumerate(centers)}
        b = {str(i): (3 * (q @ c) + 4, q.T) for i, c in enumerate(centers)}
        same = compare(a, b)
        self.assertAlmostEqual(same["scale_candidate_to_reference"], 1 / 3)
        self.assertLess(same["center_sim3_rmse_over_rms_radius"], 1e-12)
        self.assertEqual(same["relative_rotation_rms_deg"], 0)
        b["0"] = (b["0"][0], np.eye(3))
        perturbed = compare(a, b)
        self.assertAlmostEqual(perturbed["relative_rotation_max_deg"], 90)
        self.assertAlmostEqual(
            perturbed["relative_rotation_rms_deg"], 90 / np.sqrt(2)
        )

    def test_underdetermined(self):
        with self.assertRaises(ValueError):
            compare({}, {})
        poses = {
            str(i): (np.array([i, 0, 0]), np.eye(3)) for i in range(3)
        }
        with self.assertRaises(ValueError):
            compare(poses, poses)


if __name__ == "__main__":
    unittest.main()
