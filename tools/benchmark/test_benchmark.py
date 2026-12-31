# SPDX-License-Identifier: BSD-3-Clause
"""Unit tests for the cuMAP v1.1 benchmark & quality evaluation suite."""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from quality import (  # noqa: E402
    compute_pose_metrics,
    discover_submodels,
    fit_proper_sim3,
    parse_comparer_errors_csv,
    parse_model_analyzer_log,
)
from report import evaluate_dataset_suite, geomean  # noqa: E402


def _make_indep(names, centers, rots, obs_count=100, rmse_px=0.5, p95_px=1.0):
    return {
        "registered_names": list(names),
        "observations": obs_count,
        "valid_observations": obs_count,
        "points": 20,
        "mean_track_length": obs_count / 20.0,
        "rmse_px": rmse_px,
        "p95_px": p95_px,
        "_centers": {n: np.array(c, dtype=np.float64) for n, c in zip(names, centers)},
        "_rots": {n: np.array(r, dtype=np.float64) for n, r in zip(names, rots)},
        "_obs_by_name": {n: {0: (10.0, 20.0)} for n in names},
    }


def _rot_z(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])


class BenchmarkUnitTests(unittest.TestCase):
    def test_parse_model_analyzer_log_exact_labels(self):
        sample = """
I20261230 12:00:00.001 123 model.cc:411] Rigs: 1
I20261230 12:00:00.001 123 model.cc:412] Cameras: 2
I20261230 12:00:00.001 123 model.cc:413] Frames: 10
I20261230 12:00:00.001 123 model.cc:414] Registered frames: 8
I20261230 12:00:00.001 123 model.cc:416] Images: 10
I20261230 12:00:00.001 123 model.cc:417] Registered images: 8
I20261230 12:00:00.001 123 model.cc:419] Points: 500
I20261230 12:00:00.001 123 model.cc:420] Observations: 2000
I20261230 12:00:00.001 123 model.cc:422] Mean track length: 4.000000
I20261230 12:00:00.001 123 model.cc:424] Mean observations per image: 250.000000
I20261230 12:00:00.001 123 model.cc:427] Mean reprojection error: 0.723456px
"""
        p = parse_model_analyzer_log(sample)
        self.assertEqual(p["images"], 10)
        self.assertEqual(p["registered_images"], 8)
        self.assertEqual(p["points"], 500)
        self.assertEqual(p["observations"], 2000)
        self.assertAlmostEqual(p["official_mean_reproj_px"], 0.723456)

    def test_parse_comparer_csv_ignores_comments(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "errors.csv"
            p.write_text("# rot_deg, proj_center\n0.1, 0.01\n0.2, 0.02\n", encoding="utf-8")
            rows = parse_comparer_errors_csv(p)
            self.assertEqual(len(rows), 2)
            self.assertAlmostEqual(rows[1][0], 0.2)

    def test_sim3_known_transform_and_zero_self(self):
        ref_pts = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3]], dtype=np.float64)
        R_true = _rot_z(35.0)
        t_true = np.array([2.0, -1.0, 0.5])
        s_true = 2.5
        cand_pts = ((ref_pts - t_true) / s_true) @ R_true
        s, R, t = fit_proper_sim3(ref_pts, cand_pts)
        self.assertAlmostEqual(s, s_true, places=6)
        self.assertGreater(np.linalg.det(R), 0.9999)
        aligned = (cand_pts @ R.T) * s + t
        self.assertLess(np.linalg.norm(aligned - ref_pts), 1e-6)

        names = ["a", "b", "c", "d"]
        rots = [np.eye(3), _rot_z(10), _rot_z(20), _rot_z(30)]
        r_ind = _make_indep(names, ref_pts, rots)
        same = compute_pose_metrics(r_ind, r_ind, check_common_obs=True)
        self.assertEqual(same["status"], "PASS")
        self.assertAlmostEqual(same["center_rmse_over_radius"], 0.0, places=9)
        self.assertAlmostEqual(same["rot_p95_deg"], 0.0, places=6)

        # Drop one image -> retention = 0.75
        c_drop = _make_indep(names[:3], ref_pts[:3], rots[:3])
        dropped = compute_pose_metrics(r_ind, c_drop)
        self.assertAlmostEqual(dropped["retention_ratio"], 0.75)
        self.assertEqual(dropped["missing_images"], ["d"])

    def test_empty_model_discovery(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(discover_submodels(Path(td)), [])

    def test_geomean_and_zero_cunls_hit_threshold(self):
        self.assertAlmostEqual(geomean([1.0, 4.0]), 2.0, places=6)
        thr = {
            "t1": {"rmse_abs_px": 0.01, "rmse_rel": 0.02},
            "reconstruction": {
                "min_reg_ratio_vs_u": 0.99,
                "min_obs_ratio_vs_u": 0.98,
                "min_ref_retention_median": 0.99,
                "rmse_abs_px": 0.02,
                "rmse_rel": 0.03,
                "p95_abs_px": 0.05,
                "p95_rel": 0.05,
                "point_drop_investigate_ratio": 0.05,
                "track_len_drop_investigate_ratio": 0.02,
            },
            "pose_review": {"center_rmse_over_radius_max": 0.005, "rotation_p95_deg_max": 0.5},
            "speed": {"t3_per_dataset_max_ratio": 1.05},
        }
        def rec(wall, accel=0):
            return {
                "status": "OK",
                "wall_seconds": wall,
                "peak_vram_mib": 1000.0,
                "gate_a": {"primary": {"independent": {"registered_images": 100, "observations": 1000, "points": 200, "mean_track_length": 5.0, "rmse_px": 0.7, "p95_px": 1.3}}},
                "reports": {"mapper": {"stages": [{"stage": "ba_global", "calls": 5, "accelerated_calls": accel, "failures": 0, "fallback_count": 0}]}},
            }
        # Zero cuNLS hits must FAIL
        ev_zero = evaluate_dataset_suite("t3", "ds", [rec(10.0)], [rec(5.0, accel=0)], [], thr)
        self.assertEqual(ev_zero["verdict"], "FAIL")
        # Valid cuNLS hits pass
        ev_ok = evaluate_dataset_suite("t3", "ds", [rec(10.0)], [rec(5.0, accel=5)], [], thr)
        self.assertEqual(ev_ok["verdict"], "PASS")
        # Slowdown > 1.05x must FAIL
        ev_slow = evaluate_dataset_suite("t3", "ds", [rec(10.0)], [rec(11.0, accel=5)], [], thr)
        self.assertEqual(ev_slow["verdict"], "FAIL")


if __name__ == "__main__":
    unittest.main()
