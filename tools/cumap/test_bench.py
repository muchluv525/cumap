# SPDX-License-Identifier: BSD-3-Clause
"""Unit tests for the benchmark, without running COLMAP or needing a GPU."""

import json
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from bench import (
    aggregate,
    build_settings,
    commands,
    copy_inputs,
    invoke,
    record_components,
    run,
)
from compare import quality, summarize, summary
from fixtures import dump, index, synthetic
from metrics import common, evaluate, project, rotation, trajectory_rmse


def write_model(path, image_id=7, bad_track=False):
    # One point projects to (101, 54) and (99, 54), with errors 0 and 5 px.
    def pack(fmt, *args):
        return struct.pack("<" + fmt, *args)

    (path / "cameras.bin").write_bytes(
        pack("QIiQQ4d", 1, 25, 1, 200, 100, 10, 20, 100, 50)
    )
    images = bytearray(pack("Q", 2))
    for i in range(2):
        images.extend(pack("I7dI", image_id + i, 1, 0, 0, 0, -2 * i, 0, 0, 25))
        images.extend(f"{i}.png\x00".encode())
        images.extend(pack("QddQ", 1, 101 + i, 54 + 4 * i, 2**50))
    (path / "images.bin").write_bytes(images)
    (path / "points3D.bin").write_bytes(
        pack(
            "QQ3d3BdQ4I",
            1,
            2**50,
            1,
            2,
            10,
            0,
            0,
            0,
            -1,
            2,
            image_id,
            0,
            image_id + 1,
            int(bad_track),
        )
    )


class BenchTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()

    def test_fixtures(self):
        a, b = self.root / "a", self.root / "b"
        synthetic(a, 42, rig=True)
        synthetic(b, 42, rig=True)
        data = index("a", a, 42)
        self.assertEqual(
            data["dataset_hash"], index("b", b, 42)["dataset_hash"]
        )
        self.assertEqual(data["pipelines"], ["ba"])
        keys = data["files"]["model"]
        copy_inputs(a, self.root / "copy", keys)
        (a / "sparse" / "images.txt").write_text("mismatch")
        with self.assertRaisesRegex(ValueError, "fixture changed"):
            copy_inputs(a, self.root / "wrong", keys)

    def test_projection(self):
        x = np.array([[1.0, 2, 10]])
        np.testing.assert_allclose(
            project(2, [100, 20, 10, 0.1], x), [[30.05, 30.1]]
        )
        np.testing.assert_allclose(
            project(4, [100, 200, 20, 10, 0.1, 0.2, 0.3, 0.4], x),
            [[34.055, 61.22]],
        )
        np.testing.assert_allclose(
            rotation([2**-0.5, 0, 2**-0.5, 0]) @ [0, 0, 1],
            [1, 0, 0],
            atol=1e-12,
        )
        with self.assertRaises(ValueError):
            project(0, [10, 20, 10], -x)

    def test_ceres_no_cuda(self):
        prefix = self.root / "vcpkg"
        header = prefix / "include" / "ceres" / "internal" / "config.h"
        header.parent.mkdir(parents=True)
        (self.root / "CMakeCache.txt").write_text(
            f"Ceres_DIR:PATH={prefix}/share/ceres\nCUDA_ENABLED:BOOL=ON\n",
            encoding="utf-8",
        )
        exe = self.root / "bin" / "colmap"
        header.write_text("// #define CERES_NO_CUDA\n", encoding="ascii")
        self.assertFalse(build_settings(exe)["CERES_NO_CUDA"])
        header.write_text("#define CERES_NO_CUDA\n", encoding="ascii")
        meta = {"build": "with CUDA", "cmake": build_settings(exe)}
        case = {
            "name": "input",
            "root": "missing",
            "seed": 42,
            "files": {"model": {"camera.bin": "absent"}},
        }
        args = SimpleNamespace(
            stages=None, data=self.root, fixed_intrinsics=False
        )
        for method in ("gpu", "ceres_gpu"):
            target = self.root / method
            status = run(args, case, "ba", method, 0, "cold", target, meta)
            self.assertEqual(status, "SKIP")
            row = json.loads(
                (target / "result.json").read_text(encoding="utf-8")
            )
            self.assertFalse(row["commands"])
            self.assertIsNone(row["wall_ms"])
            self.assertIsNone(row["actual_backend"])

    def test_sim3(self):
        a = np.eye(3)
        b = a @ rotation([0.5, 0.5, 0.5, 0.5]) * 4 + np.array([2, 1, 3])
        self.assertLess(
            trajectory_rmse(dict(enumerate(a)), dict(enumerate(b))), 1e-12
        )

    def test_binary_tracks_and_common(self):
        one, two = self.root / "a.npz", self.root / "b.npz"
        write_model(self.root)
        a = evaluate(self.root, one)
        self.assertAlmostEqual(a["rmse_px"], (25 / 2) ** 0.5)
        self.assertAlmostEqual(a["p95_px"], 4.75)
        write_model(self.root, 700)
        b = evaluate(self.root, two)
        self.assertEqual(common(a, b, one, two)["common_observations"], 2)
        write_model(self.root, bad_track=True)
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            evaluate(self.root, one)

    def test_commands(self):
        args = SimpleNamespace(
            fixed_intrinsics=True,
            num_threads=8,
            device=None,
            frontend="default",
            options={},
            cumap_options={},
        )
        spec = {
            "requested_backend": "strict",
            "pipeline": "photos_mapper",
            "executable": "/test/cumap",
            "stage": ["two_view", "ba_local"],
        }
        cmds = list(commands(args, {"seed": 42}, self.root, self.root, spec))
        self.assertEqual(
            [c[1] for c in cmds],
            ["feature_extractor", "exhaustive_matcher", "mapper"],
        )
        self.assertIn("two_view", cmds[1])
        self.assertNotIn("two_view", cmds[2])
        self.assertIn("ba_local", cmds[2])
        self.assertIn("--Mapper.ba_refine_extra_params", cmds[2])
        self.assertNotIn("--CuMap.report", cmds[0])

    def test_strict(self):
        cmd = {"argv": ["cumap", "mapper", "--CuMap.report", "mapper.json"]}
        spec = {
            "requested_backend": "strict",
            "stage": ["ba_global"],
            "commands": [cmd],
            "exit_status": 0,
        }
        (self.root / "mapper.log").touch()
        stage = dict(
            calls=2,
            stage="ba_global",
            actual_backend="CUNLS",
            selected=True,
            accelerated_calls=2,
            valid_problems=2,
            fallback_count=0,
            failures=0,
        )
        payload = dict(mode="strict", exit_status=0, stages=[stage])
        target = self.root / "mapper.json"
        dump(target, payload)
        aggregate(self.root, spec)
        self.assertEqual(spec["calls"], 2)
        for k in (
            "selected",
            "actual_backend",
            "accelerated_calls",
            "valid_problems",
            "failures",
            "fallback_count",
        ):
            invalid = stage.copy()
            invalid.pop(k)
            dump(target, dict(payload, stages=[invalid]))
            with self.assertRaisesRegex(ValueError, "strict"):
                aggregate(self.root, spec)
        for problem in (
            dict(mode="auto"),
            dict(exit_status=1),
            dict(stages=[stage, stage]),
            dict(stages=[dict(stage, actual_backend="CERES")]),
            dict(stages=[dict(stage, calls=0, accelerated_calls=0)]),
            dict(stages=[dict(stage, accelerated_calls=1)]),
        ):
            dump(target, dict(payload, **problem))
            with self.assertRaisesRegex(ValueError, "strict"):
                aggregate(self.root, spec)

    def test_timeout(self):
        with patch(
            "bench.subprocess.run",
            side_effect=subprocess.TimeoutExpired("x", 5),
        ):
            item = invoke(["x"], self.root / "output.log", 5)
        self.assertTrue(item["timed_out"])
        self.assertEqual(item["exit_status"], 124)
        self.assertGreaterEqual(item["wall_ms"], 0)

    def test_secondary_component(self):
        write_model(self.root)
        first = dict(
            evaluate(self.root, self.root / "a.npz"),
            model="0",
            obs_file="a.npz",
        )
        second = dict(
            first,
            registered_names={"7": "0.png", "9": "2.png"},
            registered_ids=[7, 9],
            model="1",
            obs_file="b.npz",
        )
        base = dict(pipeline="db_mapper", dataset_hash="x", device={})
        row = base.copy()
        np.savez(
            self.root / "b.npz",
            key=np.array([7 << 32, 9 << 32], dtype=np.uint64),
        )
        record_components(base, [first, second], self.root)
        record_components(row, [first], self.root)
        self.assertEqual(base["component_observations_sum"], 4)
        self.assertEqual(base["unique_observations"], 3)
        legacy = dict(base)
        legacy.pop("unique_observations")
        self.assertFalse(
            quality(base, legacy, self.root, self.root)["quality_pass"]
        )
        self.assertEqual(base["duplicate_registrations"], 1)
        self.assertEqual(len(base["all_registered_names"]), 3)
        result = quality(base, row, self.root, self.root)
        self.assertEqual(result["registration_ratio"], 1)
        self.assertAlmostEqual(result["component_observation_ratio"], 2 / 3)
        self.assertEqual(result["all_missing_images"], ["2.png"])
        self.assertFalse(result["quality_pass"])
        self.assertTrue(
            quality(base, base, self.root, self.root)["quality_pass"]
        )

    def test_quality_and_reports(self):
        write_model(self.root)
        row = evaluate(self.root, self.root / "a.npz")
        row.update(
            dataset="fixture",
            device={},
            pipeline="ba",
            dataset_hash="a",
            fixed_intrinsics=True,
            status="OK",
            calls=None,
            commands=[],
            wall_ms=123.0,
        )
        bad = dict(row, rmse_px=row["rmse_px"] * 1.1)
        self.assertFalse(
            quality(row, bad, self.root, self.root)["quality_pass"]
        )
        self.assertIsNone(summary([row] * 4)["median_s"])
        files = []
        for i in range(5):
            for method in ("baseline", "auto"):
                path = self.root / "fixture" / "ba" / method / str(i)
                path.mkdir(parents=True)
                files.append(path / "result.json")
                dump(
                    files[-1],
                    dict(
                        row,
                        trial=i,
                        requested_backend=method,
                        start="cold" if not i else "warm",
                    ),
                )
        summarize(files, self.root / "report.md")
        data = json.loads(
            (self.root / "summary.json").read_text(encoding="utf-8")
        )
        self.assertEqual(data[-1]["quality_pass"], 5)
        self.assertEqual(data[-1]["speedup"], 1.0)
        self.assertEqual(data[-1]["cold_seconds"], "0.1230")
        with self.assertRaisesRegex(ValueError, "duplicate trial"):
            summarize(files + files[:1], self.root / "duplicates.md")
        extra = self.root / "fixture" / "ba" / "baseline" / "5" / "result.json"
        extra.parent.mkdir()
        dump(
            extra,
            dict(row, trial=5, requested_backend="baseline", start="warm"),
        )
        partial = self.root / "partial"
        summarize(files + [extra], partial / "report.md")
        stats = json.loads(
            (partial / "summary.json").read_text(encoding="utf-8")
        )
        self.assertFalse(stats[-1]["complete_pairs"])
        self.assertIsNone(stats[-1]["speedup"])


if __name__ == "__main__":
    unittest.main()
