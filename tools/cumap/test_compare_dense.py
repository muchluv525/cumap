# SPDX-License-Identifier: BSD-3-Clause
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from compare_dense import MAPS, check_fusion, check_map, prepare


class DenseComparison(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "dense"
        self.work = self.root / "copy"
        for name in ("images/cam0", "sparse", "stereo/depth_maps"):
            (self.source / name).mkdir(parents=True)
        (self.source / "images/cam0/a.jpg").touch()
        (self.source / "stereo/fusion.cfg").write_text("cam0/a.jpg\n")
        self.config = self.source / "stereo/patch-match.cfg"

    def test_copies_inputs_but_never_reuses_existing_maps(self):
        self.config.write_text("# Views\n\ncam0/a.jpg\n__auto__, 20\n")
        (self.source / "stereo/depth_maps/stale.bin").touch()
        self.assertEqual(prepare(self.source, self.work), {"cam0/a.jpg"})
        for name in MAPS:
            self.assertTrue((self.work / "stereo" / name / "cam0").is_dir())
        self.assertEqual(list((self.work / "stereo").rglob("*.bin")), [])
        with self.assertRaises(FileExistsError):
            prepare(self.source, self.work)

    def test_rejects_invalid_reference_paths_and_missing_source_lines(self):
        for i, config in enumerate((
            "../a.jpg\n__all__\n",
            "C:/a.jpg\n__all__\n",
            "/a.jpg\n__all__\n",
            "cam0/a.jpg\n",
        )):
            with self.subTest(config=config):
                self.config.write_text(config)
                with self.assertRaises(ValueError):
                    prepare(self.source, self.root / str(i))

    def test_rejects_truncated_maps_and_wrong_channel_count(self):
        path = self.root / "normal.bin"
        path.write_bytes(b"2&1&3&" + bytes(24))
        check_map(path, 3)
        with self.assertRaises(ValueError):
            check_map(path, 1)
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            check_map(path, 3)

    def test_fusion_requires_points_and_matching_visibility_count(self):
        for points, visible in ((0, 0), (2, 1), (2, 2)):
            with self.subTest(points=points, visible=visible):
                (self.root / "fused.ply").write_text(
                    f"ply\nelement vertex {points}\nend_header\n"
                )
                (self.root / "fused.ply.vis").write_bytes(
                    visible.to_bytes(8, "little")
                )
                if points and points == visible:
                    check_fusion(self.root)
                else:
                    with self.assertRaises(ValueError):
                        check_fusion(self.root)
