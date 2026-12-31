# SPDX-License-Identifier: BSD-3-Clause
"""Unit tests for fixed-pair mask comparisons. No image reconstruction."""

import sqlite3
import struct
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from geometry_regression import BASE, NEGATIVE, compare


class GeometryRegressionTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.raw = self.root / "inputs.db"
        self.a = self.root / "cpu.db"
        self.b = self.root / "cuda.db"
        for db in (self.raw, self.a, self.b):
            self.create(db)

    @staticmethod
    def create(path):
        with closing(sqlite3.connect(path)) as db:
            db.executescript(
                "CREATE TABLE images(image_id INTEGER, name TEXT);"
                "CREATE TABLE matches(pair_id INTEGER, rows INTEGER, "
                "cols INTEGER, data BLOB);"
                "CREATE TABLE two_view_geometries(pair_id INTEGER, "
                "rows INTEGER,cols INTEGER,data BLOB,config INTEGER);"
            )
            db.executemany(
                "INSERT INTO images VALUES(?,?)",
                [(1, "left.jpg"), (3, "right.jpg"), (8, NEGATIVE)],
            )
            raw = b"".join(struct.pack("<II", i, 100 - i) for i in range(20))
            db.executemany(
                "INSERT INTO matches VALUES(?,?,2,?)",
                [(BASE + 3, 20, raw), (BASE + 8, 0, None)],
            )
            db.execute(
                "INSERT INTO two_view_geometries VALUES(?,2,2,?,2)",
                (BASE + 3, raw[:16]),
            )
            db.commit()

    def test_reordered_inliers_and_empty_control(self):
        with closing(sqlite3.connect(self.b)) as db:
            db.execute(
                "UPDATE two_view_geometries SET data=?",
                (struct.pack("<IIII", 1, 99, 0, 100),),
            )
            db.commit()
        r = compare(self.raw, self.a, self.b)
        self.assertTrue(r["match"])
        self.assertEqual(r["micro_iou"], 1)
        self.assertIsNone(r["details"][1]["iou"])
        self.assertTrue(r["details"][1]["control"])

    def test_changed_mask_and_classification(self):
        with closing(sqlite3.connect(self.b)) as db:
            db.execute(
                "UPDATE two_view_geometries SET data=?,config=3",
                (struct.pack("<IIII", 1, 99, 2, 98),),
            )
            db.commit()
        r = compare(self.raw, self.a, self.b)
        self.assertFalse(r["match"])
        self.assertEqual(r["mask_changes"], 1)
        self.assertEqual(r["classification_changes"], 1)
        self.assertAlmostEqual(r["micro_iou"], 1 / 3)

    def test_zero_coverage(self):
        for path in (self.a, self.b):
            with closing(sqlite3.connect(path)) as db:
                db.execute("DELETE FROM two_view_geometries")
                db.commit()
        result = compare(self.raw, self.a, self.b)
        self.assertFalse(result["match"])
        self.assertIsNone(result["micro_iou"])

    def test_unknown_observation(self):
        with closing(sqlite3.connect(self.b)) as db:
            db.execute(
                "UPDATE two_view_geometries SET rows=1,data=?",
                (struct.pack("<II", 7000, 9000),),
            )
            db.commit()
        with self.assertRaisesRegex(ValueError, "Inlier indices"):
            compare(self.raw, self.a, self.b)


if __name__ == "__main__":
    unittest.main()
