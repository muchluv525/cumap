# SPDX-License-Identifier: BSD-3-Clause
"""Prepare the official South Building sequence and check fixed-match RANSAC."""

import argparse
import itertools
import json
import shutil
import sqlite3
import struct
import subprocess
import time
from contextlib import closing
from pathlib import Path

from fixtures import dump, file_hash, index

BASE = 2**31 - 1
SOURCE = "https://colmap.github.io/datasets.html"
OFFICIAL_DB = "702074ab5da8cfc7e7a53a1e3e4a49a0e3d18b88094d8b94b5ca972f2e08665a"
NAMES = [f"P118{i:04}.JPG" for i in range(141, 153)]
NEGATIVE = "P1180190.JPG"


def readonly(path):
    return closing(
        sqlite3.connect(path.resolve(strict=True).as_uri() + "?mode=ro&immutable=1", uri=True)
    )


def subset(original, dest, names, clear_geometry):
    """Keep original IDs and observations; filter only a new private copy."""
    with readonly(original) as src, closing(sqlite3.connect(dest)) as db:
        src.backup(db)
        ids = [i for i, n in db.execute("SELECT image_id,name FROM images") if n in names]
        if len(ids) != len(names):
            raise ValueError("Missing source images")
        pairs = [i * BASE + j for i, j in itertools.combinations(sorted(ids), 2)]
        db.execute("PRAGMA foreign_keys=ON")
        marks = ",".join("?" for _ in ids)
        db.execute(f"DELETE FROM images WHERE image_id NOT IN ({marks})", ids)
        for table in ("matches", "inlier_matches"):
            marks = ",".join("?" for _ in pairs)
            db.execute(f"DELETE FROM {table} WHERE pair_id NOT IN ({marks})", pairs)
        if clear_geometry:
            db.execute("DELETE FROM inlier_matches")
        db.commit()
        db.execute("VACUUM")
        if db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
            raise ValueError("Corrupt sequence database")
        if db.execute("PRAGMA foreign_key_check").fetchall():
            raise ValueError("Dangling image IDs")
        if db.execute("SELECT COUNT(*) FROM matches").fetchone()[0] != len(pairs):
            raise ValueError("Incomplete pair list")


def prepare(source, out):
    db = source / "database.db"
    if file_hash(db) != OFFICIAL_DB:
        raise ValueError("Expected the original South Building database")
    out.mkdir(parents=True, exist_ok=False)
    root = out / "south-sequence"
    images = root / "images"
    images.mkdir(parents=True)
    for name in NAMES:
        shutil.copyfile(source / "images" / name, images / name)
    subset(db, root / "database.db", NAMES, False)
    meta = {
        "source": SOURCE,
        "license": "No data license stated on download page. Local evaluation only.",
        "original_database_sha256": OFFICIAL_DB,
        "selection": "12 consecutive original images. Fixed DB keeps original IDs.",
    }
    item = index(root.name, root, 42, meta)
    item["root"] = root.name
    dump(out / "manifest.json", {root.name: item})
    # Verification needs features and match indices only, no decoded images.
    path = out / "unverified.db"
    subset(db, path, NAMES + [NEGATIVE], True)
    with readonly(db) as src, readonly(path) as snapshot:
        ids = dict(snapshot.execute("SELECT image_id,name FROM images"))
        pairs = []
        for pair, count, blob in snapshot.execute("SELECT pair_id,rows,data FROM matches ORDER BY pair_id"):
            i, j = divmod(pair, BASE)
            n, old, inliers = src.execute(
                "SELECT m.rows,m.data,v.rows FROM matches m JOIN inlier_matches v USING(pair_id) WHERE pair_id=?",
                (pair,),
            ).fetchone()
            if n != count or old != blob:
                raise ValueError("Raw correspondence data changed")
            pairs.append(
                {"pair_id": pair, "images": [ids[i], ids[j]], "matches": count, "published_inliers": inliers}
            )
    negatives = [p for p in pairs if NEGATIVE in p["images"]]
    if len(negatives) != 12 or any(p["published_inliers"] for p in negatives):
        raise ValueError("Unexpected official control pairs")
    dump(out / "pairs.json", {**meta, "sha256": file_hash(path), "pairs": pairs})
    print(root.name, item["dataset_hash"], "pairs", len(pairs), "negative controls", len(negatives))


def observations(rows, cols, blob):
    if rows == 0 and not blob:
        return []
    if cols != 2 or len(blob or b"") != 8 * rows:
        raise ValueError("Malformed COLMAP match array")
    result = list(struct.iter_unpack("<II", blob))
    if len(set(result)) != rows:
        raise ValueError("Duplicate match prevents unambiguous mask mapping")
    return result


def read_pairs(path, geometry):
    with readonly(path) as db:
        ids = dict(db.execute("SELECT image_id,name FROM images"))
        raw = {
            pair: observations(n, c, data)
            for pair, n, c, data in db.execute("SELECT pair_id,rows,cols,data FROM matches")
        }
        if not geometry:
            return ids, raw
        masks = {}
        for pair, n, c, data, config in db.execute(
            "SELECT pair_id,rows,cols,data,config FROM two_view_geometries"
        ):
            keep = set(observations(n, c, data))
            if pair not in raw or not keep.issubset(raw[pair]):
                raise ValueError("Inlier indices absent from original matches")
            masks[pair] = (config, {i for i, match in enumerate(raw[pair]) if match in keep})
    return ids, raw, masks


def compare(original, baseline, candidate):
    ids, raw = read_pairs(original, False)
    results = []
    for path in (baseline, candidate):
        names, pairs, masks = read_pairs(path, True)
        if names != ids or pairs != raw:
            raise ValueError("Different image IDs or original matches")
        results.append(masks)
    rows = []
    intersection = union = 0
    for pair, matches in sorted(raw.items()):
        i, j = divmod(pair, BASE)
        a, b = (m.get(pair, (None, set())) for m in results)
        common = len(a[1] & b[1])
        either = len(a[1] | b[1])
        intersection += common
        union += either
        rows.append(
            {
                "pair_id": pair,
                "images": [ids[i], ids[j]],
                "control": NEGATIVE in (ids[i], ids[j]),
                "matches": len(matches),
                "baseline_config": a[0],
                "candidate_config": b[0],
                "baseline_mask": "".join("1" if k in a[1] else "0" for k in range(len(matches))),
                "candidate_mask": "".join("1" if k in b[1] else "0" for k in range(len(matches))),
                "intersection": common,
                "union": either,
                "iou": common / either if either else None,
            }
        )
    changed = sum(r["baseline_config"] != r["candidate_config"] for r in rows)
    missing = sum(
        r["matches"] >= 15 and (r["baseline_config"] is None or r["candidate_config"] is None)
        for r in rows
    )
    return {
        "pairs": len(rows),
        "pairs_with_raw_matches": sum(bool(r["matches"]) for r in rows),
        "pairs_with_any_inliers": sum(bool(r["union"]) for r in rows),
        "nonempty_pairs_not_verified": missing,
        "classification_changes": changed,
        "mask_changes": sum(r["baseline_mask"] != r["candidate_mask"] for r in rows),
        "candidate_control_pairs_with_inliers": sum(r["control"] and "1" in r["candidate_mask"] for r in rows),
        "intersection": intersection,
        "union": union,
        "micro_iou": intersection / union if union else None,
        "match": bool(union) and intersection == union and not changed and not missing,
        "details": rows,
    }


def run(data, baseline, candidate, out):
    src = data / "unverified.db"
    digest = json.loads((data / "pairs.json").read_text(encoding="utf-8"))["sha256"]
    if file_hash(src) != digest:
        raise ValueError("Input matches changed")
    if not all(p.is_absolute() and p.is_file() for p in (baseline, candidate)):
        raise ValueError("Absolute executable paths required")
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    runs = []
    trace = out / "strict.json"
    for name, exe in (("baseline", baseline), ("candidate", candidate)):
        db = out / f"{name}.db"
        shutil.copyfile(src, db)
        cmd = [str(exe), "geometric_verifier", "--database_path", str(db),
               "--num_threads", "1", "--TwoViewGeometry.random_seed", "42"]
        if name == "candidate":
            cmd += ["--CuMap.mode", "strict", "--CuMap.stages", "two_view", "--CuMap.report", str(trace)]
        with (out / f"{name}.log").open("wb") as log:
            start = time.perf_counter()
            proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
            elapsed = (time.perf_counter() - start) * 1000
        runs.append({"command": cmd, "wall_ms": elapsed, "exit_status": proc.returncode})
        dump(out / "commands.json", runs)
        proc.check_returncode()
    report = compare(src, out / "baseline.db", out / "candidate.db")
    stages = json.loads(trace.read_text(encoding="utf-8"))["stages"]
    stage = next(s for s in stages if s["stage"] == "two_view")
    report["coverage"] = (
        stage["actual_backend"] == "CUDA"
        and stage["calls"] == stage["accelerated_calls"] > 0
        and not stage["failures"]
        and not stage["fallback_count"]
    )
    report["runs"] = runs
    report["input_sha256"] = digest
    dump(out / "pair_masks.json", report)
    print({k: v for k, v in report.items() if k not in ("runs", "details")})
    if not (report["match"] and report["coverage"]):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    p = command.add_parser("prepare")
    p.add_argument("--source", type=Path, required=True)
    q = command.add_parser("verify")
    for option in ("data", "baseline", "candidate"):
        q.add_argument("--" + option, type=Path, required=True)
    for sub in (p, q):
        sub.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.source, args.output)
    else:
        run(args.data, args.baseline, args.candidate, args.output)
