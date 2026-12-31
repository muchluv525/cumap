# SPDX-License-Identifier: BSD-3-Clause
"""Dataset download, verification, extraction, and T1/T2 snapshot preparation."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import struct
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image as PilImage

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_with_resume(url: str, dest: Path, retries: int = 5, timeout: int = 60) -> None:
    """Download URL to dest using .part temporary file with HTTP Range resume."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        print(f"[prepare] already present: {dest.name} ({dest.stat().st_size} bytes)", flush=True)
        return
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            existing = part.stat().st_size if part.is_file() else 0
            headers = {"User-Agent": "cuMAP-Benchmark/1.1"}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", 200)
                if existing > 0 and status == 200:
                    existing = 0
                total = resp.headers.get("Content-Length")
                total_bytes = (existing + int(total)) if total else None
                mode = "ab" if existing > 0 and status == 206 else "wb"
                downloaded = existing
                last_log = time.monotonic()
                with part.open(mode) as f:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        downloaded += len(chunk)
                        now = time.monotonic()
                        if now - last_log >= 5.0:
                            if total_bytes:
                                pct = 100.0 * downloaded / total_bytes
                                print(f"[download] {dest.name}: {downloaded / 1e6:.1f}/{total_bytes / 1e6:.1f} MB ({pct:.1f}%)", flush=True)
                            else:
                                print(f"[download] {dest.name}: {downloaded / 1e6:.1f} MB", flush=True)
                            last_log = now
                if total_bytes and downloaded != total_bytes:
                    raise IOError(f"incomplete download: {downloaded} != {total_bytes}")
            part.replace(dest)
            print(f"[download] finished {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
            return
        except Exception as e:
            print(f"[download] attempt {attempt}/{retries} failed for {dest.name}: {e}", flush=True)
            if attempt == retries:
                raise
            time.sleep(min(20, 3 * attempt))


def find_images_root(extract_dir: Path, expected: int) -> Path:
    """Locate the unique image root (supports nested subdirs like exterior/interior)."""
    candidates = []
    for root, dirs, files in os.walk(extract_dir):
        dirs[:] = [d for d in dirs if d.lower() not in ("__macosx", "thumbnails", "thumb", "sparse", "dense")]
        rpath = Path(root)
        # Count images recursively while excluding thumbnails/sparse/dense
        rec_count = 0
        for sub_r, sub_d, sub_f in os.walk(rpath):
            sub_d[:] = [d for d in sub_d if d.lower() not in ("__macosx", "thumbnails", "thumb", "sparse", "dense")]
            rec_count += sum(
                1 for f in sub_f if Path(f).suffix.lower() in IMAGE_EXTS and not f.startswith("._")
            )
        if rec_count > 0:
            candidates.append((rpath, rec_count))
    if not candidates:
        raise FileNotFoundError(f"No image directory found in {extract_dir}")
    # Prefer exact recursive count match, then a directory named 'images'
    exact = [c[0] for c in candidates if c[1] == expected]
    if exact:
        return sorted(exact, key=lambda p: (0 if p.name.lower() == "images" else 1, len(p.parts), str(p)))[0]
    candidates.sort(key=lambda c: (-c[1], 0 if c[0].name.lower() == "images" else 1, str(c[0])))
    return candidates[0][0]


def verify_and_extract(seven_zip: str, archives_dir: Path, archive_names: list[str], out_dir: Path) -> None:
    entry_zip = archives_dir / archive_names[0]
    if not entry_zip.is_file():
        raise FileNotFoundError(f"Missing entry archive: {entry_zip}")
    print(f"[extract] testing {entry_zip.name} with 7-Zip...", flush=True)
    test_proc = subprocess.run([seven_zip, "t", str(entry_zip)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if test_proc.returncode != 0:
        raise RuntimeError(f"7-Zip test failed for {entry_zip}:\n{test_proc.stdout[-1000:]}\n{test_proc.stderr[-1000:]}")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[extract] extracting {entry_zip.name} -> {out_dir}...", flush=True)
    ext_proc = subprocess.run([seven_zip, "x", "-y", f"-o{out_dir}", str(entry_zip)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if ext_proc.returncode != 0:
        raise RuntimeError(f"7-Zip extract failed for {entry_zip}:\n{ext_proc.stdout[-1000:]}\n{ext_proc.stderr[-1000:]}")


def scan_images(images_dir: Path) -> dict[str, Any]:
    rels = []
    resolutions: dict[str, int] = {}
    decode_failures = []
    total_bytes = 0
    for p in sorted(images_dir.rglob("*")):
        if not p.is_file():
            continue
        if p.suffix.lower() not in IMAGE_EXTS or p.name.startswith("._"):
            continue
        rel = str(p.relative_to(images_dir)).replace("\\", "/")
        rels.append(rel)
        total_bytes += p.stat().st_size
        try:
            with PilImage.open(p) as im:
                key = f"{im.width}x{im.height}"
                resolutions[key] = resolutions.get(key, 0) + 1
        except Exception as e:
            decode_failures.append({"image": rel, "error": str(e)})
    return {
        "images_dir": str(images_dir),
        "image_count": len(rels),
        "total_bytes": total_bytes,
        "resolutions": resolutions,
        "decode_failures": decode_failures,
        "sorted_relative_paths": rels,
        "paths_sha256": hashlib.sha256("\n".join(rels).encode("utf-8")).hexdigest(),
    }


def db_stats(db_path: Path) -> dict[str, Any]:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA wal_checkpoint(FULL);")
        conn.commit()
        stats = {}
        for table in ("cameras", "images", "keypoints", "descriptors", "matches", "two_view_geometries"):
            try:
                row = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
                stats[table] = int(row[0]) if row else 0
            except sqlite3.OperationalError:
                stats[table] = None
        return stats
    finally:
        conn.close()


def prepare_t2_snapshot(cfg: dict[str, Any], ds: dict[str, Any], images_dir: Path, snap_dir: Path) -> dict[str, Any]:
    """Extract and exhaustively match once using unmodified upstream U, then checkpoint."""
    snap_dir.mkdir(parents=True, exist_ok=True)
    db_path = snap_dir / "database.db"
    meta_path = snap_dir / "t2_meta.json"
    if db_path.is_file() and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("db_sha256") == sha256_file(db_path):
            print(f"[prepare] reusing verified T2 snapshot for {ds['name']}", flush=True)
            return meta

    up = cfg["paths"]["upstream_exe"]
    mcfg = cfg["matching"]
    rt = cfg["runtime"]
    env = os.environ.copy()
    env.update(rt["env"])

    if db_path.exists():
        db_path.unlink()

    ext_cmd = [
        up, "feature_extractor",
        "--database_path", str(db_path),
        "--image_path", str(images_dir),
        "--ImageReader.camera_model", str(mcfg["camera_model"]),
        "--ImageReader.camera_mode", "SINGLE" if mcfg["single_camera"] else "AUTO",
        "--FeatureExtraction.max_image_size", str(mcfg["sift_max_image_size"]),
        "--SiftExtraction.max_num_features", str(mcfg["sift_max_num_features"]),
        "--FeatureExtraction.num_threads", str(rt["num_threads"]),
        "--FeatureExtraction.use_gpu", "1",
    ]
    print(f"[prepare] T2 feature_extractor for {ds['name']}...", flush=True)
    t0 = time.monotonic()
    p1 = subprocess.run(ext_cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=rt["timeout_seconds"]["feature_extractor"])
    (snap_dir / "feature_extractor.log").write_text(p1.stdout + "\n" + p1.stderr, encoding="utf-8")
    if p1.returncode != 0:
        raise RuntimeError(f"feature_extractor failed for {ds['name']} (exit {p1.returncode})")
    ext_s = time.monotonic() - t0

    match_cmd = [
        up, "exhaustive_matcher",
        "--database_path", str(db_path),
        "--FeatureMatching.num_threads", str(rt["num_threads"]),
        "--FeatureMatching.use_gpu", "1",
    ]
    print(f"[prepare] T2 exhaustive_matcher for {ds['name']}...", flush=True)
    t1 = time.monotonic()
    p2 = subprocess.run(match_cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=rt["timeout_seconds"]["exhaustive_matcher"])
    (snap_dir / "exhaustive_matcher.log").write_text(p2.stdout + "\n" + p2.stderr, encoding="utf-8")
    if p2.returncode != 0:
        raise RuntimeError(f"exhaustive_matcher failed for {ds['name']} (exit {p2.returncode})")
    match_s = time.monotonic() - t1

    counts = db_stats(db_path)
    meta = {
        "dataset": ds["name"],
        "db_path": str(db_path),
        "db_size_bytes": db_path.stat().st_size,
        "db_sha256": sha256_file(db_path),
        "tables": counts,
        "extract_seconds": round(ext_s, 3),
        "match_seconds": round(match_s, 3),
        "feature_extractor_cmd": ext_cmd,
        "exhaustive_matcher_cmd": match_cmd,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def perturb_binary_model(src_dir: Path, dst_dir: Path, xyz_std: float, t_std: float, seed: int = 42) -> None:
    """Create a deterministic, non-converged initial BA snapshot preserving exact IDs & tracks."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for extra in ("cameras.bin", "rigs.bin", "frames.bin"):
        sp = src_dir / extra
        if sp.is_file():
            shutil.copy2(sp, dst_dir / extra)

    # Perturb points3D.bin coordinates
    with (src_dir / "points3D.bin").open("rb") as fi, (dst_dir / "points3D.bin").open("wb") as fo:
        (n_pts,) = struct.unpack("<Q", fi.read(8))
        fo.write(struct.pack("<Q", n_pts))
        for _ in range(n_pts):
            pid, x, y, z = struct.unpack("<Q3d", fi.read(32))
            rest_head = fi.read(11)
            (tlen,) = struct.unpack("<Q", fi.read(8))
            track_bytes = fi.read(8 * tlen)
            dx, dy, dz = rng.normal(0.0, xyz_std, size=3)
            fo.write(struct.pack("<Q3d", pid, x + dx, y + dy, z + dz))
            fo.write(rest_head)
            fo.write(struct.pack("<Q", tlen))
            fo.write(track_bytes)

    # Perturb images.bin translations (keep first image fixed as anchor via copy)
    with (src_dir / "images.bin").open("rb") as fi, (dst_dir / "images.bin").open("wb") as fo:
        (n_imgs,) = struct.unpack("<Q", fi.read(8))
        fo.write(struct.pack("<Q", n_imgs))
        for i in range(n_imgs):
            header = fi.read(4 + 56 + 4)
            iid, qw, qx, qy, qz, tx, ty, tz, cid = struct.unpack("<I7dI", header)
            name = bytearray()
            while True:
                b = fi.read(1)
                name.extend(b)
                if b == b"\x00":
                    break
            (n_p2d,) = struct.unpack("<Q", fi.read(8))
            p2d_bytes = fi.read(24 * n_p2d)
            if i > 0 and t_std > 0:
                dtx, dty, dtz = rng.normal(0.0, t_std, size=3)
                tx, ty, tz = tx + dtx, ty + dty, tz + dtz
            fo.write(struct.pack("<I7dI", iid, qw, qx, qy, qz, tx, ty, tz, cid))
            fo.write(name)
            fo.write(struct.pack("<Q", n_p2d))
            fo.write(p2d_bytes)

    # Ensure frames.bin matches perturbed poses if present? Use legacy images.bin rewrite via converter.
    # For standalone bundle_adjuster reading COLMAP 4.x models, frames.bin holds rig_from_world!
    # Therefore remove frames.bin/rigs.bin? Better: perturb points only OR rebuild frames.bin from images.bin.
    if (dst_dir / "frames.bin").is_file():
        (dst_dir / "frames.bin").unlink()
    if (dst_dir / "rigs.bin").is_file():
        (dst_dir / "rigs.bin").unlink()


def prepare_t1_snapshot(cfg: dict[str, Any], ds: dict[str, Any], images_dir: Path, t2_meta: dict[str, Any], snap_dir: Path) -> dict[str, Any]:
    """Build a deterministic non-converged T1 BA snapshot from an upstream reconstruction."""
    snap_dir.mkdir(parents=True, exist_ok=True)
    init_dir = snap_dir / "model_init"
    ref_dir = snap_dir / "model_ref"
    meta_path = snap_dir / "t1_meta.json"
    if meta_path.is_file() and (init_dir / "points3D.bin").is_file():
        return json.loads(meta_path.read_text(encoding="utf-8"))

    # If official sparse model exists in reuse_official_dir, use it; otherwise run upstream mapper once.
    reuse_root = Path(cfg["paths"]["reuse_official_dir"])
    up = cfg["paths"]["upstream_exe"]
    rt = cfg["runtime"]
    env = os.environ.copy()
    env.update(rt["env"])

    official_sparse = reuse_root / ds["name"] / "sparse"
    if official_sparse.is_dir() and (
        (official_sparse / "images.txt").is_file() or (official_sparse / "images.bin").is_file()
    ):
        print(f"[prepare] T1 converting official sparse model for {ds['name']}...", flush=True)
        if ref_dir.exists():
            shutil.rmtree(ref_dir)
        ref_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run([up, "model_converter", "--input_path", str(official_sparse), "--output_path", str(ref_dir), "--output_type", "BIN"], check=True, env=env, capture_output=True)
        source_kind = "official_sparse_model_perturbed"
    else:
        print(f"[prepare] T1 building upstream reference model once for {ds['name']}...", flush=True)
        tmp_db = snap_dir / "t1_build.db"
        tmp_model = snap_dir / "t1_mapper_out"
        if tmp_model.exists():
            shutil.rmtree(tmp_model)
        tmp_model.mkdir(parents=True, exist_ok=True)
        shutil.copy2(t2_meta["db_path"], tmp_db)
        mcmd = [
            up, "mapper",
            "--database_path", str(tmp_db),
            "--image_path", str(images_dir),
            "--output_path", str(tmp_model),
            "--Mapper.random_seed", "42",
            "--Mapper.num_threads", str(rt["num_threads"]),
        ]
        p = subprocess.run(mcmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=rt["timeout_seconds"]["mapper"])
        (snap_dir / "t1_mapper.log").write_text(p.stdout + "\n" + p.stderr, encoding="utf-8")
        if p.returncode != 0:
            raise RuntimeError(f"T1 upstream mapper failed for {ds['name']}")
        # Pick largest submodel
        subs = sorted([d for d in tmp_model.iterdir() if d.is_dir() and (d / "points3D.bin").is_file()], key=lambda d: (d / "points3D.bin").stat().st_size, reverse=True)
        if not subs:
            raise RuntimeError(f"T1 upstream mapper produced no models for {ds['name']}")
        if ref_dir.exists():
            shutil.rmtree(ref_dir)
        shutil.copytree(subs[0], ref_dir)
        if tmp_db.exists():
            tmp_db.unlink()
        source_kind = "upstream_mapper_reference_perturbed"

    # Perturb points3D.bin & export as clean COLMAP BIN (without stale frames.bin mismatch)
    if init_dir.exists():
        shutil.rmtree(init_dir)
    perturb_binary_model(ref_dir, init_dir, ds["t1_perturb_xyz"], ds["t1_perturb_t"], seed=42)
    # Convert back through upstream model_converter to ensure COLMAP 4.x frames/rigs integrity
    init_clean = snap_dir / "model_init_clean"
    if init_clean.exists():
        shutil.rmtree(init_clean)
    init_clean.mkdir(parents=True, exist_ok=True)
    # Write TXT via converter isn't possible if frames missing; re-copy rigs/frames only with points3D perturbed if needed.
    # Test whether upstream model_analyzer reads init_dir directly.
    check = subprocess.run([up, "model_analyzer", "--path", str(init_dir)], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if check.returncode != 0:
        # Fallback: copy exact ref_dir and perturb ONLY points3D.bin (keeps rigs.bin/frames.bin 100% consistent)
        shutil.rmtree(init_dir)
        shutil.copytree(ref_dir, init_dir)
        tmp_p = init_dir / "points3D.bin.tmp"
        rng = np.random.default_rng(42)
        with (ref_dir / "points3D.bin").open("rb") as fi, tmp_p.open("wb") as fo:
            (n_pts,) = struct.unpack("<Q", fi.read(8))
            fo.write(struct.pack("<Q", n_pts))
            for _ in range(n_pts):
                pid, x, y, z = struct.unpack("<Q3d", fi.read(32))
                rest_head = fi.read(11)
                (tlen,) = struct.unpack("<Q", fi.read(8))
                track_bytes = fi.read(8 * tlen)
                dx, dy, dz = rng.normal(0.0, ds["t1_perturb_xyz"], size=3)
                fo.write(struct.pack("<Q3d", pid, x + dx, y + dy, z + dz))
                fo.write(rest_head)
                fo.write(struct.pack("<Q", tlen))
                fo.write(track_bytes)
        tmp_p.replace(init_dir / "points3D.bin")
        perturb_mode = "points3D_only"
    else:
        perturb_mode = "points3D_and_translations"

    meta = {
        "dataset": ds["name"],
        "snapshot_type": source_kind,
        "perturb_mode": perturb_mode,
        "perturb_xyz_std": ds["t1_perturb_xyz"],
        "perturb_t_std": ds["t1_perturb_t"] if perturb_mode != "points3D_only" else 0.0,
        "note": "Standalone BA problem initialized from perturbed reference model (NOT raw mid-mapper local BA dump)",
        "model_dir": str(init_dir),
        "points3D_sha256": sha256_file(init_dir / "points3D.bin"),
        "images_sha256": sha256_file(init_dir / "images.bin"),
        "cameras_sha256": sha256_file(init_dir / "cameras.bin"),
        "max_num_iterations": ds.get("primary_ba_max_iters", 100),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def prepare_all(cfg: dict[str, Any], selected_datasets: list[str] | None = None, skip_snapshots: bool = False) -> dict[str, Any]:
    paths = cfg["paths"]
    archives_dir = Path(paths["archives_dir"])
    extracted_dir = Path(paths["extracted_dir"])
    snapshots_dir = Path(paths["snapshots_dir"])
    reuse_dir = Path(paths["reuse_official_dir"])
    runs_dir = Path(paths["runs_dir"])
    runs_dir.mkdir(parents=True, exist_ok=True)
    archives_dir.mkdir(parents=True, exist_ok=True)
    extracted_dir.mkdir(parents=True, exist_ok=True)
    snapshots_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = runs_dir / "dataset_manifest.json"
    manifest: dict[str, Any] = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else {"datasets": {}, "total_expected": 1831, "total_verified": 0}
    )

    for ds in cfg["datasets"]:
        name = ds["name"]
        if selected_datasets and name not in selected_datasets:
            continue
        print(f"\n=== Preparing dataset: {ds['display']} ({name}) ===", flush=True)
        entry: dict[str, Any] = {
            "name": name,
            "display": ds["display"],
            "expected_images": ds["expected_images"],
            "archives": [],
            "status": "PENDING",
        }
        try:
            # 1. Reuse or download archives
            for arc in ds["archives"]:
                dst = archives_dir / arc
                src_reuse = reuse_dir / arc
                if not dst.is_file() and src_reuse.is_file():
                    print(f"[prepare] reusing archive {src_reuse} -> {dst}", flush=True)
                    shutil.copy2(src_reuse, dst)
                else:
                    url = cfg["release_base_url"] + arc
                    download_with_resume(url, dst)
                entry["archives"].append({
                    "name": arc,
                    "url": cfg["release_base_url"] + arc,
                    "size_bytes": dst.stat().st_size,
                    "sha256": sha256_file(dst),
                })

            # 2. Extract via 7-Zip (test first)
            ext_target = extracted_dir / name
            if not ext_target.is_dir():
                verify_and_extract(paths["seven_zip"], archives_dir, ds["archives"], ext_target)

            # 3. Scan images & verify exact count
            img_dir = find_images_root(ext_target, ds["expected_images"])
            scan = scan_images(img_dir)
            entry.update(scan)
            if scan["image_count"] != ds["expected_images"]:
                entry["status"] = "COUNT_MISMATCH"
                manifest["datasets"][name] = entry
                manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
                print(f"[WARN] {name}: image_count={scan['image_count']} != expected {ds['expected_images']}", flush=True)
                continue

            if not skip_snapshots:
                t2 = prepare_t2_snapshot(cfg, ds, img_dir, snapshots_dir / name / "t2")
                entry["t2_snapshot"] = t2
                t1 = prepare_t1_snapshot(cfg, ds, img_dir, t2, snapshots_dir / name / "t1")
                entry["t1_snapshot"] = t1

            entry["status"] = "OK"
        except Exception as e:
            entry["status"] = "ERROR"
            entry["error"] = str(e)
            print(f"[ERROR] prepare failed for {name}: {e}", flush=True)

        manifest["datasets"][name] = entry
        manifest["total_verified"] = sum(
            v.get("image_count", 0) for v in manifest["datasets"].values() if v.get("status") == "OK"
        )
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return manifest
