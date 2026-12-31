# SPDX-License-Identifier: BSD-3-Clause
"""Build COLMAP BA scenes and index read-only image/DB/model inputs."""

import argparse
import hashlib
import json
import math
import os
import re
from pathlib import Path

import numpy as np

PIPELINES = (
    "ba",
    "mapper",
    "global_mapper",
    "photos_mapper",
    "photos_global_mapper",
)


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def hash_files(files):
    digest = hashlib.sha256()
    for name, sha in sorted(files.items()):
        digest.update(f"{sha}  {name}\n".encode())
    return digest.hexdigest()


def dump(path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def numbers(values):
    return " ".join(f"{x:.17g}" for x in values)


def synthetic(root, seed, model="PINHOLE", rig=False, large=False):
    """Use shared intrinsics, gapped IDs, nonzero rotations and noisy seeds."""
    path = root / "sparse"
    path.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    n_frames, n_points = (128, 100000) if large else (8, 240)
    fx, fy = (810, 795) if model == "PINHOLE" else (810, 810)
    params = f"{fx} {fy} 640 480" if model == "PINHOLE" else f"{fx} 640 480"
    cameras = [31, 46] if rig else [31]
    (path / "cameras.txt").write_text(
        "".join(f"{i} {model} 1280 960 {params}\n" for i in cameras),
        encoding="ascii",
    )
    if rig:
        (path / "rigs.txt").write_text(
            "7 2 CAMERA 31 CAMERA 46 1 1 0 0 0 -0.18 0 0\n", encoding="ascii"
        )

    xyz = rng.uniform([-1.5, -1.1, 5.0], [1.5, 1.1, 9.5], (n_points, 3))
    seeds = xyz + rng.normal(0, 0.009, xyz.shape)
    tracks = [[] for _ in xyz]
    point_ids = 1001 + 7 * np.arange(n_points)
    frames, centers = [], {}
    with (path / "images.txt").open("w", encoding="ascii", newline="\n") as out:
        for i, c in enumerate(np.linspace(-1.3, 1.3, n_frames)):
            angle = c / 7
            co, si = math.cos(angle), math.sin(angle)
            rot = np.array([[co, 0, si], [0, 1, 0], [-si, 0, co]])
            q = [math.cos(angle / 2), 0, math.sin(angle / 2), 0]
            t = -rot @ [c, math.sin(i) / 4, 0.1 * math.cos(i)]
            seed_t = t + rng.normal(0, 0.002, 3)
            frame = (
                f"{401 + 11 * i} 7 {numbers(q)} {numbers(seed_t)} "
                f"{len(cameras)}"
            )
            for j, camera in enumerate(cameras):
                iid = 11 + i * 13 + 3 * j
                frame += f" CAMERA {camera} {iid}"
                offset = np.array([-0.18 * j, 0.0, 0.0])
                centers[iid] = (-rot.T @ (t + offset)).tolist()
                idx = np.arange(n_points)
                # Contiguous visibility windows keep the large BA sparse.
                if large:
                    idx = idx[np.abs(idx * (n_frames - 1) / n_points - i) <= 5]
                xyz_cam = xyz[idx] @ rot.T + t + offset
                uv = xyz_cam[:, :2] / xyz_cam[:, 2:] * [fx, fy] + [640, 480]
                uv += rng.normal(0, 0.16, uv.shape)
                out.write(
                    f"{iid} {numbers(q)} {numbers(seed_t + offset)} "
                    f"{camera} frame_{iid:05}.png\n"
                )
                out.write(
                    " ".join(
                        f"{numbers(pixel)} {point_ids[k]}"
                        for pixel, k in zip(uv, idx, strict=True)
                    )
                    + "\n"
                )
                for obs, k in enumerate(idx):
                    tracks[k].append(f"{iid} {obs}")
            frames.append(frame)
    if rig:
        (path / "frames.txt").write_text(
            "\n".join(frames) + "\n", encoding="ascii"
        )
    with (path / "points3D.txt").open(
        "w", encoding="ascii", newline="\n"
    ) as out:
        for pid, point, track in zip(point_ids, seeds, tracks, strict=True):
            out.write(
                f"{pid} {numbers(point)} 128 192 255 0 {' '.join(track)}\n"
            )
    dump(root / "truth.json", centers)


def index(name, root, seed, metadata=None):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError(f"unsafe dataset name {name!r}")
    groups, pipelines = {}, []
    images = root / "images"
    db = root / "database.db"
    sparse = root / "sparse"
    if (
        not (sparse / "images.bin").is_file()
        and not (sparse / "images.txt").is_file()
    ):
        sparse /= "0"
    if any(
        all(
            (sparse / f"{f}.{ext}").is_file()
            for f in ("cameras", "images", "points3D")
        )
        for ext in ("bin", "txt")
    ):
        groups["model"] = [p for p in sparse.iterdir() if p.is_file()]
        pipelines.append("ba")
    if images.is_dir():
        groups["images"] = [p for p in images.rglob("*") if p.is_file()]
        if not groups["images"]:
            raise ValueError(f"empty image directory {images}")
        pipelines.extend(PIPELINES[3:])
        if db.is_file():
            if (
                Path(str(db) + "-wal").exists()
                or Path(str(db) + "-journal").exists()
            ):
                raise ValueError(
                    f"close or snapshot active database before indexing {db}"
                )
            groups["database"] = [db]
            pipelines.extend(PIPELINES[1:3])
    if not pipelines:
        raise ValueError(f"no sparse model or images under {root}")
    hashes = {
        group: {
            p.relative_to(root).as_posix(): file_hash(p) for p in sorted(files)
        }
        for group, files in groups.items()
    }
    all_files = {k: v for group in hashes.values() for k, v in group.items()}
    return {
        "name": name,
        "seed": seed,
        "root": str(root.resolve()) if metadata else name,
        "model": sparse.relative_to(root).as_posix(),
        "pipelines": pipelines,
        "source": metadata
        or {"source": "fixtures.py", "license": "BSD-3-Clause"},
        "dataset_hash": hash_files(all_files),
        "files": hashes,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--large", action="store_true", help="Include 100k-point BA")
    p.add_argument(
        "--official",
        type=Path,
        default=os.environ.get("CUMAP_OFFICIAL"),
        help="Directory of extracted official datasets, or one dataset",
    )
    p.add_argument(
        "--source",
        action="append",
        type=Path,
        default=[],
        help="Additional local dataset, images/ or sparse/ inside",
    )
    args = p.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    data = {}
    scenes = {
        "synthetic": {},
        "simple": {"model": "SIMPLE_PINHOLE"},
        "rig": {"rig": True},
    }
    if args.large:
        scenes["large"] = {"large": True}
    for name, options in scenes.items():
        synthetic(out / name, args.seed, **options)
        data[name] = index(name, out / name, args.seed)
    official = []
    if args.official:
        base = args.official.resolve(strict=True)
        official = (
            [base]
            if (base / "images").is_dir()
            else sorted(d for d in base.iterdir() if (d / "images").is_dir())
        )
        if not official:
            p.error(f"no extracted official datasets at {base}")
    for d in official + args.source:
        name = d.name
        if name in data:
            p.error(f"duplicate dataset {name}")
        meta = {"source": "local", "license": "local evaluation only"}
        if d in official:
            meta["source"] = "https://colmap.github.io/datasets.html"
            info = d.parent / f"{name}.json"
            if info.exists():
                raw = json.loads(info.read_text(encoding="utf-8-sig"))
                meta.update(
                    {
                        k: raw[k]
                        for k in (
                            "url",
                            "credit",
                            "archive_sha256",
                            "source",
                            "license",
                        )
                        if k in raw
                    }
                )
        data[name] = index(name, d, args.seed, meta)
    dump(out / "manifest.json", data)
    for name, item in data.items():
        print(name, item["dataset_hash"], ",".join(item["pipelines"]))


if __name__ == "__main__":
    main()
