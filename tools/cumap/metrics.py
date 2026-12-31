# SPDX-License-Identifier: BSD-3-Clause
"""Independent double-precision pixel evaluator for binary COLMAP models."""

import hashlib
import json
import struct

import numpy as np

# Model id -> name, parameter count. Reject unknown models instead of guessing.
MODELS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
}


def project(model, p, xyz):
    if np.any(xyz[:, 2] <= 0):
        raise ValueError("observation with non-positive camera depth")
    x, y = (xyz[:, :2] / xyz[:, 2:]).T
    if model in (0, 2, 3, 8, 9):
        f, cx, cy, *d = p
        fx = fy = f
    else:
        fx, fy, cx, cy, *d = p
    r2 = x * x + y * y
    if model in (5, 8, 9):
        r = np.sqrt(r2)
        theta = np.arctan(r)
        td = theta * sum(k * theta ** (2 * i) for i, k in enumerate([1, *d]))
        s = np.divide(td, r, out=np.ones_like(r), where=r > 0)
        x, y = x * s, y * s
    elif model in (2, 3, 4, 6):
        k1, k2, p1, p2, k3, k4, k5, k6 = [*d, *([0] * (8 - len(d)))]
        s = (1 + r2 * (k1 + r2 * (k2 + r2 * k3))) / (
            1 + r2 * (k4 + r2 * (k5 + r2 * k6))
        )
        x, y = (
            s * x + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
            s * y + 2 * p2 * x * y + p1 * (r2 + 2 * y * y),
        )
    elif model not in (0, 1):
        raise ValueError(f"unsupported projection {model}")
    return np.column_stack((fx * x + cx, fy * y + cy))


def rotation(q):
    n = np.linalg.norm(q)
    if not np.isfinite(n) or abs(n - 1) > 1e-4:
        raise ValueError(f"invalid quaternion norm {n}")
    w, x, y, z = np.asarray(q) / n
    a = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + 2 * (w * a + a @ a)


def trajectory_rmse(centers, truth):
    """Umeyama Sim(3) fit with positive orientation, returned in truth units."""
    ids = sorted(set(centers) & set(truth))
    a = np.array([centers[i] for i in ids])
    b = np.array([truth[i] for i in ids])
    a -= a.mean(axis=0)
    b -= b.mean(axis=0)
    u, s, v = np.linalg.svd(a.T @ b)
    d = np.array([1, 1, np.sign(np.linalg.det(u @ v))])
    t = np.sum(s * d) / np.sum(a**2)
    return rmse(np.linalg.norm(t * a @ (u * d) @ v - b, axis=1))


def rmse(errors):
    return float(np.sqrt(np.mean(errors**2)))


def unpack(f, fmt):
    fmt = "<" + fmt
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))


def count(f):
    return unpack(f, "Q")[0]


def read_points(path):
    with (path / "points3D.bin").open("rb") as f:
        n = count(f)
        pids = np.empty(n, dtype="<u8")
        points = np.empty((n, 3))
        lengths = np.empty(n, dtype="<i8")
        tracks = bytearray()
        for i in range(n):
            pid, x, y, z, length = unpack(f, "Q3d11xQ")
            pids[i] = pid
            points[i] = x, y, z
            lengths[i] = length
            tracks.extend(f.read(8 * length))
    if not n or not np.isfinite(points).all() or len(np.unique(pids)) != n:
        raise ValueError("empty, non-finite or duplicate points")
    refs = np.frombuffer(tracks, dtype="<u4").reshape(-1, 2)
    if len(refs) != lengths.sum():
        raise ValueError("truncated tracks")
    keys = (refs[:, 0].astype(np.uint64) << 32) | refs[:, 1]
    return pids, points, lengths, keys


def read_images(path):
    with (path / "images.bin").open("rb") as f:
        for _ in range(count(f)):
            vals = unpack(f, "I7dI")
            name = bytearray()
            while (byte := f.read(1)) != b"\x00":
                if not byte:
                    raise ValueError("truncated image name")
                name.extend(byte)
            n = count(f)
            image = np.frombuffer(
                f.read(24 * n), dtype=[("xy", "<f8", 2), ("id", "<u8")]
            )
            idx = np.flatnonzero(image["id"] != np.iinfo(np.uint64).max)
            yield (
                vals[0],
                rotation(vals[1:5]),
                np.array(vals[5:8]),
                vals[-1],
                name.decode("utf-8"),
                idx,
                image["xy"][idx],
                image["id"][idx],
            )


def evaluate(path, obs_file, truth_path=None):
    cameras = {}
    with (path / "cameras.bin").open("rb") as f:
        for _ in range(count(f)):
            cid, model, _, _ = unpack(f, "IiQQ")
            if model not in MODELS:
                raise ValueError(
                    f"independent evaluator lacks camera model id {model}"
                )
            params = unpack(f, f"{MODELS[model][1]}d")
            if not np.isfinite(params).all():
                raise ValueError("non-finite intrinsics")
            cameras[cid] = (model, params)
    pids, xyz, lengths, tracks = read_points(path)
    order = np.argsort(pids)
    sorted_pids = pids[order]
    rows, names, centers = [], {}, {}
    for iid, rot, t, cid, name, idx, xy, ids in read_images(path):
        if iid in names or name in names.values() or not np.isfinite(t).all():
            raise ValueError("duplicate image or invalid pose")
        names[iid] = name
        centers[str(iid)] = -rot.T @ t
        k = order[np.searchsorted(sorted_pids, ids)]
        if not np.array_equal(pids[k], ids):
            raise ValueError(f"unknown 3D point in {name}")
        pred = project(*cameras[cid], xyz[k] @ rot.T + t)
        err = np.linalg.norm(pred - xy, axis=1)
        key = (np.uint64(iid) << np.uint64(32)) | idx.astype(np.uint64)
        rows.append((key, ids, xy, err))
    keys, ids, xy, err = [np.concatenate(v) for v in zip(*rows, strict=True)]
    if not len(err) or not np.isfinite(err).all():
        raise ValueError("empty or non-finite observation errors")
    k = np.argsort(keys)
    keys, ids, xy, err = (v[k] for v in (keys, ids, xy, err))
    t = np.argsort(tracks)
    if not (
        np.array_equal(keys, tracks[t])
        and np.array_equal(ids, np.repeat(pids, lengths)[t])
    ):
        raise ValueError("inconsistent point tracks and image observations")
    # Keep exact pixels as well as the index: independent photo runs can reorder
    # both image IDs and keypoints. Compare only verified common observations.
    np.savez(obs_file, key=keys, id=ids, xy=xy, error=err)
    digest = hashlib.sha256(
        keys.tobytes() + ids.tobytes() + xy.tobytes()
    ).hexdigest()
    metrics = {
        "registered_ids": sorted(names),
        "registered_names": {str(i): names[i] for i in sorted(names)},
        "points": len(pids),
        "observations": len(keys),
        "observation_hash": digest,
        "rmse_px": rmse(err),
        "p95_px": float(np.percentile(err, 95)),
        "sum_squared_px": float(err @ err),
        "outliers_gt_4px": int((err > 4).sum()),
        "mean_track_length": float(lengths.mean()),
        "camera_params": {
            str(cid): [MODELS[m][0], *p] for cid, (m, p) in cameras.items()
        },
    }
    if truth_path and truth_path.is_file():
        truth = json.loads(truth_path.read_text(encoding="utf-8"))
        metrics["ate_sim3_rmse"] = trajectory_rmse(centers, truth)
    return metrics


def common(reference, candidate, a_path, b_path):
    """Use (image name, keypoint index, exact x, y) to avoid false matches."""
    with np.load(a_path) as a, np.load(b_path) as b:
        ids = {
            name: int(i) for i, name in reference["registered_names"].items()
        }
        remap = {
            int(i): ids.get(name, 0xFFFFFFFF)
            for i, name in candidate["registered_names"].items()
        }
        keys = b["key"]
        old, inv = np.unique(keys >> 32, return_inverse=True)
        new = np.array([remap[i] for i in old], dtype=np.uint64)[inv]
        mapped = (new << 32) | (keys & 0xFFFFFFFF)
        _, x, y = np.intersect1d(a["key"], mapped, return_indices=True)
        same = (a["xy"][x] == b["xy"][y]).all(axis=1)
        x, y = x[same], y[same]
        return {
            "common_observations": len(x),
            "common_reference_rmse_px": rmse(a["error"][x]) if len(x) else None,
            "common_candidate_rmse_px": rmse(b["error"][y]) if len(x) else None,
        }
