# SPDX-License-Identifier: BSD-3-Clause
"""Compare two binary COLMAP reconstructions by common image name.

The reference is another estimate. Absolute ground truth is not assumed.
A proper Sim(3) fits camera centers. Pairwise rotation differences are
invariant to the global frame. Pairs are streamed to avoid an N x N matrix.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from metrics import read_images, rmse


def load(path):
    data = {}
    for _, rot, t, _, name, *_ in read_images(path):
        if name in data or not np.isfinite(t).all():
            raise ValueError(f"Invalid or duplicate pose for {name}")
        data[name] = (-rot.T @ t, rot)
    return data


def compare(reference, candidate):
    names = sorted(reference.keys() & candidate.keys())
    if len(names) < 3:
        raise ValueError("need at least three common registered images")
    ca, ra = (np.stack(x) for x in zip(*(reference[n] for n in names)))
    cb, rb = (np.stack(x) for x in zip(*(candidate[n] for n in names)))
    a = ca - ca.mean(axis=0)
    b = cb - cb.mean(axis=0)
    if min(np.linalg.matrix_rank(a), np.linalg.matrix_rank(b)) < 2:
        raise ValueError("collinear camera centers cannot fix a full similarity")
    u, s, vt = np.linalg.svd(b.T @ a)
    sign = np.array([1, 1, np.sign(np.linalg.det(u @ vt))])
    q = (u * sign) @ vt
    scale = (s @ sign) / np.sum(b**2)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("invalid scale")
    err = np.linalg.norm(scale * b @ q - a, axis=1)
    radius = rmse(np.linalg.norm(a, axis=1))
    squared, maximum, count = 0.0, 0.0, 0
    for i in range(len(names) - 1):
        # Relative cam_j_from_cam_i = Rj Ri^T. The Frobenius product is
        # trace(R_ref R_cand^T), giving the relative difference angle.
        rel_a = ra[i + 1 :] @ ra[i].T
        rel_b = rb[i + 1 :] @ rb[i].T
        trace = (rel_a * rel_b).sum(axis=(1, 2))
        deg = np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1)))
        squared += float(deg @ deg)
        maximum = max(maximum, float(deg.max()))
        count += len(deg)
    return {
        "common_images": len(names),
        "missing_images": sorted(reference.keys() - candidate.keys()),
        "extra_images": sorted(candidate.keys() - reference.keys()),
        "scale_candidate_to_reference": float(scale),
        "reference_rms_radius": radius,
        "center_sim3_rmse_reference_units": rmse(err),
        "center_sim3_rmse_over_rms_radius": rmse(err) / radius,
        "relative_rotation_pairs": count,
        "relative_rotation_rms_deg": (squared / count) ** 0.5,
        "relative_rotation_max_deg": maximum,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    stats = compare(load(args.reference), load(args.candidate))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
