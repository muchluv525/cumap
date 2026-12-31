# SPDX-License-Identifier: BSD-3-Clause
"""Official COLMAP Gate A/B checks and independent double-precision evaluator."""

from __future__ import annotations

import csv
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

# Reuse independent double-precision reader/projector from tools/cumap/metrics.py
_CUMAP_TOOLS = str(Path(__file__).resolve().parent.parent / "cumap")
if _CUMAP_TOOLS not in sys.path:
    sys.path.insert(0, _CUMAP_TOOLS)

from metrics import MODELS, count, project, read_images, read_points, rmse, rotation, unpack  # noqa: E402

_LOG_PREFIX = re.compile(r"^[IWEF]\d{8}\s+\d{2}:\d{2}:\d{2}\.\d+\s+\d+\s+[^\]]+\]\s*")
_ANALYZER_FIELDS = {
    "Rigs": ("rigs", int),
    "Cameras": ("cameras", int),
    "Frames": ("frames", int),
    "Registered frames": ("registered_frames", int),
    "Images": ("images", int),
    "Registered images": ("registered_images", int),
    "Points": ("points", int),
    "Observations": ("observations", int),
    "Mean track length": ("mean_track_length", float),
    "Mean observations per image": ("mean_observations_per_image", float),
    "Mean reprojection error": ("official_mean_reproj_px", float),
}


def strip_log_prefix(line: str) -> str:
    return _LOG_PREFIX.sub("", line.strip())


def parse_model_analyzer_log(text: str) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    for raw in text.splitlines():
        clean = strip_log_prefix(raw)
        if ":" not in clean:
            continue
        label, val = clean.split(":", 1)
        label = label.strip()
        if label not in _ANALYZER_FIELDS:
            continue
        key, typ = _ANALYZER_FIELDS[label]
        v = val.strip()
        if typ is float and v.endswith("px"):
            v = v[:-2].strip()
        try:
            parsed[key] = typ(v)
        except ValueError:
            parsed[key] = None
    return parsed


def is_valid_model_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    has_bin = all((path / f"{n}.bin").is_file() for n in ("cameras", "images", "points3D"))
    has_txt = all((path / f"{n}.txt").is_file() for n in ("cameras", "images", "points3D"))
    return has_bin or has_txt


def discover_submodels(model_root: Path) -> list[Path]:
    """Return all non-empty model dirs directly containing cameras/images/points3D."""
    if not model_root.exists():
        return []
    if is_valid_model_dir(model_root):
        return [model_root]
    found = []
    for child in sorted(model_root.iterdir()):
        if child.is_dir() and is_valid_model_dir(child):
            found.append(child)
    return found


def independent_evaluate(model_dir: Path, input_image_count: int | None = None) -> dict[str, Any]:
    """Double-precision per-observation reprojection evaluation + track consistency."""
    cameras: dict[int, tuple[int, tuple[float, ...]]] = {}
    with (model_dir / "cameras.bin").open("rb") as f:
        for _ in range(count(f)):
            cid, model, _, _ = unpack(f, "IiQQ")
            if model not in MODELS:
                raise ValueError(f"Unsupported camera model id {model}")
            params = unpack(f, f"{MODELS[model][1]}d")
            if not np.isfinite(params).all():
                raise ValueError("Non-finite camera intrinsics")
            cameras[cid] = (model, params)

    pids, xyz, lengths, tracks = read_points(model_dir)
    order = np.argsort(pids)
    sorted_pids = pids[order]

    rows = []
    names: dict[int, str] = {}
    centers: dict[str, np.ndarray] = {}
    rots: dict[str, np.ndarray] = {}
    invalid_proj = 0
    obs_by_name: dict[str, dict[int, tuple[float, float]]] = {}

    for iid, rot, t, cid, name, idx, xy, ids in read_images(model_dir):
        if iid in names or name in names.values() or not np.isfinite(t).all():
            raise ValueError(f"Duplicate image or invalid pose: {name}")
        names[iid] = name
        centers[name] = -rot.T @ t
        rots[name] = rot
        obs_by_name[name] = {int(i): (float(p[0]), float(p[1])) for i, p in zip(idx, xy)}
        if len(ids) == 0:
            continue
        k = order[np.searchsorted(sorted_pids, ids)]
        if not np.array_equal(pids[k], ids):
            raise ValueError(f"Broken track: unknown 3D point in {name}")
        pc = xyz[k] @ rot.T + t
        pos_mask = pc[:, 2] > 0
        invalid_proj += int((~pos_mask).sum())
        if pos_mask.any():
            pred = project(*cameras[cid], pc[pos_mask])
            err = np.linalg.norm(pred - xy[pos_mask], axis=1)
            key = (np.uint64(iid) << np.uint64(32)) | idx[pos_mask].astype(np.uint64)
            rows.append((key, err))

    if not rows:
        raise ValueError("Model has zero valid observations")
    keys = np.concatenate([r[0] for r in rows])
    errs = np.concatenate([r[1] for r in rows])
    if not np.isfinite(errs).all():
        raise ValueError("Non-finite reprojection errors")

    # Track consistency check across all observations (including invalid depth)
    all_keys_len = int(lengths.sum())
    if len(keys) + invalid_proj != all_keys_len:
        raise ValueError(f"Track/observation count mismatch: {len(keys)}+{invalid_proj} != {all_keys_len}")

    n_reg = len(names)
    reg_rate = (n_reg / input_image_count) if input_image_count else None
    return {
        "model_dir": str(model_dir),
        "registered_images": n_reg,
        "registered_names": sorted(names.values()),
        "registration_rate": reg_rate,
        "points": int(len(pids)),
        "observations": int(all_keys_len),
        "valid_observations": int(len(errs)),
        "invalid_projections": int(invalid_proj),
        "mean_track_length": float(lengths.mean()),
        "mean_observations_per_image": float(all_keys_len / n_reg) if n_reg else None,
        "mean_px": float(errs.mean()),
        "median_px": float(np.median(errs)),
        "rmse_px": rmse(errs),
        "p95_px": float(np.percentile(errs, 95)),
        "p99_px": float(np.percentile(errs, 99)),
        "gt_2px_ratio": float((errs > 2.0).mean()),
        "gt_4px_count": int((errs > 4.0).sum()),
        "cameras": {str(cid): [MODELS[m][0], *p] for cid, (m, p) in cameras.items()},
        "errors_sample": sorted(errs.tolist()) if len(errs) <= 50000 else np.quantile(errs, np.linspace(0, 1, 201)).tolist(),
        "_centers": centers,
        "_rots": rots,
        "_obs_by_name": obs_by_name,
    }


def strip_private(ev: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in ev.items() if not k.startswith("_")}


def run_gate_a(
    colmap_ref: Path,
    model_root: Path,
    out_dir: Path,
    input_image_count: int | None = None,
    timeout: int = 300,
) -> dict[str, Any]:
    """Gate A: run unmodified upstream model_analyzer on every non-empty submodel."""
    out_dir.mkdir(parents=True, exist_ok=True)
    submodels = discover_submodels(model_root)
    if not submodels:
        return {"status": "FAIL", "reason": "no valid submodels found", "submodels": [], "primary": None}

    entries = []
    for idx, sm in enumerate(submodels):
        sm_out = out_dir / sm.name
        sm_out.mkdir(parents=True, exist_ok=True)
        log_path = sm_out / "analyzer.log"
        cmd = [str(colmap_ref), "model_analyzer", "--path", str(sm)]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
        combined = proc.stdout + ("\n" if proc.stdout and proc.stderr else "") + proc.stderr
        log_path.write_text(combined, encoding="utf-8")
        if proc.returncode != 0:
            entries.append({"model_dir": str(sm), "name": sm.name, "status": "FAIL", "reason": f"model_analyzer exit {proc.returncode}", "log": str(log_path)})
            continue
        official = parse_model_analyzer_log(combined)
        required = ("images", "registered_images", "points", "observations")
        if any(official.get(k) is None for k in required):
            entries.append({"model_dir": str(sm), "name": sm.name, "status": "FAIL", "reason": "missing required analyzer fields", "official": official, "log": str(log_path)})
            continue
        try:
            indep = independent_evaluate(sm, input_image_count)
        except Exception as e:
            entries.append({"model_dir": str(sm), "name": sm.name, "status": "FAIL", "reason": f"independent check failed: {e}", "official": official, "log": str(log_path)})
            continue
        # Verify official vs independent consistency
        consistent = (
            official["registered_images"] == indep["registered_images"]
            and official["points"] == indep["points"]
            and official["observations"] == indep["observations"]
        )
        entries.append({
            "model_dir": str(sm),
            "name": sm.name,
            "status": "PASS" if consistent else "FAIL",
            "reason": "" if consistent else "official vs independent count mismatch",
            "official": official,
            "independent": indep,
            "log": str(log_path),
        })

    # Rank submodels: registered_images desc, observations desc, path asc
    valid = [e for e in entries if e["status"] == "PASS"]
    valid.sort(key=lambda e: (-e["independent"]["registered_images"], -e["independent"]["observations"], e["model_dir"]))
    primary = valid[0] if valid else None

    union_names: set[str] = set()
    for e in valid:
        union_names.update(e["independent"]["registered_names"])
    overall_status = "PASS" if (primary is not None and all(e["status"] == "PASS" for e in entries)) else "FAIL"
    return {
        "status": overall_status,
        "num_submodels": len(entries),
        "union_registered_images": len(union_names),
        "union_registered_names": sorted(union_names),
        "submodels": entries,
        "primary": primary,
    }


def fit_proper_sim3(ref_pts: np.ndarray, cand_pts: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Proper Umeyama Sim(3) mapping cand -> ref: s * (R @ cand) + t ~= ref (no reflection)."""
    if len(ref_pts) < 3:
        raise ValueError("need >= 3 common cameras")
    mu_r = ref_pts.mean(axis=0)
    mu_c = cand_pts.mean(axis=0)
    a = ref_pts - mu_r
    b = cand_pts - mu_c
    if min(np.linalg.matrix_rank(a), np.linalg.matrix_rank(b)) < 2:
        raise ValueError("collinear camera centers")
    u, s, vt = np.linalg.svd(b.T @ a)
    d = np.array([1.0, 1.0, np.sign(np.linalg.det(u @ vt)) or 1.0])
    q_row = (u * d) @ vt  # b @ q_row ~= a
    scale = float((s @ d) / np.sum(b ** 2))
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("invalid Sim(3) scale")
    R = q_row.T  # R @ b_col ~= a_col
    t = mu_r - scale * (R @ mu_c)
    return scale, R, t


def compute_pose_metrics(
    ref_indep: dict[str, Any],
    cand_indep: dict[str, Any],
    check_common_obs: bool = False,
) -> dict[str, Any]:
    """Single global proper Sim(3) from cand -> ref, plus per-image pose errors."""
    ref_names = set(ref_indep["registered_names"])
    cand_names = set(cand_indep["registered_names"])
    common = sorted(ref_names & cand_names)
    missing = sorted(ref_names - cand_names)
    extra = sorted(cand_names - ref_names)
    retention = len(common) / len(ref_names) if ref_names else 0.0

    out: dict[str, Any] = {
        "common_images": len(common),
        "ref_images": len(ref_names),
        "cand_images": len(cand_names),
        "retention_ratio": retention,
        "missing_images": missing,
        "extra_images": extra,
    }
    if len(common) < 3:
        out.update({"status": "INCONCLUSIVE", "reason": "fewer than 3 common images"})
        return out

    ca = np.stack([ref_indep["_centers"][n] for n in common])
    cb = np.stack([cand_indep["_centers"][n] for n in common])
    ra = np.stack([ref_indep["_rots"][n] for n in common])
    rb = np.stack([cand_indep["_rots"][n] for n in common])

    try:
        scale, R_align, t_align = fit_proper_sim3(ca, cb)
    except ValueError as e:
        out.update({"status": "INCONCLUSIVE", "reason": str(e)})
        return out

    # Reference RMS radius around reference centroid
    mu_a = ca.mean(axis=0)
    rms_radius = rmse(np.linalg.norm(ca - mu_a, axis=1))
    cb_aligned = (cb @ R_align.T) * scale + t_align
    c_err = np.linalg.norm(cb_aligned - ca, axis=1)

    # Align candidate rotations into reference world frame:
    # X_ref = s * R_align * X_cand + t_align => R_cand_aligned = R_cand * R_align^T
    rot_err_deg = np.empty(len(common), dtype=np.float64)
    for i in range(len(common)):
        r_diff = ra[i] @ (rb[i] @ R_align.T).T
        tr = np.clip((np.trace(r_diff) - 1.0) * 0.5, -1.0, 1.0)
        rot_err_deg[i] = float(np.degrees(np.arccos(tr)))

    # Pairwise relative rotation RMS/P95
    sq_rel = 0.0
    n_pairs = 0
    for i in range(len(common) - 1):
        da = ra[i + 1 :] @ ra[i].T
        db = rb[i + 1 :] @ rb[i].T
        tr = np.clip(((da * db).sum(axis=(1, 2)) - 1.0) * 0.5, -1.0, 1.0)
        deg = np.degrees(np.arccos(tr))
        sq_rel += float(deg @ deg)
        n_pairs += len(deg)

    per_image = [
        {"image_name": n, "center_err_ref_units": float(ce), "center_err_rel_pct": float(ce / rms_radius * 100.0) if rms_radius > 0 else None, "rot_err_deg": float(re)}
        for n, ce, re in zip(common, c_err, rot_err_deg)
    ]

    out.update({
        "status": "PASS",
        "scale_cand_to_ref": scale,
        "ref_rms_radius": rms_radius,
        "center_rmse_ref_units": rmse(c_err),
        "center_median_ref_units": float(np.median(c_err)),
        "center_p95_ref_units": float(np.percentile(c_err, 95)),
        "center_rmse_over_radius": rmse(c_err) / rms_radius if rms_radius > 0 else None,
        "rot_median_deg": float(np.median(rot_err_deg)),
        "rot_p95_deg": float(np.percentile(rot_err_deg, 95)),
        "rot_max_deg": float(rot_err_deg.max()),
        "relative_rot_rms_deg": math.sqrt(sq_rel / n_pairs) if n_pairs else 0.0,
        "per_image": per_image,
        "ref_centers": ca.tolist(),
        "cand_centers_aligned": cb_aligned.tolist(),
        "image_names": common,
    })

    if check_common_obs:
        common_obs = 0
        coord_mismatch = 0
        for n in common:
            ro = ref_indep["_obs_by_name"].get(n, {})
            co = cand_indep["_obs_by_name"].get(n, {})
            shared_idx = ro.keys() & co.keys()
            common_obs += len(shared_idx)
            for idx in shared_idx:
                dx = ro[idx][0] - co[idx][0]
                dy = ro[idx][1] - co[idx][1]
                if dx * dx + dy * dy > 1e-12:
                    coord_mismatch += 1
        out["common_obs_count"] = common_obs
        out["common_obs_coord_mismatches"] = coord_mismatch
        out["common_obs_retention"] = (
            common_obs / ref_indep["valid_observations"]
            if ref_indep["valid_observations"] else 0.0
        )
    return out


def parse_comparer_errors_csv(path: Path) -> list[tuple[float, float]]:
    rows = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = [p.strip() for p in s.split(",")]
        if len(parts) >= 2:
            try:
                rows.append((float(parts[0]), float(parts[1])))
            except ValueError:
                continue
    return rows


def run_gate_b(
    colmap_ref: Path,
    cand_model_dir: Path,
    ref_model_dir: Path,
    out_dir: Path,
    alignment_error: str,
    max_proj_center_error: float | None = None,
    min_inlier_observations: float = 0.3,
    max_reproj_error: float = 8.0,
    expected_common_images: int | None = None,
    timeout: int = 300,
) -> dict[str, Any]:
    """Gate B: run unmodified upstream model_comparer (input_path1=D, input_path2=U)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "comparer.log"
    cmd = [
        str(colmap_ref),
        "model_comparer",
        "--input_path1", str(cand_model_dir),
        "--input_path2", str(ref_model_dir),
        "--alignment_error", alignment_error,
        "--min_inlier_observations", str(min_inlier_observations),
        "--max_reproj_error", str(max_reproj_error),
        "--output_path", str(out_dir),
    ]
    if alignment_error == "proj_center" and max_proj_center_error is not None:
        cmd.extend(["--max_proj_center_error", f"{max_proj_center_error:.8g}"])

    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    combined = proc.stdout + ("\n" if proc.stdout and proc.stderr else "") + proc.stderr
    log_path.write_text(combined, encoding="utf-8")

    errors_csv = out_dir / "errors.csv"
    summary_txt = out_dir / "errors_summary.txt"
    if proc.returncode != 0 or not errors_csv.is_file():
        return {
            "status": "INCONCLUSIVE",
            "reason": f"model_comparer exit {proc.returncode} or missing errors.csv",
            "cmd": cmd,
            "log": str(log_path),
            "alignment_error": alignment_error,
            "max_proj_center_error": max_proj_center_error,
        }

    pairs = parse_comparer_errors_csv(errors_csv)
    summary_text = summary_txt.read_text(encoding="utf-8", errors="replace") if summary_txt.is_file() else ""
    rot_vals = np.array([p[0] for p in pairs], dtype=np.float64) if pairs else np.array([])
    pos_vals = np.array([p[1] for p in pairs], dtype=np.float64) if pairs else np.array([])
    count_ok = (expected_common_images is None) or (len(pairs) == expected_common_images)
    return {
        "status": "PASS" if (len(pairs) > 0 and count_ok) else "INCONCLUSIVE",
        "reason": "" if count_ok else f"errors.csv rows {len(pairs)} != expected {expected_common_images}",
        "alignment_error": alignment_error,
        "max_proj_center_error": max_proj_center_error,
        "num_rows": len(pairs),
        "rot_median_deg": float(np.median(rot_vals)) if len(rot_vals) else None,
        "rot_p95_deg": float(np.percentile(rot_vals, 95)) if len(rot_vals) else None,
        "rot_max_deg": float(rot_vals.max()) if len(rot_vals) else None,
        "pos_median_ref_units": float(np.median(pos_vals)) if len(pos_vals) else None,
        "pos_p95_ref_units": float(np.percentile(pos_vals, 95)) if len(pos_vals) else None,
        "pos_max_ref_units": float(pos_vals.max()) if len(pos_vals) else None,
        "errors_csv": str(errors_csv),
        "summary_txt": str(summary_txt) if summary_txt.is_file() else None,
        "summary_text": summary_text,
        "log": str(log_path),
        "cmd": cmd,
    }


def write_pose_errors_csv(path: Path, per_image: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image_name", "center_err_ref_units", "center_err_rel_pct", "rot_err_deg"])
        w.writeheader()
        w.writerows(per_image)
