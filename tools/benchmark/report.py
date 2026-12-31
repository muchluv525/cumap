# SPDX-License-Identifier: BSD-3-Clause
"""Aggregate benchmark results, apply frozen thresholds, and emit CSV/HTML/Markdown."""

from __future__ import annotations

import csv
import html
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def median_stats(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"median": None, "min": None, "max": None, "iqr": None, "n": 0}
    arr = np.array(values, dtype=np.float64)
    q75, q25 = np.percentile(arr, [75, 25])
    return {
        "median": float(np.median(arr)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "iqr": float(q75 - q25),
        "n": int(len(arr)),
    }


def geomean(values: list[float]) -> float | None:
    pos = [v for v in values if v is not None and v > 0 and math.isfinite(v)]
    if not pos:
        return None
    return float(math.exp(sum(math.log(v) for v in pos) / len(pos)))


def load_all_trials(runs_dir: Path) -> list[dict[str, Any]]:
    trials_root = runs_dir / "trials"
    if not trials_root.is_dir():
        return []
    recs = []
    for p in sorted(trials_root.rglob("result.json")):
        if any(".bak-" in part for part in p.parts):
            continue
        try:
            recs.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    return recs


def load_all_pairs(runs_dir: Path) -> list[dict[str, Any]]:
    checks_root = runs_dir / "checks"
    if not checks_root.is_dir():
        return []
    recs = []
    for p in sorted(checks_root.rglob("pair_quality.json")):
        try:
            recs.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    return recs


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def evaluate_dataset_suite(
    suite: str,
    ds_name: str,
    u_recs: list[dict[str, Any]],
    d_recs: list[dict[str, Any]],
    pairs: list[dict[str, Any]],
    thresholds: dict[str, Any],
) -> dict[str, Any]:
    out: dict[str, Any] = {"suite": suite, "dataset": ds_name, "u_n": len(u_recs), "d_n": len(d_recs)}
    if not u_recs or not d_recs:
        out["verdict"] = "INCONCLUSIVE"
        out["reason"] = "missing U or D trials"
        return out

    u_ok = [r for r in u_recs if r.get("status") == "OK"]
    d_ok = [r for r in d_recs if r.get("status") == "OK"]
    if len(u_ok) != len(u_recs):
        out["verdict"] = "INCONCLUSIVE"
        out["reason"] = f"baseline U had failures ({len(u_ok)}/{len(u_recs)})"
        return out
    if len(d_ok) != len(d_recs):
        out["verdict"] = "FAIL"
        out["reason"] = f"candidate D had failures ({len(d_ok)}/{len(d_recs)})"
        return out

    u_wall = median_stats([r["wall_seconds"] for r in u_ok])
    d_wall = median_stats([r["wall_seconds"] for r in d_ok])
    speedup = (u_wall["median"] / d_wall["median"]) if (u_wall["median"] and d_wall["median"]) else None
    drop_pct = (100.0 * (1.0 - 1.0 / speedup)) if speedup else None
    saved_s = (u_wall["median"] - d_wall["median"]) if (u_wall["median"] and d_wall["median"]) else None

    u_vram = median_stats([r["peak_vram_mib"] for r in u_ok])
    d_vram = median_stats([r["peak_vram_mib"] for r in d_ok])
    u_prim = [r["gate_a"]["primary"]["independent"] for r in u_ok]
    d_prim = [r["gate_a"]["primary"]["independent"] for r in d_ok]
    u_reg = median_stats([p["registered_images"] for p in u_prim])
    d_reg = median_stats([p["registered_images"] for p in d_prim])
    u_obs = median_stats([p["observations"] for p in u_prim])
    d_obs = median_stats([p["observations"] for p in d_prim])
    u_rmse = median_stats([p["rmse_px"] for p in u_prim])
    d_rmse = median_stats([p["rmse_px"] for p in d_prim])
    u_p95 = median_stats([p["p95_px"] for p in u_prim])
    d_p95 = median_stats([p["p95_px"] for p in d_prim])
    u_pts = median_stats([p["points"] for p in u_prim])
    d_pts = median_stats([p["points"] for p in d_prim])
    u_tlen = median_stats([p["mean_track_length"] for p in u_prim])
    d_tlen = median_stats([p["mean_track_length"] for p in d_prim])

    # cuNLS hit verification for D
    hit_calls = 0
    hit_accel = 0
    hit_failures = 0
    hit_fallbacks = 0
    target_stages = ("ba_global",) if suite == "t1" else ("ba_local", "ba_global", "pose")
    for r in d_ok:
        for rep in r.get("reports", {}).values():
            for st in rep.get("stages", []):
                if st.get("stage") in target_stages:
                    hit_calls += int(st.get("calls", 0))
                    hit_accel += int(st.get("accelerated_calls", 0))
                    hit_failures += int(st.get("failures", 0))
                    hit_fallbacks += int(st.get("fallback_count", 0))

    d_pairs = [p for p in pairs if p.get("pair") == "D_vs_U" and p.get("suite") == suite and p.get("dataset") == ds_name]
    retentions = [p["pose"]["retention_ratio"] for p in d_pairs if p.get("pose", {}).get("retention_ratio") is not None]
    c_rmse_rel = [p["pose"]["center_rmse_over_radius"] for p in d_pairs if p.get("pose", {}).get("center_rmse_over_radius") is not None]
    rot_p95 = [p["pose"]["rot_p95_deg"] for p in d_pairs if p.get("pose", {}).get("rot_p95_deg") is not None]

    reasons = []
    verdict = "PASS"
    if hit_accel == 0 or hit_failures > 0 or hit_fallbacks > 0:
        verdict = "FAIL"
        reasons.append(f"cuNLS hit check failed (accel={hit_accel}/{hit_calls}, fail={hit_failures}, fb={hit_fallbacks})")

    if suite == "t1":
        t1 = thresholds["t1"]
        rmse_lim = u_rmse["median"] + max(t1["rmse_abs_px"], t1["rmse_rel"] * u_rmse["median"])
        if d_rmse["median"] > rmse_lim:
            verdict = "FAIL"
            reasons.append(f"T1 RMSE {d_rmse['median']:.4f} > {rmse_lim:.4f}")
        if d_obs["median"] != u_obs["median"]:
            verdict = "FAIL"
            reasons.append(f"T1 observation count changed {d_obs['median']} != {u_obs['median']}")
    else:
        rc = thresholds["reconstruction"]
        if d_reg["median"] < rc["min_reg_ratio_vs_u"] * u_reg["median"]:
            verdict = "FAIL"
            reasons.append(f"reg ratio {d_reg['median']/u_reg['median']:.4f} < {rc['min_reg_ratio_vs_u']}")
        if d_obs["median"] < rc["min_obs_ratio_vs_u"] * u_obs["median"]:
            verdict = "FAIL"
            reasons.append(f"obs ratio {d_obs['median']/u_obs['median']:.4f} < {rc['min_obs_ratio_vs_u']}")
        if retentions and float(np.median(retentions)) < rc["min_ref_retention_median"]:
            verdict = "FAIL"
            reasons.append(f"retention median {np.median(retentions):.4f} < {rc['min_ref_retention_median']}")
        rmse_lim = u_rmse["median"] + max(rc["rmse_abs_px"], rc["rmse_rel"] * u_rmse["median"])
        p95_lim = u_p95["median"] + max(rc["p95_abs_px"], rc["p95_rel"] * u_p95["median"])
        if d_rmse["median"] > rmse_lim:
            verdict = "FAIL"
            reasons.append(f"RMSE {d_rmse['median']:.4f} > {rmse_lim:.4f}")
        if d_p95["median"] > p95_lim:
            verdict = "FAIL"
            reasons.append(f"P95 {d_p95['median']:.4f} > {p95_lim:.4f}")
        if d_pts["median"] < (1.0 - rc["point_drop_investigate_ratio"]) * u_pts["median"]:
            reasons.append("note: >5% point count drop (investigate)")
        if d_tlen["median"] < (1.0 - rc["track_len_drop_investigate_ratio"]) * u_tlen["median"]:
            reasons.append("note: >2% track length drop (investigate)")

        pr = thresholds["pose_review"]
        if c_rmse_rel and float(np.median(c_rmse_rel)) > pr["center_rmse_over_radius_max"]:
            if verdict == "PASS":
                verdict = "INCONCLUSIVE"
            reasons.append(f"pose review: center RMSE {np.median(c_rmse_rel)*100:.3f}% > {pr['center_rmse_over_radius_max']*100:.2f}%")
        if rot_p95 and float(np.median(rot_p95)) > pr["rotation_p95_deg_max"]:
            if verdict == "PASS":
                verdict = "INCONCLUSIVE"
            reasons.append(f"pose review: rot P95 {np.median(rot_p95):.3f} deg > {pr['rotation_p95_deg_max']:.2f} deg")

    if suite == "t3" and d_wall["median"] > thresholds["speed"]["t3_per_dataset_max_ratio"] * u_wall["median"]:
        if verdict == "PASS":
            verdict = "FAIL"
        reasons.append(f"T3 slowdown: {d_wall['median']:.2f}s > {thresholds['speed']['t3_per_dataset_max_ratio']}*{u_wall['median']:.2f}s")

    out.update({
        "verdict": verdict,
        "reasons": reasons,
        "u_wall": u_wall,
        "d_wall": d_wall,
        "speedup": speedup,
        "drop_pct": drop_pct,
        "saved_s": saved_s,
        "u_vram": u_vram,
        "d_vram": d_vram,
        "u_reg": u_reg,
        "d_reg": d_reg,
        "u_obs": u_obs,
        "d_obs": d_obs,
        "u_rmse": u_rmse,
        "d_rmse": d_rmse,
        "u_p95": u_p95,
        "d_p95": d_p95,
        "cunls_calls": hit_calls,
        "cunls_accel": hit_accel,
        "cunls_failures": hit_failures,
        "cunls_fallbacks": hit_fallbacks,
        "retention_median": float(np.median(retentions)) if retentions else None,
        "center_rmse_rel_median": float(np.median(c_rmse_rel)) if c_rmse_rel else None,
        "rot_p95_deg_median": float(np.median(rot_p95)) if rot_p95 else None,
    })
    return out


def generate_reports(cfg: dict[str, Any], thresholds: dict[str, Any], manifest: dict[str, Any]) -> int:
    runs_dir = Path(cfg["paths"]["runs_dir"])
    runs_dir.mkdir(parents=True, exist_ok=True)
    env_info = json.loads((runs_dir / "environment.json").read_text(encoding="utf-8")) if (runs_dir / "environment.json").is_file() else {}

    all_trials = load_all_trials(runs_dir)
    scored = [t for t in all_trials if not t.get("warmup")]
    pairs = load_all_pairs(runs_dir)

    # 1. runs.csv
    runs_rows = []
    ba_rows = []
    analyzer_rows = []
    quality_rows = []
    for t in all_trials:
        prim = (t.get("gate_a") or {}).get("primary") or {}
        ind = prim.get("independent") or {}
        off = prim.get("official") or {}
        ph = t.get("phases") or {}
        runs_rows.append({
            "suite": t["suite"],
            "dataset": t["dataset"],
            "group": t["group"],
            "round": t["round"],
            "seed": t["seed"],
            "warmup": t["warmup"],
            "status": t["status"],
            "exit_code": t.get("exit_code"),
            "timed_out": t.get("timed_out"),
            "oom": t.get("oom"),
            "wall_seconds": t.get("wall_seconds"),
            "feature_extraction_s": ph.get("feature_extraction_s"),
            "matching_s": ph.get("matching_s"),
            "mapper_s": ph.get("mapper_s"),
            "ba_s": ph.get("ba_s"),
            "peak_ram_mib": t.get("peak_ram_mib"),
            "peak_vram_mib": t.get("peak_vram_mib"),
            "mean_gpu_util_pct": t.get("mean_gpu_util_pct"),
            "registered_images": ind.get("registered_images"),
            "points": ind.get("points"),
            "observations": ind.get("observations"),
            "rmse_px": ind.get("rmse_px"),
            "p95_px": ind.get("p95_px"),
            "official_mean_reproj_px": off.get("official_mean_reproj_px"),
            "exe_sha256": t.get("exe_sha256", "")[:12],
        })
        quality_rows.append({
            "suite": t["suite"],
            "dataset": t["dataset"],
            "group": t["group"],
            "round": t["round"],
            "warmup": t["warmup"],
            "num_submodels": (t.get("gate_a") or {}).get("num_submodels"),
            "union_registered_images": (t.get("gate_a") or {}).get("union_registered_images"),
            "primary_registered_images": ind.get("registered_images"),
            "registration_rate": ind.get("registration_rate"),
            "points": ind.get("points"),
            "observations": ind.get("observations"),
            "invalid_projections": ind.get("invalid_projections"),
            "mean_track_length": ind.get("mean_track_length"),
            "mean_observations_per_image": ind.get("mean_observations_per_image"),
            "mean_px": ind.get("mean_px"),
            "median_px": ind.get("median_px"),
            "rmse_px": ind.get("rmse_px"),
            "p95_px": ind.get("p95_px"),
            "gt_2px_ratio": ind.get("gt_2px_ratio"),
            "official_mean_reproj_px": off.get("official_mean_reproj_px"),
        })
        for sm in (t.get("gate_a") or {}).get("submodels") or []:
            so = sm.get("official") or {}
            si = sm.get("independent") or {}
            analyzer_rows.append({
                "suite": t["suite"],
                "dataset": t["dataset"],
                "group": t["group"],
                "round": t["round"],
                "warmup": t["warmup"],
                "submodel": sm.get("name"),
                "status": sm.get("status"),
                "rigs": so.get("rigs"),
                "cameras": so.get("cameras"),
                "frames": so.get("frames"),
                "registered_frames": so.get("registered_frames"),
                "images": so.get("images"),
                "registered_images": so.get("registered_images"),
                "points": so.get("points"),
                "observations": so.get("observations"),
                "mean_track_length": so.get("mean_track_length"),
                "mean_observations_per_image": so.get("mean_observations_per_image"),
                "official_mean_reproj_px": so.get("official_mean_reproj_px"),
                "indep_rmse_px": si.get("rmse_px"),
                "log_path": sm.get("log"),
            })
        for cmd_key, rep in (t.get("reports") or {}).items():
            for st in rep.get("stages", []):
                if st.get("calls", 0) > 0:
                    ba_rows.append({
                        "suite": t["suite"],
                        "dataset": t["dataset"],
                        "group": t["group"],
                        "round": t["round"],
                        "warmup": t["warmup"],
                        "command": cmd_key,
                        "stage": st.get("stage"),
                        "actual_backend": st.get("actual_backend"),
                        "calls": st.get("calls"),
                        "accelerated_calls": st.get("accelerated_calls"),
                        "failures": st.get("failures"),
                        "fallback_count": st.get("fallback_count"),
                        "iterations": st.get("iterations"),
                        "wall_ms": st.get("wall_ms"),
                        "gpu_ms": st.get("gpu_ms"),
                        "pack_ms": st.get("pack_ms"),
                        "setup_ms": st.get("setup_ms"),
                        "solve_ms": st.get("solve_ms"),
                        "write_ms": st.get("write_ms"),
                        "upload_bytes": st.get("upload_bytes"),
                        "download_bytes": st.get("download_bytes"),
                        "reuse_hits": st.get("reuse_hits"),
                        "linear_solver": st.get("linear_solver"),
                        "reason": st.get("reason"),
                    })

    comparer_rows = []
    pose_rows = []
    for p in pairs:
        gb = p.get("gate_b") or {}
        ps = p.get("pose") or {}
        comparer_rows.append({
            "suite": p.get("suite"),
            "dataset": p.get("dataset"),
            "pair": p.get("pair"),
            "round": p.get("round"),
            "seed": p.get("seed"),
            "status": gb.get("status"),
            "alignment_error": gb.get("alignment_error"),
            "max_proj_center_error": gb.get("max_proj_center_error"),
            "num_rows": gb.get("num_rows"),
            "rot_median_deg": gb.get("rot_median_deg"),
            "rot_p95_deg": gb.get("rot_p95_deg"),
            "rot_max_deg": gb.get("rot_max_deg"),
            "pos_median_ref_units": gb.get("pos_median_ref_units"),
            "pos_p95_ref_units": gb.get("pos_p95_ref_units"),
            "pos_max_ref_units": gb.get("pos_max_ref_units"),
            "indep_common_images": ps.get("common_images"),
            "indep_retention_ratio": ps.get("retention_ratio"),
            "indep_center_rmse_rel_pct": (ps["center_rmse_over_radius"] * 100.0) if ps.get("center_rmse_over_radius") is not None else None,
            "indep_rot_p95_deg": ps.get("rot_p95_deg"),
            "common_obs_count": ps.get("common_obs_count"),
            "common_obs_retention": ps.get("common_obs_retention"),
            "errors_csv": gb.get("errors_csv"),
            "reason": gb.get("reason"),
        })
        # Also copy per-image rows if present
        pe_file = Path(gb["errors_csv"]).parent.parent / "pose_errors.csv" if gb.get("errors_csv") else None
        if pe_file and pe_file.is_file():
            with pe_file.open("r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    pose_rows.append({"suite": p.get("suite"), "dataset": p.get("dataset"), "pair": p.get("pair"), "round": p.get("round"), **row})

    write_csv(runs_dir / "runs.csv", list(runs_rows[0].keys()) if runs_rows else ["suite", "dataset", "group", "status"], runs_rows)
    write_csv(runs_dir / "ba_calls.csv", list(ba_rows[0].keys()) if ba_rows else ["suite", "dataset", "group", "stage", "calls"], ba_rows)
    write_csv(runs_dir / "quality.csv", list(quality_rows[0].keys()) if quality_rows else ["suite", "dataset", "group", "rmse_px"], quality_rows)
    write_csv(runs_dir / "official_analyzer.csv", list(analyzer_rows[0].keys()) if analyzer_rows else ["suite", "dataset", "group", "status"], analyzer_rows)
    write_csv(runs_dir / "official_comparer.csv", list(comparer_rows[0].keys()) if comparer_rows else ["suite", "dataset", "pair", "status"], comparer_rows)
    write_csv(runs_dir / "pose_errors.csv", list(pose_rows[0].keys()) if pose_rows else ["suite", "dataset", "pair", "round", "image_name"], pose_rows)

    # 2. Evaluate all dataset x suite cells
    ds_names = [d["name"] for d in cfg["datasets"]]
    evals: dict[str, dict[str, dict[str, Any]]] = {"t1": {}, "t2": {}, "t3": {}}
    for s in ("t1", "t2", "t3"):
        for d in ds_names:
            ur = [r for r in scored if r["suite"] == s and r["dataset"] == d and r["group"] == "U"]
            dr = [r for r in scored if r["suite"] == s and r["dataset"] == d and r["group"] == "D"]
            evals[s][d] = evaluate_dataset_suite(s, d, ur, dr, pairs, thresholds)

    t3_gm = geomean([evals["t3"][d].get("speedup") for d in ds_names])
    t2_gm = geomean([evals["t2"][d].get("speedup") for d in ds_names])
    t1_gm = geomean([evals["t1"][d].get("speedup") for d in ds_names])

    all_t3_pass = all(evals["t3"][d]["verdict"] == "PASS" for d in ds_names)
    all_t2_pass = all(evals["t2"][d]["verdict"] == "PASS" for d in ds_names)
    all_t1_pass = all(evals["t1"][d]["verdict"] == "PASS" for d in ds_names)
    any_fail = any(evals[s][d]["verdict"] == "FAIL" for s in ("t1", "t2", "t3") for d in ds_names)
    if any_fail:
        overall = "FAIL"
    elif all_t3_pass and all_t2_pass and all_t1_pass and (t3_gm is not None and t3_gm >= thresholds["speed"]["t3_geomean_min"]):
        overall = "PASS"
    else:
        overall = "INCONCLUSIVE"

    def fmt_pair(a: Any, b: Any, fmt: str = ".2f") -> str:
        if a is None or b is None:
            return "—"
        return f"{a:{fmt}} / {b:{fmt}}"

    # 3. summary.md
    lines = [
        "# cuMAP 多数据集增量式 SfM 验收报告（v1.1）",
        "",
        f"**总判定：{overall}**（范围仅限 COLMAP 增量式 SfM；GLOMAP/`global_mapper` 未修改、未纳入统计）",
        "",
        f"- 基线 U：`{env_info.get('upstream_binary', {}).get('path', '—')}`（SHA256 `{env_info.get('upstream_binary', {}).get('sha256', '')[:12]}`）",
        f"- 候选 D：`{env_info.get('candidate_binary', {}).get('path', '—')}`（SHA256 `{env_info.get('candidate_binary', {}).get('sha256', '')[:12]}`，开启 `--CuMap.mode strict --CuMap.stages ba_local,ba_global,pose`）",
        f"- 关闭加速 O：同一候选二进制，`--CuMap.mode off`（真正默认值）",
        f"- T3 几何平均加速比：`{f'{t3_gm:.3f}×' if t3_gm else '—'}`（门槛 ≥ {thresholds['speed']['t3_geomean_min']}×）",
        f"- T2 几何平均加速比：`{f'{t2_gm:.3f}×' if t2_gm else '—'}`（诊断门槛 ≥ {thresholds['speed']['t2_geomean_min']}×）",
        f"- T1 几何平均加速比：`{f'{t1_gm:.3f}×' if t1_gm else '—'}`",
        "",
        "## 各套件明细",
        "",
    ]
    for s, title in (("t3", "T3 端到端（照片 → 稀疏模型，主结论）"), ("t2", "T2 固定 database.db（重建核心）"), ("t1", "T1 固定初值独立 BA（求解器专项）")):
        lines.extend([
            f"### {title}",
            "",
            "| 数据集 | 样本 U/D | U 中位 (s) | D 中位 (s) | 加速比 | 节省 (s) | 注册 U/D | RMSE U/D (px) | cuNLS 命中 | 判定 / 备注 |",
            "|---|---|---:|---:|---:|---:|---|---|---:|---|",
        ])
        for d in ds_names:
            ev = evals[s][d]
            uv = ev.get("u_wall", {}).get("median")
            dv = ev.get("d_wall", {}).get("median")
            sp = f"{ev['speedup']:.3f}×" if ev.get("speedup") else "—"
            sv = f"{ev['saved_s']:.2f}" if ev.get("saved_s") is not None else "—"
            reg = fmt_pair(ev.get("u_reg", {}).get("median"), ev.get("d_reg", {}).get("median"), ".0f")
            rm = fmt_pair(ev.get("u_rmse", {}).get("median"), ev.get("d_rmse", {}).get("median"), ".4f")
            hit = f"{ev['cunls_accel']}/{ev['cunls_calls']}" if ev.get("cunls_calls") else "—"
            rs = "; ".join(ev.get("reasons") or []) or ev.get("reason", "")
            lines.append(f"| {d} | {ev['u_n']}/{ev['d_n']} | {f'{uv:.2f}' if uv else '—'} | {f'{dv:.2f}' if dv else '—'} | {sp} | {sv} | {reg} | {rm} | {hit} | {ev['verdict']} {rs} |")
        lines.append("")

    (runs_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")

    # 4. README_benchmark.md (exact template from v1.1 Section 7)
    rm_lines = [
        "> cuMAP 基于 COLMAP，当前的 cuNLS 加速工作聚焦增量式 SfM。GLOMAP 全局式重建流程未修改，也未纳入本次基准。表中的 Global BA 指增量式重建内部的全局光束法平差。",
        ">",
        "> cuMAP accelerates COLMAP’s incremental SfM pipeline with cuNLS. The GLOMAP global SfM pipeline is unchanged and excluded from these benchmarks. Global BA refers to bundle adjustment within incremental mapping.",
        "",
        "|Dataset|Images|Registered U/D|E2E U/D (s)|E2E speedup|Mapper speedup|RMSE U/D (px)|Peak VRAM U/D (MiB)|Verdict|",
        "|---|---:|---|---|---|---|---|---|---|",
    ]
    for ds in cfg["datasets"]:
        d = ds["name"]
        e3 = evals["t3"][d]
        e2 = evals["t2"][d]
        reg = fmt_pair(e3.get("u_reg", {}).get("median"), e3.get("d_reg", {}).get("median"), ".0f")
        e2e = fmt_pair(e3.get("u_wall", {}).get("median"), e3.get("d_wall", {}).get("median"), ".2f")
        e2e_sp = f"{e3['speedup']:.2f}x" if e3.get("speedup") else "—"
        m_sp = f"{e2['speedup']:.2f}x" if e2.get("speedup") else "—"
        rmse_s = fmt_pair(e3.get("u_rmse", {}).get("median"), e3.get("d_rmse", {}).get("median"), ".4f")
        vram_s = fmt_pair(e3.get("u_vram", {}).get("median"), e3.get("d_vram", {}).get("median"), ".0f")
        rm_lines.append(f"|{ds['display']}|{ds['expected_images']}|{reg}|{e2e}|{e2e_sp}|{m_sp}|{rmse_s}|{vram_s}|{e3['verdict']}|")
    rm_lines.extend([
        "",
        f"- 基线提交：`{env_info.get('upstream_commit', '3efac24')}`；cuNLS：`{env_info.get('cunls_head', '—')}`；硬件：`{env_info.get('gpu', '—')}` / `{env_info.get('cpu', '—')}`",
        "- 匹配协议：`exhaustive_matcher`（CUDA），`SIMPLE_RADIAL`，单相机，`max_image_size=3200`，`max_num_features=8192`，种子 `42..46`，每组 1 次预热 + 5 次交替正式轮。",
        "- E2E 计时边界：从 `feature_extractor` 启动前至 `mapper` 模型写盘退出（含启动、DB 读写与传输）；事后 `model_analyzer`/`model_comparer` 验证不计入。",
        "- 注：共享底层代码（如 `SolveSession`）理论上也会被 `global_mapper` 的 `ba_global` 调用，本轮未验证 `global_mapper`，不作行为完全一致的保证。",
    ])
    (runs_dir / "README_benchmark.md").write_text("\n".join(rm_lines) + "\n", encoding="utf-8")

    # 5. Offline report.html (with "COLMAP 官方质量检查" tab)
    def table_rows(s: str) -> str:
        out = []
        for ds in cfg["datasets"]:
            d = ds["name"]
            ev = evals[s][d]
            uv = ev.get("u_wall", {}).get("median")
            dv = ev.get("d_wall", {}).get("median")
            sp = f"{ev['speedup']:.3f}×" if ev.get("speedup") else "—"
            out.append(
                f"<tr><td>{html.escape(ds['display'])}</td><td>{ev['u_n']}/{ev['d_n']}</td>"
                f"<td>{f'{uv:.2f}' if uv else '—'}</td><td>{f'{dv:.2f}' if dv else '—'}</td>"
                f"<td><b>{sp}</b></td><td>{fmt_pair(ev.get('u_reg',{}).get('median'), ev.get('d_reg',{}).get('median'), '.0f')}</td>"
                f"<td>{fmt_pair(ev.get('u_rmse',{}).get('median'), ev.get('d_rmse',{}).get('median'), '.4f')}</td>"
                f"<td>{fmt_pair(ev.get('u_vram',{}).get('median'), ev.get('d_vram',{}).get('median'), '.0f')}</td>"
                f"<td class='v-{ev['verdict'].lower()}'>{ev['verdict']}</td></tr>"
            )
        return "\n".join(out)

    comp_html = []
    for r in comparer_rows:
        rp95 = f"{r['rot_p95_deg']:.4f}" if r.get("rot_p95_deg") is not None else "—"
        pp95 = f"{r['pos_p95_ref_units']:.5f}" if r.get("pos_p95_ref_units") is not None else "—"
        crm = f"{r['indep_center_rmse_rel_pct']:.4f}%" if r.get("indep_center_rmse_rel_pct") is not None else "—"
        comp_html.append(
            f"<tr><td>{r['suite']}</td><td>{r['dataset']}</td><td>{r['pair']}</td><td>{r['round']}</td>"
            f"<td>{r['alignment_error']}</td><td>{r['num_rows']}</td>"
            f"<td>{rp95}</td><td>{pp95}</td><td>{crm}</td><td>{r['status']}</td></tr>"
        )

    doc = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>cuMAP 多数据集增量式 SfM 验收报告 v1.1</title>
<style>
body{{font-family:system-ui,-apple-system,sans-serif;margin:0;padding:24px;background:#f7f8fa;color:#1b2430}}
h1,h2{{margin:0 0 12px}}.cards{{display:flex;gap:12px;flex-wrap:wrap;margin:16px 0}}
.card{{background:#fff;border:1px solid #dde2e8;border-radius:10px;padding:14px 18px;min-width:180px}}
.card .k{{font-size:12px;color:#5f6b7a}}.card .v{{font-size:22px;font-weight:700;margin-top:4px}}
.tabs button{{padding:8px 14px;border:1px solid #cfd6df;background:#fff;border-radius:6px;cursor:pointer;margin-right:6px}}
.tabs button.active{{background:#1b6ef3;color:#fff;border-color:#1b6ef3}}
.panel{{display:none;background:#fff;border:1px solid #dde2e8;border-radius:10px;padding:16px;margin-top:12px;overflow-x:auto}}
.panel.active{{display:block}}
table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{border-bottom:1px solid #edf0f4;padding:8px 10px;text-align:left}}
th{{background:#f2f5f9}}.v-pass{{color:#0f7b3e;font-weight:700}}.v-fail{{color:#c52828;font-weight:700}}.v-inconclusive{{color:#9a6700;font-weight:700}}
</style></head><body>
<h1>cuMAP 多数据集增量式 SfM 验收报告（v1.1）</h1>
<p>范围仅限 COLMAP 增量式 SfM；GLOMAP/global_mapper 未修改、未纳入统计。硬件：{html.escape(str(env_info.get('gpu','—')))} / {html.escape(str(env_info.get('cpu','—')))}</p>
<div class="cards">
  <div class="card"><div class="k">总判定</div><div class="v v-{overall.lower()}">{overall}</div></div>
  <div class="card"><div class="k">T3 几何平均加速比</div><div class="v">{f'{t3_gm:.3f}×' if t3_gm else '—'}</div></div>
  <div class="card"><div class="k">T2 几何平均加速比</div><div class="v">{f'{t2_gm:.3f}×' if t2_gm else '—'}</div></div>
  <div class="card"><div class="k">T1 几何平均加速比</div><div class="v">{f'{t1_gm:.3f}×' if t1_gm else '—'}</div></div>
</div>
<div class="tabs">
  <button class="active" onclick="showTab('summary',this)">速度与质量总览</button>
  <button onclick="showTab('official',this)">COLMAP 官方质量检查</button>
</div>
<div id="summary" class="panel active">
  <h2>T3 端到端（照片 → 稀疏模型，主结论）</h2>
  <table><tr><th>数据集</th><th>样本 U/D</th><th>U (s)</th><th>D (s)</th><th>加速比</th><th>注册 U/D</th><th>RMSE U/D (px)</th><th>峰值显存 U/D (MiB)</th><th>判定</th></tr>{table_rows('t3')}</table>
  <h2 style="margin-top:20px">T2 固定 database.db（重建核心）</h2>
  <table><tr><th>数据集</th><th>样本 U/D</th><th>U (s)</th><th>D (s)</th><th>加速比</th><th>注册 U/D</th><th>RMSE U/D (px)</th><th>峰值显存 U/D (MiB)</th><th>判定</th></tr>{table_rows('t2')}</table>
  <h2 style="margin-top:20px">T1 固定初值独立 BA（求解器专项）</h2>
  <table><tr><th>数据集</th><th>样本 U/D</th><th>U (s)</th><th>D (s)</th><th>加速比</th><th>注册 U/D</th><th>RMSE U/D (px)</th><th>峰值显存 U/D (MiB)</th><th>判定</th></tr>{table_rows('t1')}</table>
</div>
<div id="official" class="panel">
  <h2>关卡 B：原版 COLMAP model_comparer（input_path1=D, input_path2=U）</h2>
  <table><tr><th>套件</th><th>数据集</th><th>配对</th><th>轮次</th><th>对齐方式</th><th>共同图数</th><th>Rot P95 (°)</th><th>Pos P95</th><th>独立 Sim(3) RMSE</th><th>状态</th></tr>{''.join(comp_html)}</table>
  <p style="margin-top:12px;font-size:12px;color:#5f6b7a">原始数据：official_analyzer.csv、official_comparer.csv、runs.csv、ba_calls.csv、quality.csv、pose_errors.csv。</p>
</div>
<script>function showTab(id,btn){{document.querySelectorAll('.panel').forEach(p=>p.classList.remove('active'));document.querySelectorAll('.tabs button').forEach(b=>b.classList.remove('active'));document.getElementById(id).classList.add('active');btn.classList.add('active');}}</script>
</body></html>"""
    (runs_dir / "report.html").write_text(doc, encoding="utf-8")

    # Save snapshot of thresholds & benchmark config in runs_dir
    print(f"[report] overall={overall} | T3_geomean={t3_gm} | T2_geomean={t2_gm} | T1_geomean={t1_gm}", flush=True)
    return 0 if overall == "PASS" else 1
