# SPDX-License-Identifier: BSD-3-Clause
"""Benchmark runner with 200ms resource sampling, alternating order, and strict resume."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import psutil

from quality import (
    compute_pose_metrics,
    run_gate_a,
    run_gate_b,
    strip_private,
    write_pose_errors_csv,
)

_PROFILE_MAPPER_RE = re.compile(
    r"\[PROFILE-MAPPER\]\s+global_iters=(\d+)\s+g_retri=([\d.]+)s\s+g_complete_merge=([\d.]+)s\s+"
    r"g_ba=([\d.]+)s\s+g_filter=([\d.]+)s\s+\|\s+local_calls=(\d+)\s+l_ba=([\d.]+)s\s+"
    r"l_merge_complete=([\d.]+)s\s+l_filter=([\d.]+)s\s+\|\s+reg_pnp=([\d.]+)s\s+"
    r"\(gpu_hits=(\d+)\s+cpu_fb=(\d+)\)"
)
_CERES_REPORT_RE = re.compile(
    r"Ceres Solver Report:\s+Iterations:\s+(\d+),\s+Initial cost:\s+([^,]+),\s+Final cost:\s+([^,]+),\s+Termination:\s+(\S+)"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class ResourceMonitor:
    """Background 200ms sampler for process-tree RSS and NVIDIA GPU telemetry."""

    def __init__(self, interval_ms: int = 200) -> None:
        self.interval_s = max(0.05, interval_ms / 1000.0)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._pid: int | None = None
        self.peak_ram_mib = 0.0
        self.peak_vram_mib = 0.0
        self.gpu_util_samples: list[float] = []
        self.gpu_temp_max = 0.0
        self.gpu_clock_max = 0.0
        self.sample_count = 0

    def start(self, pid: int) -> None:
        self._pid = pid
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        return {
            "sample_interval_ms": int(self.interval_s * 1000),
            "sample_count": self.sample_count,
            "peak_ram_mib": round(self.peak_ram_mib, 2),
            "peak_vram_mib": round(self.peak_vram_mib, 2),
            "mean_gpu_util_pct": round(sum(self.gpu_util_samples) / len(self.gpu_util_samples), 2) if self.gpu_util_samples else None,
            "max_gpu_util_pct": round(max(self.gpu_util_samples), 2) if self.gpu_util_samples else None,
            "max_gpu_temp_c": self.gpu_temp_max if self.sample_count else None,
            "max_gpu_clock_mhz": self.gpu_clock_max if self.sample_count else None,
            "note": "200ms polling peak may miss brief sub-interval spikes",
        }

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.sample_count += 1
            if self._pid is not None:
                try:
                    proc = psutil.Process(self._pid)
                    rss = proc.memory_info().rss
                    for child in proc.children(recursive=True):
                        try:
                            rss += child.memory_info().rss
                        except psutil.Error:
                            pass
                    self.peak_ram_mib = max(self.peak_ram_mib, rss / (1024 * 1024))
                except psutil.Error:
                    pass
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,temperature.gpu,clocks.sm", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=1.5,
                )
                if out.returncode == 0 and out.stdout.strip():
                    parts = [p.strip() for p in out.stdout.strip().splitlines()[0].split(",")]
                    if len(parts) >= 4:
                        self.peak_vram_mib = max(self.peak_vram_mib, float(parts[0]))
                        self.gpu_util_samples.append(float(parts[1]))
                        self.gpu_temp_max = max(self.gpu_temp_max, float(parts[2]))
                        self.gpu_clock_max = max(self.gpu_clock_max, float(parts[3]))
            except Exception:
                pass
            self._stop.wait(self.interval_s)


def run_monitored(cmd: list[str], env: dict[str, str], timeout: int, sample_ms: int, stdout_path: Path, stderr_path: Path) -> dict[str, Any]:
    t0 = time.monotonic()
    timed_out = False
    mon = ResourceMonitor(sample_ms)
    with stdout_path.open("w", encoding="utf-8", errors="replace") as f_out, stderr_path.open("w", encoding="utf-8", errors="replace") as f_err:
        proc = subprocess.Popen(cmd, stdout=f_out, stderr=f_err, env=env)
        mon.start(proc.pid)
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            proc.kill()
            rc = -9
            proc.wait()
    wall_s = time.monotonic() - t0
    resources = mon.stop()
    return {
        "cmd": cmd,
        "exit_code": rc,
        "timed_out": timed_out,
        "wall_seconds": round(wall_s, 4),
        "resources": resources,
    }


def parse_mapper_logs(stderr_text: str) -> dict[str, Any]:
    info: dict[str, Any] = {}
    m = _PROFILE_MAPPER_RE.search(stderr_text)
    if m:
        info["profile_mapper"] = {
            "global_iters": int(m.group(1)),
            "g_retri_s": float(m.group(2)),
            "g_complete_merge_s": float(m.group(3)),
            "g_ba_s": float(m.group(4)),
            "g_filter_s": float(m.group(5)),
            "local_calls": int(m.group(6)),
            "l_ba_s": float(m.group(7)),
            "l_merge_complete_s": float(m.group(8)),
            "l_filter_s": float(m.group(9)),
            "reg_pnp_s": float(m.group(10)),
            "pnp_gpu_hits": int(m.group(11)),
            "pnp_cpu_fb": int(m.group(12)),
        }
    ceres_reports = []
    for cm in _CERES_REPORT_RE.finditer(stderr_text):
        ceres_reports.append({
            "iterations": int(cm.group(1)),
            "initial_cost": float(cm.group(2)),
            "final_cost": float(cm.group(3)),
            "termination": cm.group(4),
        })
    if ceres_reports:
        info["ceres_reports"] = ceres_reports
    if "out of memory" in stderr_text.lower() or "oom" in stderr_text.lower():
        info["oom_detected"] = True
    return info


def build_group_args(cfg: dict[str, Any], group: str, cmd_name: str, report_path: Path | None) -> tuple[str, list[str]]:
    g = cfg["groups"][group]
    exe = cfg["paths"][g["exe_key"]]
    extra = list(g["extra_args"].get(cmd_name, []))
    if g["is_candidate"] and report_path is not None:
        extra.extend(["--CuMap.report", str(report_path)])
    return exe, extra


def load_cumap_report(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def make_run_record(
    suite: str,
    dataset: str,
    group: str,
    round_idx: int,
    seed: int,
    is_warmup: bool,
    run_dir: Path,
    exe_sha: str,
    input_sha: str,
) -> dict[str, Any]:
    return {
        "suite": suite,
        "dataset": dataset,
        "group": group,
        "round": round_idx,
        "seed": seed,
        "warmup": is_warmup,
        "run_dir": str(run_dir),
        "exe_sha256": exe_sha,
        "input_sha256": input_sha,
        "status": "PENDING",
    }


def is_resumable(result_json: Path, exe_sha: str, input_sha: str, seed: int) -> bool:
    if not result_json.is_file():
        return False
    try:
        rec = json.loads(result_json.read_text(encoding="utf-8"))
    except Exception:
        return False
    return (
        rec.get("status") == "OK"
        and rec.get("exe_sha256") == exe_sha
        and rec.get("input_sha256") == input_sha
        and rec.get("seed") == seed
        and rec.get("gate_a", {}).get("status") == "PASS"
    )


def execute_single(
    cfg: dict[str, Any],
    manifest_ds: dict[str, Any],
    suite: str,
    group: str,
    round_idx: int,
    seed: int,
    is_warmup: bool,
    resume: bool,
    exe_shas: dict[str, str],
) -> dict[str, Any]:
    ds_name = manifest_ds["name"]
    runs_dir = Path(cfg["paths"]["runs_dir"])
    tag = f"warmup_{round_idx}" if is_warmup else f"r{round_idx:02d}_s{seed}"
    run_dir = runs_dir / "trials" / suite / ds_name / group / tag
    result_path = run_dir / "result.json"

    g_exe_key = cfg["groups"][group]["exe_key"]
    exe_sha = exe_shas[g_exe_key]
    if suite == "t1":
        input_sha = manifest_ds["t1_snapshot"]["points3D_sha256"]
    elif suite == "t2":
        input_sha = manifest_ds["t2_snapshot"]["db_sha256"]
    else:
        input_sha = manifest_ds["paths_sha256"]

    if resume and not is_warmup and is_resumable(result_path, exe_sha, input_sha, seed):
        print(f"[resume] reusing {suite}/{ds_name}/{group}/{tag}", flush=True)
        return json.loads(result_path.read_text(encoding="utf-8"))

    if run_dir.exists():
        # Never overwrite prior evidence silently: archive old directory.
        bak = run_dir.with_name(run_dir.name + f".bak-{int(time.time())}")
        run_dir.rename(bak)
    run_dir.mkdir(parents=True, exist_ok=True)
    model_dir = run_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)

    rt = cfg["runtime"]
    env = os.environ.copy()
    env.update(rt["env"])
    sample_ms = rt["sample_interval_ms"]
    rec = make_run_record(suite, ds_name, group, round_idx, seed, is_warmup, run_dir, exe_sha, input_sha)
    commands = []
    reports: dict[str, Any] = {}
    phase_s: dict[str, float | None] = {
        "feature_extraction_s": None,
        "matching_s": None,
        "mapper_s": None,
        "ba_s": None,
    }
    peak_ram = 0.0
    peak_vram = 0.0
    gpu_utils: list[float] = []
    total_wall = 0.0
    oom = False
    timed_out = False
    last_rc = 0
    log_info: dict[str, Any] = {}

    if suite == "t1":
        t1 = manifest_ds["t1_snapshot"]
        report_p = run_dir / "ba_report.json"
        exe, extra = build_group_args(cfg, group, "bundle_adjuster", report_p)
        cmd = [
            exe, "bundle_adjuster",
            "--input_path", t1["model_dir"],
            "--output_path", str(model_dir),
            "--BundleAdjustmentCeres.max_num_iterations", str(t1["max_num_iterations"]),
            "--default_random_seed", str(seed),
            *extra,
        ]
        print(f"[run] {suite} {ds_name} {group} {tag}...", flush=True)
        res = run_monitored(cmd, env, rt["timeout_seconds"]["bundle_adjuster"], sample_ms, run_dir / "ba.stdout.log", run_dir / "ba.stderr.log")
        commands.append(res)
        last_rc = res["exit_code"]
        timed_out = res["timed_out"]
        total_wall = res["wall_seconds"]
        phase_s["ba_s"] = total_wall
        peak_ram = res["resources"]["peak_ram_mib"]
        peak_vram = res["resources"]["peak_vram_mib"]
        if res["resources"]["mean_gpu_util_pct"] is not None:
            gpu_utils.append(res["resources"]["mean_gpu_util_pct"])
        err_txt = (run_dir / "ba.stderr.log").read_text(encoding="utf-8", errors="replace")
        log_info = parse_mapper_logs(err_txt)
        oom = bool(log_info.get("oom_detected"))
        rp = load_cumap_report(report_p)
        if rp:
            reports["bundle_adjuster"] = rp

    elif suite == "t2":
        db_copy = run_dir / "database.db"
        shutil.copy2(manifest_ds["t2_snapshot"]["db_path"], db_copy)
        report_p = run_dir / "mapper_report.json"
        exe, extra = build_group_args(cfg, group, "mapper", report_p)
        cmd = [
            exe, "mapper",
            "--database_path", str(db_copy),
            "--image_path", manifest_ds["images_dir"],
            "--output_path", str(model_dir),
            "--Mapper.random_seed", str(seed),
            "--Mapper.num_threads", str(rt["num_threads"]),
            *extra,
        ]
        print(f"[run] {suite} {ds_name} {group} {tag}...", flush=True)
        res = run_monitored(cmd, env, rt["timeout_seconds"]["mapper"], sample_ms, run_dir / "mapper.stdout.log", run_dir / "mapper.stderr.log")
        commands.append(res)
        last_rc = res["exit_code"]
        timed_out = res["timed_out"]
        total_wall = res["wall_seconds"]
        phase_s["mapper_s"] = total_wall
        peak_ram = res["resources"]["peak_ram_mib"]
        peak_vram = res["resources"]["peak_vram_mib"]
        if res["resources"]["mean_gpu_util_pct"] is not None:
            gpu_utils.append(res["resources"]["mean_gpu_util_pct"])
        err_txt = (run_dir / "mapper.stderr.log").read_text(encoding="utf-8", errors="replace")
        log_info = parse_mapper_logs(err_txt)
        oom = bool(log_info.get("oom_detected"))
        rp = load_cumap_report(report_p)
        if rp:
            reports["mapper"] = rp

    elif suite == "t3":
        db_fresh = run_dir / "database.db"
        mcfg = cfg["matching"]
        t_start = time.monotonic()

        ext_rep = run_dir / "extract_report.json"
        ext_exe, ext_extra = build_group_args(cfg, group, "feature_extractor", ext_rep)
        ext_cmd = [
            ext_exe, "feature_extractor",
            "--database_path", str(db_fresh),
            "--image_path", manifest_ds["images_dir"],
            "--ImageReader.camera_model", str(mcfg["camera_model"]),
            "--ImageReader.camera_mode", "SINGLE" if mcfg["single_camera"] else "AUTO",
            "--FeatureExtraction.max_image_size", str(mcfg["sift_max_image_size"]),
            "--SiftExtraction.max_num_features", str(mcfg["sift_max_num_features"]),
            "--FeatureExtraction.num_threads", str(rt["num_threads"]),
            "--FeatureExtraction.use_gpu", "1",
            "--default_random_seed", str(seed),
            *ext_extra,
        ]
        print(f"[run] {suite} {ds_name} {group} {tag} (extract -> match -> mapper)...", flush=True)
        r1 = run_monitored(ext_cmd, env, rt["timeout_seconds"]["feature_extractor"], sample_ms, run_dir / "extract.stdout.log", run_dir / "extract.stderr.log")
        commands.append(r1)
        phase_s["feature_extraction_s"] = r1["wall_seconds"]
        peak_ram = max(peak_ram, r1["resources"]["peak_ram_mib"])
        peak_vram = max(peak_vram, r1["resources"]["peak_vram_mib"])
        if r1["resources"]["mean_gpu_util_pct"] is not None:
            gpu_utils.append(r1["resources"]["mean_gpu_util_pct"])
        last_rc = r1["exit_code"]
        timed_out = r1["timed_out"]

        if last_rc == 0:
            mat_rep = run_dir / "match_report.json"
            mat_exe, mat_extra = build_group_args(cfg, group, "exhaustive_matcher", mat_rep)
            mat_cmd = [
                mat_exe, "exhaustive_matcher",
                "--database_path", str(db_fresh),
                "--FeatureMatching.num_threads", str(rt["num_threads"]),
                "--FeatureMatching.use_gpu", "1",
                "--default_random_seed", str(seed),
                *mat_extra,
            ]
            r2 = run_monitored(mat_cmd, env, rt["timeout_seconds"]["exhaustive_matcher"], sample_ms, run_dir / "match.stdout.log", run_dir / "match.stderr.log")
            commands.append(r2)
            phase_s["matching_s"] = r2["wall_seconds"]
            peak_ram = max(peak_ram, r2["resources"]["peak_ram_mib"])
            peak_vram = max(peak_vram, r2["resources"]["peak_vram_mib"])
            if r2["resources"]["mean_gpu_util_pct"] is not None:
                gpu_utils.append(r2["resources"]["mean_gpu_util_pct"])
            last_rc = r2["exit_code"]
            timed_out = timed_out or r2["timed_out"]

        if last_rc == 0:
            map_rep = run_dir / "mapper_report.json"
            map_exe, map_extra = build_group_args(cfg, group, "mapper", map_rep)
            map_cmd = [
                map_exe, "mapper",
                "--database_path", str(db_fresh),
                "--image_path", manifest_ds["images_dir"],
                "--output_path", str(model_dir),
                "--Mapper.random_seed", str(seed),
                "--Mapper.num_threads", str(rt["num_threads"]),
                *map_extra,
            ]
            r3 = run_monitored(map_cmd, env, rt["timeout_seconds"]["mapper"], sample_ms, run_dir / "mapper.stdout.log", run_dir / "mapper.stderr.log")
            commands.append(r3)
            phase_s["mapper_s"] = r3["wall_seconds"]
            peak_ram = max(peak_ram, r3["resources"]["peak_ram_mib"])
            peak_vram = max(peak_vram, r3["resources"]["peak_vram_mib"])
            if r3["resources"]["mean_gpu_util_pct"] is not None:
                gpu_utils.append(r3["resources"]["mean_gpu_util_pct"])
            last_rc = r3["exit_code"]
            timed_out = timed_out or r3["timed_out"]
            err_txt = (run_dir / "mapper.stderr.log").read_text(encoding="utf-8", errors="replace")
            log_info = parse_mapper_logs(err_txt)
            oom = bool(log_info.get("oom_detected"))
            rp = load_cumap_report(map_rep)
            if rp:
                reports["mapper"] = rp
        total_wall = round(time.monotonic() - t_start, 4)

    # Gate A (outside performance timing!)
    gate_a = {"status": "SKIP"}
    if last_rc == 0 and not timed_out:
        gate_a = run_gate_a(
            Path(cfg["paths"]["upstream_exe"]),
            model_dir,
            run_dir / "check" / group,
            input_image_count=manifest_ds["expected_images"],
            timeout=rt["timeout_seconds"]["model_analyzer"],
        )
        # Strip heavy private numpy dicts before saving result.json
        for sm in gate_a.get("submodels", []):
            if "independent" in sm:
                sm["independent"] = strip_private(sm["independent"])
        if gate_a.get("primary") and "independent" in gate_a["primary"]:
            gate_a["primary"] = {
                **gate_a["primary"],
                "independent": strip_private(gate_a["primary"]["independent"]),
            }

    status = "OK" if (last_rc == 0 and not timed_out and gate_a["status"] == "PASS") else "FAIL"
    rec.update({
        "status": status,
        "exit_code": last_rc,
        "timed_out": timed_out,
        "oom": oom,
        "wall_seconds": total_wall,
        "phases": phase_s,
        "peak_ram_mib": round(peak_ram, 2),
        "peak_vram_mib": round(peak_vram, 2),
        "mean_gpu_util_pct": round(sum(gpu_utils) / len(gpu_utils), 2) if gpu_utils else None,
        "commands": commands,
        "reports": reports,
        "log_info": log_info,
        "gate_a": gate_a,
    })
    result_path.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[done] {suite}/{ds_name}/{group}/{tag}: status={status} wall={total_wall:.3f}s vram={peak_vram:.0f}MiB", flush=True)
    return rec


def run_pair_gate_b(
    cfg: dict[str, Any],
    thresholds: dict[str, Any],
    suite: str,
    ds_name: str,
    round_idx: int,
    seed: int,
    cand_group: str,
    ref_group: str,
    cand_rec: dict[str, Any],
    ref_rec: dict[str, Any],
    self_check: bool = False,
) -> dict[str, Any]:
    """Run Gate B (model_comparer) + independent pose metrics for a paired round."""
    from quality import independent_evaluate

    runs_dir = Path(cfg["paths"]["runs_dir"])
    pair_label = f"{ref_group}_vs_{ref_group}" if self_check else f"{cand_group}_vs_{ref_group}"
    out_dir = runs_dir / "checks" / suite / ds_name / pair_label / f"r{round_idx:02d}_s{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    c_prim = cand_rec.get("gate_a", {}).get("primary")
    r_prim = ref_rec.get("gate_a", {}).get("primary")
    if not c_prim or not r_prim:
        res = {"status": "INCONCLUSIVE", "reason": "missing primary model for Gate B"}
        (out_dir / "pair_quality.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        return res

    c_dir = Path(c_prim["model_dir"])
    r_dir = Path(r_prim["model_dir"])
    r_indep = independent_evaluate(r_dir)
    c_indep = independent_evaluate(c_dir)
    pose_stats = compute_pose_metrics(r_indep, c_indep, check_common_obs=(suite in ("t1", "t2")))
    if "per_image" in pose_stats:
        write_pose_errors_csv(out_dir / "pose_errors.csv", pose_stats["per_image"])

    comp_cfg = thresholds["comparer"]
    align_mode = "proj_center" if suite == "t3" else "reprojection"
    max_pc_err = None
    if align_mode == "proj_center" and pose_stats.get("ref_rms_radius"):
        max_pc_err = comp_cfg["t3_max_proj_center_radius_frac"] * pose_stats["ref_rms_radius"]

    gate_b = run_gate_b(
        Path(cfg["paths"]["upstream_exe"]),
        c_dir,
        r_dir,
        out_dir / "comparer",
        alignment_error=align_mode,
        max_proj_center_error=max_pc_err,
        min_inlier_observations=comp_cfg["min_inlier_observations"],
        max_reproj_error=comp_cfg["max_reproj_error"],
        expected_common_images=pose_stats.get("common_images"),
        timeout=cfg["runtime"]["timeout_seconds"]["model_comparer"],
    )

    slim_pose = {k: v for k, v in pose_stats.items() if k not in ("per_image", "ref_centers", "cand_centers_aligned", "image_names")}
    bundle = {
        "suite": suite,
        "dataset": ds_name,
        "round": round_idx,
        "seed": seed,
        "pair": pair_label,
        "cand_model": str(c_dir),
        "ref_model": str(r_dir),
        "gate_b": gate_b,
        "pose": slim_pose,
        "status": "PASS" if (gate_b["status"] == "PASS" and pose_stats.get("status") == "PASS") else "INCONCLUSIVE",
    }
    (out_dir / "pair_quality.json").write_text(json.dumps(bundle, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    # Save small overlay JSON for HTML trajectory plot
    if "ref_centers" in pose_stats:
        overlay = {
            "image_names": pose_stats["image_names"],
            "ref_centers": pose_stats["ref_centers"],
            "cand_centers_aligned": pose_stats["cand_centers_aligned"],
        }
        (out_dir / "trajectory_overlay.json").write_text(json.dumps(overlay) + "\n", encoding="utf-8")
    return bundle


def run_suite(
    cfg: dict[str, Any],
    thresholds: dict[str, Any],
    manifest: dict[str, Any],
    suites: list[str],
    datasets: list[str],
    groups: list[str],
    repeat: int,
    warmup: int,
    resume: bool,
) -> None:
    exe_shas = {
        "upstream_exe": sha256_file(Path(cfg["paths"]["upstream_exe"])),
        "candidate_exe": sha256_file(Path(cfg["paths"]["candidate_exe"])),
    }
    seeds = cfg["runtime"]["seeds"]
    for ds_name in datasets:
        ds = manifest["datasets"].get(ds_name)
        if not ds or ds.get("status") != "OK":
            print(f"[SKIP] dataset {ds_name} not ready", flush=True)
            continue
        for suite in suites:
            print(f"\n=== Suite {suite.upper()} | Dataset {ds['display']} | Groups {groups} | Repeat {repeat} ===", flush=True)
            # Warmup (not counted in summary)
            for w in range(warmup):
                for g in groups:
                    execute_single(cfg, ds, suite, g, w, seeds[0], is_warmup=True, resume=False, exe_shas=exe_shas)
            # Scored rounds with alternating order (U->D, D->U, ...)
            for r in range(repeat):
                seed = seeds[r % len(seeds)]
                order = list(groups) if (r % 2 == 0) else list(reversed(groups))
                round_recs: dict[str, dict[str, Any]] = {}
                for g in order:
                    round_recs[g] = execute_single(cfg, ds, suite, g, r, seed, is_warmup=False, resume=resume, exe_shas=exe_shas)
                if "U" in round_recs and round_recs["U"]["status"] == "OK":
                    if r == 0:
                        run_pair_gate_b(cfg, thresholds, suite, ds_name, r, seed, "U", "U", round_recs["U"], round_recs["U"], self_check=True)
                    for g in groups:
                        if g != "U" and g in round_recs and round_recs[g]["status"] == "OK":
                            run_pair_gate_b(cfg, thresholds, suite, ds_name, r, seed, g, "U", round_recs[g], round_recs["U"])
