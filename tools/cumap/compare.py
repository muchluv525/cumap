# SPDX-License-Identifier: BSD-3-Clause
"""Summarize per-trial timing, coverage and quality independently."""

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

from bench import check_strict
from fixtures import dump
from metrics import common

REFERENCE = ("baseline", "gpu", "ceres_cpu", "ceres_gpu", "caspar")


def coverage(row):
    components = row.get("components", [])
    names = row.get("all_registered_names")
    if len(components) > 1 and (
        names is None or "unique_observations" not in row
    ):
        return None, None
    return set(names or row["registered_names"].values()), row.get(
        "unique_observations", row["observations"]
    )


def quality(base, row, reference_dir, run_dir):
    if (
        base["dataset_hash"] != row["dataset_hash"]
        or base["device"] != row["device"]
        or any(
            base.get(k) != row.get(k)
            for k in ("seed", "fixed_intrinsics", "pipeline", "start")
        )
    ):
        raise ValueError("reference and candidate inputs or hardware differ")
    names = set(row["registered_names"].values())
    ref_names = set(base["registered_names"].values())
    all_names, all_obs = coverage(row)
    all_ref, ref_obs = coverage(base)
    result = {
        "missing_images": sorted(ref_names - names),
        "new_images": sorted(names - ref_names),
        "registration_ratio": len(names & ref_names) / len(ref_names),
        "observation_ratio": row["observations"] / base["observations"],
        "rmse_delta_px": row["rmse_px"] - base["rmse_px"],
        "same_observation_set": row["observation_hash"]
        == base["observation_hash"],
    }
    if all_ref and all_names:
        result.update(
            all_registration_ratio=len(all_names & all_ref) / len(all_ref),
            all_missing_images=sorted(all_ref - all_names),
            all_new_images=sorted(all_names - all_ref),
            component_observation_ratio=all_obs / ref_obs,
        )
    if (
        result["same_observation_set"]
        and row["registered_names"] == base["registered_names"]
    ):
        result.update(
            common_observations=row["observations"],
            common_reference_rmse_px=base["rmse_px"],
            common_candidate_rmse_px=row["rmse_px"],
        )
    else:
        result.update(
            common(
                base,
                row,
                reference_dir / base["obs_file"],
                run_dir / row["obs_file"],
            )
        )
    if row["pipeline"] == "ba":
        same = row["camera_params"] == base["camera_params"]
        result["same_intrinsics_as_reference"] = same
        result["quality_pass"] = (
            result["same_observation_set"]
            and row["registered_names"] == base["registered_names"]
            and result["registration_ratio"] == 1
            and result["rmse_delta_px"] <= max(0.01, 0.02 * base["rmse_px"])
            and (not row["fixed_intrinsics"] or same)
        )
    else:
        result["quality_pass"] = (
            result["registration_ratio"] >= 0.99
            and result["observation_ratio"] >= 0.98
            and result.get("all_registration_ratio", 0) >= 0.99
            and result.get("component_observation_ratio", 0) >= 0.98
        )
    return result


def write_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: json.dumps(v, ensure_ascii=False)
                    if isinstance(v, (list, dict))
                    else v
                    for k, v in row.items()
                }
            )


def interval(values):
    if not values:
        return "—"
    if len(values) == 1:
        return f"{values[0]:.4f}"
    a = f"{min(values):.4f}–{max(values):.4f}"
    return f"{statistics.median(values):.4f} [{a}]" if len(values) >= 5 else a


def summary(rows):
    valid = [r for r in rows if r["status"] == "OK"]
    complete = [coverage(r) for r in valid]
    known = bool(valid) and all(names for names, _ in complete)
    times = [r["wall_ms"] / 1000 for r in valid]
    passed = [r for r in valid if r.get("quality_pass")]
    failed = sum(r["status"] == "FAIL" for r in rows)
    skipped = sum(r["status"] == "SKIP" for r in rows)
    checked = sum("quality_pass" in r for r in valid)
    measured = [r for r in valid if r["calls"] is not None]
    selected = [
        s for r in measured for s in r.get("stages", []) if s.get("selected")
    ]
    all_calls = sum(s["calls"] for s in selected)
    accelerated = sum(s.get("accelerated_calls", 0) for s in selected)
    return {
        "valid": len(valid),
        "failed": failed,
        "skipped": skipped,
        "failure_rate": failed / (failed + len(valid))
        if failed + len(valid)
        else None,
        "accelerated_calls": accelerated if measured else None,
        "calls": all_calls if measured else None,
        "coverage": accelerated / all_calls if all_calls else None,
        "quality_pass": len(passed),
        "quality_checked": checked,
        "seconds": interval(times),
        "cold_seconds": interval(
            [r["wall_ms"] / 1000 for r in valid if r.get("start") == "cold"]
        ),
        "warm_seconds": interval(
            [r["wall_ms"] / 1000 for r in valid if r.get("start") == "warm"]
        ),
        "median_s": statistics.median(times) if len(times) >= 5 else None,
        "min_s": min(times) if times else None,
        "max_s": max(times) if times else None,
        "rmse_px": interval([r["rmse_px"] for r in valid]),
        "p95_px": interval([r["p95_px"] for r in valid]),
        "registered_min": min(
            (len(r["registered_ids"]) for r in valid), default=None
        ),
        "points_min": min((r["points"] for r in valid), default=None),
        "observations_min": min(
            (r["observations"] for r in valid), default=None
        ),
        "all_registered_min": min(len(names) for names, _ in complete)
        if known
        else None,
        "unique_observations_min": min(n for _, n in complete)
        if known
        else None,
        "components_max": max(
            (len(r.get("components", [])) or 1 for r in valid), default=None
        ),
        "common_min": min(
            (
                r["common_observations"]
                for r in valid
                if "common_observations" in r
            ),
            default=None,
        ),
    }


def summarize(paths, report):
    records = [
        (p.parent, json.loads(p.read_text(encoding="utf-8"))) for p in paths
    ]
    if not records:
        raise ValueError("no result.json under --input")
    groups = defaultdict(lambda: defaultdict(list))
    by_trial = {}
    seen = set()
    for folder, row in records:
        if row["trial"] < 0:
            continue
        key = (row["dataset"], row["pipeline"], row["trial"])
        identity = (*key, row["requested_backend"])
        if identity in seen:
            raise ValueError(f"duplicate trial: {identity}")
        seen.add(identity)
        if row["requested_backend"] == "strict" and row["status"] == "OK":
            try:
                check_strict(row)
            except (ValueError, KeyError, TypeError) as exc:
                row.update(
                    status="FAIL", reason=f"invalid strict evidence: {exc}"
                )
        if row["requested_backend"] == "baseline" and row["status"] == "OK":
            by_trial[key] = (folder, row)
    rows, stage_rows, failures = [], [], []
    for folder, row in records:
        dataset, pipe = row["dataset"], row["pipeline"]
        method = row["requested_backend"]
        case = (dataset, pipe, row["trial"])
        row["folder"] = folder.relative_to(folder.parents[3]).as_posix()
        if row["trial"] >= 0:
            groups[(dataset, pipe)][method].append(row)
            if (
                method != "baseline"
                and row["status"] == "OK"
                and case in by_trial
            ):
                base_dir, base = by_trial[case]
                row.update(quality(base, row, base_dir, folder))
            if row["status"] != "OK" or row.get("quality_pass") is False:
                reason = (
                    row["reason"] if row["status"] != "OK" else "未达到质量门槛"
                )
                text = str(reason).replace("\n", " ")[:320]
                failures.append(f"- \u0060{row['folder']}\u0060 {text}")
        rows.append(row)
        for s in row.get("stages", []):
            stage_rows.append(
                {
                    "folder": row["folder"],
                    "trial": row["trial"],
                    "dataset": dataset,
                    "pipeline": pipe,
                    "method": method,
                    **s,
                }
            )
        for item in row.get("commands", []):
            stage_rows.append(
                {
                    "folder": row["folder"],
                    "trial": row["trial"],
                    "dataset": dataset,
                    "pipeline": pipe,
                    "method": method,
                    "command": item["argv"][1],
                    "stage": "process",
                    "wall_ms": item["wall_ms"],
                    "exit_status": item["exit_status"],
                }
            )
    lines = [
        "# cuMAP 稀疏重建基准",
        "",
        "每次使用相同输入的新副本。表中时间截至模型写盘，原版重读、模型检查与像素复算另计。"
        "每次独立启动进程，无预热时首次测量记 cold，其余测量记 warm。"
        "预热轮只保留原始记录。"
        "冷、热耗时在 summary.csv 分列，表中为全部计分轮。"
        "未清空操作系统缓存或显卡驱动缓存。",
        "",
        "少于 5 次有效运行只列单次值或范围。达到 5 次后列中位数及范围。"
        "加速比采用同组通过检查的最快上游中位耗时除以该方法中位耗时。"
        "失败、缺少对照、质量未达标或样本不足时不报告候选加速比。",
        "",
        "|数据集|入口|方法|有效/失败/跳过|失败率|加速调用占比|秒|最快上游秒|倍数|质量达标/已查|",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    quality_lines = [
        "",
        "## 最大注册分量的质量",
        "",
        "|数据集|入口|方法|注册数最小值|点数最小值|观测最小值|"
        "共同观测最小值|RMSE (px)|P95 (px)|",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    coverage_lines = [
        "",
        "## 全部分量的覆盖范围",
        "",
        "|数据集|入口|方法|分量数最大值|去重注册数最小值|去重观测数最小值|",
        "|---|---|---|---:|---:|---:|",
    ]
    geo, summaries = defaultdict(list), []
    for (dataset, pipe), methods in sorted(groups.items()):
        stats = {m: summary(v) for m, v in methods.items()}
        baseline_trials = {r["trial"] for r in methods.get("baseline", [])}
        for method, trials in methods.items():
            count = len(trials)
            consistent = all(
                all(r.get(key) == trials[0].get(key) for r in trials)
                for key in (
                    "executable_sha256",
                    "dataset_hash",
                    "seed",
                    "device",
                    "fixed_intrinsics",
                    "stage",
                )
            )
            stats[method]["complete_pairs"] = (
                consistent
                and {r["trial"] for r in trials}
                == baseline_trials
                == set(range(count))
                and all(
                    r.get("expected_trials") in (None, count) for r in trials
                )
                and all((dataset, pipe, i) in by_trial for i in range(count))
            )

        def eligible(m, stats=stats):
            x = stats[m]
            return (
                x["median_s"]
                and x["complete_pairs"]
                and stats["baseline"]["complete_pairs"]
                and not x["failed"]
                and not x["skipped"]
                and (m == "baseline" or x["quality_pass"] == x["valid"])
            )

        reference = min(
            (m for m in methods if m in REFERENCE and eligible(m)),
            key=lambda m: stats[m]["median_s"],
            default=None,
        )
        ref_s = stats[reference]["median_s"] if reference else None
        for method, v in stats.items():
            speed = (
                ref_s / v["median_s"] if ref_s and eligible(method) else None
            )
            if speed and method not in REFERENCE:
                geo[(pipe, method)].append(speed)
            summaries.append(
                dict(
                    dataset=dataset,
                    pipeline=pipe,
                    method=method,
                    **v,
                    reference=reference,
                    reference_s=ref_s,
                    speedup=speed,
                )
            )
            prefix = f"|{dataset}|{pipe}|{method}|"
            coverage = "—" if v["coverage"] is None else f"{v['coverage']:.1%}"
            failure = (
                "—" if v["failure_rate"] is None else f"{v['failure_rate']:.1%}"
            )
            ratio = f"{speed:.3f}×" if speed else "—"
            ref = f"{ref_s:.4f} ({reference})" if ref_s else "—"
            quality_text = (
                f"{v['quality_pass']}/{v['quality_checked']}"
                if v["quality_checked"]
                else "—"
            )
            lines.append(
                prefix + f"{v['valid']}/{v['failed']}/{v['skipped']}|"
                f"{failure}|{coverage}|{v['seconds']}|{ref}|{ratio}|{quality_text}|"
            )
            quality_lines.append(
                prefix
                + "|".join(
                    "—" if v[k] is None else str(v[k])
                    for k in (
                        "registered_min",
                        "points_min",
                        "observations_min",
                        "common_min",
                        "rmse_px",
                        "p95_px",
                    )
                )
                + "|"
            )
            coverage_lines.append(
                prefix
                + "|".join(
                    "—" if v[k] is None else str(v[k])
                    for k in (
                        "components_max",
                        "all_registered_min",
                        "unique_observations_min",
                    )
                )
                + "|"
            )
    if geo:
        lines.extend(["", "## 同入口跨数据集几何平均加速比", ""])
        for (pipe, m), vals in sorted(geo.items()):
            lines.append(
                f"- {pipe} / {m}　{statistics.geometric_mean(vals):.3f}×，"
                f"共 {len(vals)} 组。"
            )
    lines += quality_lines
    lines += coverage_lines
    lines += [
        "",
        "加速调用占比按所选阶段实际加速调用数除以总调用数计算。"
        "原版没有阶段计数，空白字段代表未知。Ceres GPU 参数仅代表请求，"
        "未验证的 GPU 使用不计为 cuNLS。",
        "",
        "固定 BA 对照检查观测哈希、注册图像与像素 RMSE 增量"
        "（上限为 0.01 px 和参考值 2% 中较大者）。"
        "指定固定内参时再核对输出内参。"
        "重建检查共同注册图像数达到参考的 99% 且观测数达到 98%。"
        "最大分量和全部分量均需达标。全部分量按图像名去重，"
        "同一次重建内的观测按图像名与特征下标去重。"
        "旧记录若缺少副分量去重数据则无法判定通过。"
        "场景内部固定块需另行单测。"
        "像素 RMSE 按每个二维残差的平方范数取均值后开方。",
        "",
        "共同观测用图像名、二维点下标和精确像素坐标关联。不同特征排序会减少交集。"
        "合成场景的相机中心使用 Sim(3) 对齐后计算 ATE。"
        "各分量统计、丢失图像、共同观测误差、耗时和原始命令见 trials.csv。"
        "stages.csv 记录阶段与进程时间，存在重叠，不相加。",
        "",
    ]
    if failures:
        lines.extend(["## 跳过、失败与质量异常", "", *failures, ""])
    report.parent.mkdir(parents=True, exist_ok=True)
    write_csv(report.with_name("trials.csv"), rows)
    write_csv(report.with_name("stages.csv"), stage_rows)
    write_csv(report.with_name("summary.csv"), summaries)
    dump(report.with_name("summary.json"), summaries)
    report.write_text("\n".join(lines), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    summarize(sorted(args.input.glob("*/*/*/*/result.json")), args.report)


if __name__ == "__main__":
    main()
