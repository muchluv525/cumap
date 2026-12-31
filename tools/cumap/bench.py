# SPDX-License-Identifier: BSD-3-Clause
"""Run paired COLMAP benchmarks, excluding input copies and validation."""

import argparse
import contextlib
import json
import platform
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from fixtures import PIPELINES, dump, file_hash, hash_files
from metrics import evaluate

METHODS = (
    "baseline",
    "gpu",
    "ceres_cpu",
    "ceres_gpu",
    "caspar",
    "strict",
    "auto",
)
CANDIDATE = ("off", "strict", "auto")
STAGES = (
    "ba_global",
    "ba_local",
    "pose",
    "two_view",
    "triangulation",
)
COMMANDS = (
    "feature_extractor",
    "exhaustive_matcher",
    "mapper",
    "global_mapper",
    "bundle_adjuster",
    "model_analyzer",
    "image_registrator",
)
PREFIXES = {
    "feature_extractor": ("FeatureExtraction", "ImageReader", "SiftExtraction"),
    "exhaustive_matcher": (
        "FeatureMatching",
        "ExhaustiveMatching",
        "SiftMatching",
        "TwoViewGeometry",
    ),
    "bundle_adjuster": (
        "BundleAdjustment",
        "BundleAdjustmentCeres",
        "BundleAdjustmentCaspar",
    ),
    "mapper": ("Mapper",),
    "global_mapper": ("GlobalMapper",),
}
EMPTY = (
    "actual_backend",
    "calls",
    "fallback_count",
    "reason",
    "wall_ms",
    "gpu_ms",
    "upload_bytes",
    "download_bytes",
    "peak_vram",
    "iterations",
    "registered_ids",
    "points",
    "observations",
    "rmse_px",
    "p95_px",
    "exit_status",
    "validation_ms",
)


def csv(arg, choices):
    selected = list(choices) if arg == "all" else arg.split(",")
    if set(selected) - set(choices) or len(selected) != len(set(selected)):
        raise ValueError(
            f"invalid selection {arg!r}, choose from {list(choices)}"
        )
    return selected


def build_settings(exe, ceres_config=None):
    """Resolve Ceres from this build, independently of COLMAP CUDA support."""
    settings = {}
    for d in exe.parents:
        cache_file = d / "CMakeCache.txt"
        if cache_file.is_file():
            cache = cache_file.read_text(encoding="utf-8", errors="replace")
            settings = dict(
                re.findall(
                    r"^(CUDA_ENABLED|CUNLS_ENABLED|CASPAR_ENABLED|CMAKE_BUILD_TYPE|"
                    r"CMAKE_CUDA_ARCHITECTURES|CMAKE_CUDA_COMPILER|"
                    r"Ceres_DIR):[^=]+=(.*)$",
                    cache,
                    re.M,
                )
            )
            settings["cache_sha256"] = file_hash(cache_file)
            break
    if ceres_config is None and settings.get("Ceres_DIR"):
        # vcpkg: <prefix>/share/ceres; Unix: <prefix>/lib[/arch]/cmake/Ceres.
        d = Path(settings["Ceres_DIR"])
        if d.is_absolute():
            for prefix in d.parents[:4]:
                header = prefix / "include" / "ceres" / "internal" / "config.h"
                if header.is_file():
                    ceres_config = header
                    break
    if ceres_config is not None:
        contents = ceres_config.read_text(encoding="utf-8", errors="replace")
        settings["ceres_config"] = str(ceres_config.resolve())
        settings["ceres_config_sha256"] = file_hash(ceres_config)
        settings["CERES_NO_CUDA"] = bool(
            re.search(r"^\s*#\s*define\s+CERES_NO_CUDA\b", contents, re.M)
        )
    return settings


def identify(exe, out, ceres_config=None):
    if not exe.is_absolute() or not exe.is_file():
        raise ValueError(
            f"use an absolute path to an existing executable: {exe}"
        )
    out.mkdir()
    for command in ("version", *COMMANDS):
        args = [exe, command] + ([] if command == "version" else ["-h"])
        with (out / f"{command}.txt").open("wb") as f:
            subprocess.run(args, stdout=f, stderr=subprocess.STDOUT, check=True)
    build = (out / "version.txt").read_text(errors="replace").strip()
    commit = re.search(r"Commit\s+([a-fA-F0-9]{7,40})\b", build)
    return {
        "executable": str(exe),
        "executable_sha256": file_hash(exe),
        "build": build,
        "commit": commit[1] if commit else None,
        "cmake": build_settings(exe, ceres_config),
    }


def device():
    info = {"os": platform.platform(), "cpu": platform.processor(), "gpu": None}
    if shutil.which("nvidia-smi"):
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            info["gpu"] = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,driver_version,memory.total",
                    "--format=csv,noheader",
                ],
                text=True,
                timeout=15,
                stderr=subprocess.DEVNULL,
            ).strip()
    return info


def input_groups(pipeline):
    if pipeline == "ba":
        return ("model",)
    if pipeline.startswith("photos_"):
        return ("images",)
    return ("images", "database")


def copy_inputs(source, temp, files):
    # No links: COLMAP migrates old database schemas in place on first open.
    for rel, expected in files.items():
        target = (temp / rel).resolve()
        if temp not in target.parents:
            raise ValueError(f"unsafe input file {rel}")
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(source / rel, target)
        if file_hash(target) != expected:
            raise ValueError(f"fixture changed or failed to copy: {rel}")


def commands(args, case, tmp, out, record):
    method, pipe = record["requested_backend"], record["pipeline"]
    exe = record["executable"]
    mapper = pipe.removeprefix("photos_")
    if pipe == "ba":
        mapper = "bundle_adjuster"
    prefix = PREFIXES[mapper][0]
    stages = record["stage"]
    jobs = []
    db = {"database_path": tmp / "database.db"}
    photos = {**db, "image_path": tmp / "images"}
    if pipe.startswith("photos_"):
        extract = dict(photos)
        match = {**db, "TwoViewGeometry.random_seed": case["seed"]}
        for group, spec in (
            ("FeatureExtraction", extract),
            ("FeatureMatching", match),
        ):
            if args.num_threads:
                spec[f"{group}.num_threads"] = args.num_threads
            if args.frontend != "default" or method == "gpu":
                spec[f"{group}.use_gpu"] = int(args.frontend != "cpu")
        jobs += [("feature_extractor", extract), ("exhaustive_matcher", match)]
    if pipe == "ba":
        opts = {"input_path": tmp / case["model"]}
        backends = ["BundleAdjustment.backend"]
        gpu = "BundleAdjustmentCeres.use_gpu"
        ba = "BundleAdjustment."
    else:
        opts = {**photos, f"{prefix}.random_seed": case["seed"]}
        if args.num_threads:
            opts[f"{prefix}.num_threads"] = args.num_threads
        backends = (
            ["GlobalMapper.ba_backend"]
            if mapper == "global_mapper"
            else ["Mapper.ba_local_backend", "Mapper.ba_global_backend"]
        )
        gpu = (
            "GlobalMapper.ba_ceres_use_gpu"
            if mapper == "global_mapper"
            else "Mapper.ba_use_gpu"
        )
        ba = f"{prefix}.ba_"
    if args.fixed_intrinsics:
        for param in ("focal_length", "principal_point", "extra_params"):
            opts[f"{ba}refine_{param}"] = 0
    if method in ("ceres_cpu", "ceres_gpu", "caspar", "gpu"):
        for key in backends:
            opts[key] = "CASPAR" if method == "caspar" else "CERES"
        if method != "caspar":
            opts[gpu] = int(method != "ceres_cpu")
        if method == "gpu" and mapper == "global_mapper":
            opts["GlobalMapper.gp_use_gpu"] = 1
    opts["output_path"] = out / "model"
    jobs.append((mapper, opts))
    for cmd, spec in jobs:
        if method in CANDIDATE and cmd != "feature_extractor":
            active = [
                s
                for s in stages
                if (cmd == "exhaustive_matcher") == (s == "two_view")
            ]
            if active:
                spec.update(
                    {
                        "CuMap.mode": method,
                        "CuMap.stages": ",".join(active),
                        "CuMap.report": out / f"{cmd}.json",
                    }
                )
                if args.device is not None:
                    spec["CuMap.device"] = args.device
                for key, val in args.cumap_options.items():
                    spec[key] = val
        for key, val in args.options.items():
            if key.split(".")[0] in PREFIXES[cmd]:
                if key in spec:
                    raise ValueError(f"duplicate controlled option --{key}")
                spec[key] = val
        yield [
            exe,
            cmd,
            *(s for k, v in spec.items() for s in (f"--{k}", str(v))),
        ]


def invoke(command, log, timeout):
    timed_out = False
    with log.open("wb") as f:
        start = time.perf_counter()
        try:
            status = subprocess.run(
                command, stdout=f, stderr=subprocess.STDOUT, timeout=timeout
            ).returncode
        except subprocess.TimeoutExpired:
            status = 124
            timed_out = True
    return {
        "argv": command,
        "exit_status": status,
        "timed_out": timed_out,
        "wall_ms": (time.perf_counter() - start) * 1000,
    }


def check_strict(record):
    if record.get("exit_status") != 0:
        raise ValueError("strict process did not report a successful exit")
    selected = [
        s for s in record.get("stages", []) if s.get("selected") is True
    ]
    expected = set(record["stage"])
    actual = {s["stage"] for s in selected}
    if not expected or actual != expected or len(selected) != len(expected):
        raise ValueError(
            "strict stage coverage missing, unexpected or duplicated"
        )
    for s in selected:
        if (
            s.get("calls", 0) <= 0
            or s.get("actual_backend") not in ("CUNLS", "CUDA")
            or s.get("accelerated_calls") != s["calls"]
            or s.get("failures") != 0
            or s.get("fallback_count") != 0
            or s.get("valid_problems", 0) <= 0
        ):
            raise ValueError(f"strict lacks complete evidence for {s['stage']}")


def aggregate(out, record):
    rows = []
    for cmd in record["commands"]:
        cmd_name = cmd["argv"][1]
        if "--CuMap.report" not in cmd["argv"]:
            continue
        path = out / f"{cmd_name}.json"
        if not path.is_file():
            if record["exit_status"] == 0:
                raise ValueError(
                    f"{cmd_name} produced no requested stage report"
                )
            continue
        report = json.loads(path.read_text(encoding="utf-8"))
        if (
            record["requested_backend"] == "strict"
            and record["exit_status"] == 0
            and (
                report.get("mode") != "strict" or report.get("exit_status") != 0
            )
        ):
            raise ValueError("strict stage report mode or exit status mismatch")
        stages = report["stages"]
        if isinstance(stages, dict):
            stages = [dict(value, stage=key) for key, value in stages.items()]
        rows.extend(dict(s, command=cmd_name) for s in stages)
    record["stages"] = rows
    method = record["requested_backend"]
    used = [
        s
        for s in rows
        if s.get("calls", 0)
        and s.get("selected") is True
        and s["stage"] in record["stage"]
    ]
    if rows:
        record["calls"] = sum(s.get("calls", 0) for s in used)
        record["fallback_count"] = sum(s.get("fallback_count", 0) for s in used)
        record["actual_backend"] = sorted(
            {s.get("actual_backend", "UNKNOWN") for s in used}
        )
        record["reason"] = " | ".join(
            sorted({s["reason"] for s in used if s.get("reason")})
        )
        for key in ("gpu_ms", "upload_bytes", "download_bytes", "iterations"):
            values = [s[key] for s in used if s.get(key) is not None]
            if values:
                record[key] = sum(values)
        record["peak_vram"] = max(
            (s["peak_vram"] for s in used if s.get("peak_vram") is not None),
            default=None,
        )
    log = (out / f"{record['commands'][-1]['argv'][1]}.log").read_text(
        errors="replace"
    )
    if not rows and method not in CANDIDATE and not record["exit_status"]:
        record["actual_backend"] = "CASPAR" if method == "caspar" else "CERES"
        if record["pipeline"] == "ba":
            values = re.findall(r"Iterations\s*:\s*(\d+)", log)
            record["iterations"] = int(values[-1]) if values else None
        if method in ("ceres_gpu", "gpu"):
            warnings = [
                s for s in log.splitlines() if "Falling back to CPU" in s
            ]
            record["reason"] = (
                " | ".join(warnings)
                or "Ceres GPU use not independently verified"
            )
            missing_cuda = (
                "compiled without CUDA support" in log
                or "no CUDA GPU is available" in log
            )
            if (
                method == "ceres_gpu"
                or (method == "gpu" and record["pipeline"] == "ba")
            ) and missing_cuda:
                record["status"] = "SKIP"
                record["reason"] = "Ceres CUDA unavailable; " + record["reason"]
    if method == "strict" and record["exit_status"] == 0:
        check_strict(record)
    if record["exit_status"]:
        if record["commands"][-1].get("timed_out"):
            record.update(status="FAIL", reason="command timed out")
        elif (
            "built without CASPAR_ENABLED" in log
            or "built without CUNLS_ENABLED" in log
        ):
            record.update(
                status="SKIP", reason="backend absent from this build"
            )
        else:
            record.update(
                status="FAIL", reason=record.get("reason") or log[-800:]
            )


def validate(args, source, out, record):
    components = []
    for model in sorted((out / "model").rglob("images.bin")):
        folder = model.parent
        log = out / f"analyzer_{len(components)}.log"
        check = invoke(
            [str(args.baseline), "model_analyzer", "--path", str(folder)],
            log,
            args.timeout,
        )
        if check["exit_status"]:
            raise ValueError(f"baseline could not reread {folder}")
        result = evaluate(
            folder, out / f"obs_{len(components)}.npz", source / "truth.json"
        )
        result["obs_file"] = f"obs_{len(components)}.npz"
        result["model"] = folder.relative_to(out).as_posix()
        result["model_analyzer"] = check
        components.append(result)
    record_components(record, components, out)


def record_components(record, components, out):
    if not components:
        raise ValueError("no binary model was written")
    best = max(
        components, key=lambda c: (len(c["registered_ids"]), c["observations"])
    )
    record.update(best)
    record["all_registered_names"] = sorted(
        {name for c in components for name in c["registered_names"].values()}
    )
    record["duplicate_registrations"] = sum(
        len(c["registered_ids"]) for c in components
    ) - len(record["all_registered_names"])
    record["component_observations_sum"] = sum(
        c["observations"] for c in components
    )
    record["unique_observations"] = record["component_observations_sum"]
    if record["duplicate_registrations"]:
        # All components share one feature database. Use image names to
        # canonicalize IDs, preserving the keypoint index within each image.
        canonical = {
            name: i for i, name in enumerate(record["all_registered_names"])
        }
        keys = []
        for c in components:
            with np.load(out / c["obs_file"]) as archive:
                key = archive["key"]
            images, inverse = np.unique(key >> 32, return_inverse=True)
            mapped = np.array(
                [canonical[c["registered_names"][str(i)]] for i in images],
                dtype=np.uint64,
            )
            keys.append((mapped[inverse] << 32) | (key & 0xFFFFFFFF))
        record["unique_observations"] = len(np.unique(np.concatenate(keys)))
    record["components"] = [
        {
            "model": c["model"],
            "registered_names": c["registered_names"],
            "obs_file": c["obs_file"],
            "rmse_px": c["rmse_px"],
            "p95_px": c["p95_px"],
            "images": len(c["registered_ids"]),
            "observations": c["observations"],
            "points": c["points"],
        }
        for c in components
    ]


def run(args, case, pipe, method, trial, tag, out, info):
    out.mkdir(parents=True)
    (out / "model").mkdir()
    files = {
        k: v for g in input_groups(pipe) for k, v in case["files"][g].items()
    }
    stages = args.stages
    if not stages:
        if method == "auto":
            stages = [
                s
                for s in STAGES
                if s != "two_view" or pipe.startswith("photos_")
            ]
        else:
            stages = (
                ["ba_global", "ba_local"]
                if pipe.endswith("mapper")
                and not pipe.endswith("global_mapper")
                else ["ba_global"]
            )
    record = dict.fromkeys(EMPTY)
    record.update(
        info,
        dataset=case["name"],
        dataset_hash=hash_files(files),
        seed=case["seed"],
        pipeline=pipe,
        requested_backend=method,
        stage=stages,
        start=tag,
        trial=trial,
        expected_trials=getattr(args, "repeat", None),
        status="PENDING",
        commands=[],
        fixed_intrinsics=args.fixed_intrinsics,
    )
    source = (args.data / case["root"]).resolve()
    print(case["name"], pipe, method, tag, trial, flush=True)
    if method == "caspar" and info["cmake"].get("CASPAR_ENABLED") == "OFF":
        record.update(status="SKIP", reason="CASPAR_ENABLED=OFF")
    if (
        method == "strict"
        and info["cmake"].get("CUNLS_ENABLED") == "OFF"
        and all(s.startswith("ba_") for s in stages)
    ):
        record.update(status="SKIP", reason="CUNLS_ENABLED=OFF")
    if (
        method in ("gpu", "ceres_gpu")
        and "without GPU support" in info["build"]
    ):
        record.update(
            status="SKIP", reason="baseline built without GPU support"
        )
    if (method == "ceres_gpu" or (method == "gpu" and pipe == "ba")) and (
        info["cmake"].get("CERES_NO_CUDA")
    ):
        record.update(status="SKIP", reason="CERES_NO_CUDA defined in config.h")
    try:
        if record["status"] != "SKIP":
            context = (
                contextlib.nullcontext(out / "input")
                if args.keep_inputs
                else tempfile.TemporaryDirectory(dir=out, prefix="input-")
            )
            with context as tmp:
                tmp = Path(tmp).resolve()
                copy_inputs(source, tmp, files)
                jobs = list(commands(args, case, tmp, out, record))
                start = time.perf_counter()
                for cmd in jobs:
                    result = invoke(cmd, out / f"{cmd[1]}.log", args.timeout)
                    record["commands"].append(result)
                    record["exit_status"] = result["exit_status"]
                    if record["exit_status"]:
                        break
                record["wall_ms"] = (time.perf_counter() - start) * 1000
                aggregate(out, record)
                if record["status"] == "PENDING":
                    before = time.perf_counter()
                    validate(args, source, out, record)
                    record["validation_ms"] = (
                        time.perf_counter() - before
                    ) * 1000
                    record["status"] = "OK"
    except Exception as exc:
        record.update(status="FAIL", reason=f"{type(exc).__name__}: {exc}")
    dump(out / "result.json", record)
    print(
        " ",
        record["status"],
        record["wall_ms"],
        record.get("rmse_px"),
        (record["reason"] or "")[:180],
        flush=True,
    )
    return record["status"]


def parse_options(parser, options, prefixes):
    result = {}
    for item in options:
        name, sep, value = item.partition("=")
        if (
            not sep
            or name.split(".")[0] not in prefixes
            or name in result
            or name
            in ("CuMap.report", "CuMap.stages", "CuMap.mode", "CuMap.device")
        ):
            parser.error(f"invalid or conflicting option: {item}")
        result[name] = value
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument(
        "--baseline-ceres-config",
        type=Path,
        help="Baseline Ceres internal/config.h for standalone binaries",
    )
    p.add_argument("--candidate", type=Path)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--suite", default="all", help="all or CSV: " + ",".join(PIPELINES)
    )
    p.add_argument(
        "--datasets", default="all", help="all or CSV of manifest names"
    )
    p.add_argument(
        "--methods",
        default="all",
        help="all or CSV: " + ",".join((*METHODS, "off")),
    )
    p.add_argument(
        "--stages", help="CSV, strict requires every requested stage"
    )
    p.add_argument(
        "--repeat", type=int, default=5, help="Measured runs per method"
    )
    p.add_argument(
        "--warmup", type=int, default=0, help="Additional unscored runs"
    )
    p.add_argument("--fixed-intrinsics", action="store_true")
    p.add_argument(
        "--keep-inputs", action="store_true", help="Retain copies and databases"
    )
    p.add_argument("--num-threads", type=int)
    p.add_argument("--device", type=int)
    p.add_argument(
        "--frontend", choices=("cpu", "gpu", "default"), default="default"
    )
    p.add_argument("--timeout", type=float, help="Seconds per command")
    p.add_argument(
        "--option",
        action="append",
        default=[],
        help="Common OptionGroup.name=value",
    )
    p.add_argument(
        "--cumap-option",
        action="append",
        default=[],
        help="Candidate CuMap.name=value",
    )
    args = p.parse_args()
    args.options = parse_options(
        p, args.option, {x for xs in PREFIXES.values() for x in xs}
    )
    args.cumap_options = parse_options(p, args.cumap_option, {"CuMap"})
    if args.repeat < 1 or args.warmup < 0:
        p.error("repeat must be positive and warmup nonnegative")
    args.data = args.data.resolve()
    data = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    datasets = csv(args.datasets, data)
    methods = (
        list(METHODS)
        if args.methods == "all"
        else csv(args.methods, (*METHODS, "off"))
    )
    pipes = csv(args.suite, PIPELINES)
    if args.stages:
        args.stages = csv(args.stages, STAGES)
    if set(methods) & set(CANDIDATE) and not args.candidate:
        p.error("a candidate path is required for auto, strict and off")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    hardware = device()
    base = identify(
        args.baseline, out / "baseline_help", args.baseline_ceres_config
    )
    cand = (
        identify(args.candidate, out / "candidate_help")
        if args.candidate
        else None
    )
    dump(
        out / "run.json",
        {
            "baseline": base,
            "candidate": cand,
            "device": hardware,
            "options": {
                k: str(v) if isinstance(v, Path) else v
                for k, v in vars(args).items()
            },
            "sources": {d: data[d]["source"] for d in datasets},
        },
    )
    statuses = []
    for name in datasets:
        case = data[name]
        if name != case["name"] or not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
            p.error("invalid manifest dataset")
        for pipe in pipes:
            if pipe not in case["pipelines"]:
                print(f"SKIP {name} {pipe}: missing inputs")
                continue
            for i in range(-args.warmup, args.repeat):
                tag = (
                    "warmup"
                    if i < 0
                    else ("cold" if i == 0 and args.warmup == 0 else "warm")
                )
                # Alternate launch order. Start a fresh process per command.
                for method in methods if i % 2 == 0 else reversed(methods):
                    target = out / name / pipe / method / f"{i:03}"
                    info = cand if method in CANDIDATE else base
                    statuses.append(
                        run(
                            args,
                            case,
                            pipe,
                            method,
                            i,
                            tag,
                            target,
                            dict(info, device=hardware),
                        )
                    )
    if not statuses or "FAIL" in statuses:
        raise SystemExit(1)
    if "OK" not in statuses:
        print("SKIP: no backend available for this selection; no timing result")


if __name__ == "__main__":
    main()
