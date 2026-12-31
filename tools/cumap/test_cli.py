# SPDX-License-Identifier: BSD-3-Clause
"""Black-box cuMAP CLI regression. No project build or real images required.

From the repository root (Python 3.10+, NumPy), use absolute executable paths:

    python tools/cumap/test_cli.py --cpu /path/cpu/colmap \
        --gpu /path/cunls/cumap --output runs/cli

Pass either executable to test just that build. The CPU argument expects the
patched COLMAP with CUNLS_ENABLED=OFF. The GPU argument requires a working
cuNLS build and NVIDIA device. Put runtime libraries on PATH/LD_LIBRARY_PATH.
Output must be a new directory. All BA cases use one generated PINHOLE scene,
never a user reconstruction. Without --output, use a temporary directory.
"""

import argparse
import configparser
import contextlib
import json
import subprocess
import tempfile
from pathlib import Path

from fixtures import dump, file_hash, synthetic
from metrics import evaluate

STAGES = {
    "ba_global",
    "ba_local",
    "pose",
    "two_view",
    "triangulation",
}


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def model_hash(folder):
    return {p.name: file_hash(p) for p in folder.iterdir() if p.is_file()}


def run_checks(exe, root, gpu):
    root.mkdir()
    synthetic(root, 42)
    source = root / "sparse"
    original = model_hash(source)
    checks = []
    folder = None

    def call(*argv, failure=False, label="run", contains=None):
        result = subprocess.run(
            [exe, *argv],
            cwd=folder,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=120,
        )
        (folder / f"{label}.log").write_bytes(result.stdout)
        message = result.stdout.decode("utf-8", errors="replace")
        checks[-1]["commands"].append(
            {
                "argv": [str(s) for s in (exe, *argv)],
                "exit": result.returncode,
            }
        )
        require(
            (result.returncode != 0) == failure,
            f"exit {result.returncode} from {argv[0]}: {message[-550:]}",
        )
        if contains:
            require(
                contains.lower() in message.lower(),
                f"expected {contains!r}, got {message[-550:]!r}",
            )
        return message

    def check(name, func, *args):
        nonlocal folder
        folder = root / name
        folder.mkdir()
        checks.append({"test": name, "commands": []})
        try:
            func(*args)
            require(model_hash(source) == original, "input scene was changed")
        except Exception as error:
            checks[-1].update(status="FAIL", reason=str(error))
        else:
            checks[-1].update(status="PASS")
        print(
            root.name,
            name,
            checks[-1]["status"],
            checks[-1].get("reason", ""),
            flush=True,
        )

    def help_check(cmd):
        text = call(cmd, "-h")
        for name in (
            "mode",
            "device",
            "stages",
            "report",
            "cache",
            "iterative",
        ):
            require(f"CuMap.{name}" in text, f"{cmd} missing CuMap.{name}")
        if cmd == "bundle_adjuster":
            for backend in ("CERES", "CASPAR", "CUNLS"):
                require(backend in text, f"missing {backend} in BA help")
        if cmd == "mapper":
            require("Mapper.ba_gpu_index" in text, "missing mapper device")

    def read_report(path, status=0):
        data = json.loads(path.read_text(encoding="utf-8"))
        require(
            data["exit_status"] == status, "JSON exit disagrees with command"
        )
        rows = {s["stage"]: s for s in data["stages"]}
        require(rows.keys() == STAGES, "missing or duplicate stage")
        require(len(data["stages"]) == len(STAGES), "duplicate stage")
        return data, rows

    def ba(
        *extra,
        expected="CERES",
        mode=None,
        parse_error=None,
        solver_error=None,
        model=None,
        device=None,
    ):
        out = folder / "model"
        out.mkdir()
        report = folder / "report.json"
        inputs = model or source
        before = model_hash(inputs)
        failed = parse_error is not None or solver_error is not None
        call(
            "bundle_adjuster",
            "--input_path",
            inputs,
            "--output_path",
            out,
            "--BundleAdjustment.refine_focal_length",
            "0",
            "--BundleAdjustment.refine_principal_point",
            "0",
            "--BundleAdjustment.refine_extra_params",
            "0",
            "--CuMap.report",
            report,
            *extra,
            failure=failed,
            contains=parse_error,
        )
        require(before == model_hash(inputs), "modified BA input")
        if failed:
            require(not any(out.iterdir()), "failure wrote a model")
        if parse_error:
            return
        data, stages = read_report(report, int(failed))
        if mode:
            require(data["mode"] == mode, "wrong mode")
        if device is not None:
            require(data["device"] == device, "wrong inherited device")
        row = stages["ba_global"]
        require(row["calls"] == 1, "standalone BA must call ba_global once")
        require(stages["ba_local"]["calls"] == 0, "false ba_local coverage")
        if solver_error:
            require(row["failures"] == 1, "failure was not counted")
            require(row["fallback_count"] == 0, "unexpected strict fallback")
            require(
                solver_error.lower() in row["reason"].lower(),
                f"wrong solver diagnostic: {row['reason']}",
            )
            return
        require(row["actual_backend"] == expected, "unexpected BA backend")
        require(row["valid_problems"] == 1, "no usable result")
        if expected == "CUNLS":
            require(
                row["accelerated_calls"] == 1 and row["gpu_ms"] > 0,
                "GPU BA not observed",
            )
            require(row["fallback_count"] == 0, "silent GPU fallback")
            require(
                row["upload_bytes"] > 0 and row["download_bytes"] > 0,
                "missing transfers",
            )
        if mode == "auto":
            require(row["reason"], "no explanation of uncalibrated auto route")
        call("model_analyzer", "--path", out, label="model_analyzer")
        values = evaluate(out, folder / "obs.npz", root / "truth.json")
        require(
            values["camera_params"]["31"] == ["PINHOLE", 810, 795, 640, 480],
            "fixed intrinsics changed",
        )
        require(values["observations"] == 1920, "lost observations")
        require(values["rmse_px"] < 0.4, "unexpectedly high BA error")
        checks[-1].update(backend=expected, rmse_px=values["rmse_px"])

    def round_trip():
        path = folder / "custom.ini"
        call(
            "project_generator",
            "--output_path",
            path,
            "--CuMap.mode",
            "auto",
            "--CuMap.device",
            "0",
            "--CuMap.stages",
            "ba_global,pose",
            "--CuMap.cache",
            "0",
            "--CuMap.iterative",
            "1",
            label="write_ini",
        )
        # COLMAP places root-level keys above the first named section.
        cfg = configparser.ConfigParser(interpolation=None)
        cfg.read_string("[root]\n" + path.read_text(encoding="utf-8"))
        require(cfg["CuMap"]["mode"] == "auto", "mode lost on INI write")
        require(cfg["CuMap"]["stages"] == "ba_global,pose", "stages lost")
        require(cfg["CuMap"].getint("device") == 0, "device lost")
        require(not cfg["CuMap"].getboolean("cache"), "cache lost")
        require(cfg["CuMap"].getboolean("iterative"), "iteration option lost")
        ba("--project_path", path, mode="auto", device=0)
        _, rows = read_report(folder / "report.json")
        selected = {n for n in rows if rows[n]["selected"]}
        require(selected == {"ba_global", "pose"}, "INI choice lost on read")
        require(rows["pose"]["reason"] == "NOT_COVERED", "missing skip reason")

    def untriggered():
        report = folder / "report.json"
        call(
            "model_analyzer",
            "--path",
            source,
            "--CuMap.mode",
            "strict",
            "--CuMap.stages",
            "pose",
            "--CuMap.report",
            report,
            failure=True,
        )
        _, rows = read_report(report, 1)
        require(rows["pose"]["calls"] == 0, "fictitious pose call")
        require(rows["pose"]["reason"] == "NOT_COVERED", "missing skip status")

    def gpu_conflict(command, key):
        # Missing inputs additionally ensure mapping never starts even on a
        # broken build. The diagnostic must come from explicit device checks.
        args = ["--database_path", folder / "unused.db"]
        if command in ("mapper", "global_mapper"):
            args.extend(
                [
                    "--image_path",
                    folder / "missing",
                    "--output_path",
                    folder / "none",
                ]
            )
        call(
            command,
            *args,
            "--CuMap.mode",
            "auto",
            "--CuMap.device",
            "0",
            f"--{key}",
            "1",
            failure=True,
            contains="Single GPU conflict",
        )

    def unsupported():
        synthetic(folder / "bad", 42)
        model = folder / "bad" / "sparse"
        (model / "cameras.txt").write_text(
            "31 FULL_OPENCV 1280 960 810 795 640 480 0 0 0 0 0 0 0 0\n",
            encoding="ascii",
        )
        ba(
            "--CuMap.mode",
            "strict",
            "--CuMap.stages",
            "ba_global",
            model=model,
            solver_error="FULL_OPENCV",
        )

    for cmd in (
        "bundle_adjuster",
        "mapper",
        "global_mapper",
        "image_registrator",
        "exhaustive_matcher",
        "sequential_matcher",
    ):
        check("help_" + cmd, help_check, cmd)

    check(
        "default",
        lambda: ba(
            mode="strict" if gpu else "off",
            expected="CUNLS" if gpu else "CERES",
        ),
    )
    check(
        "explicit_ceres",
        lambda: ba("--BundleAdjustment.backend", "CERES", mode="off"),
    )
    check("auto", lambda: ba("--CuMap.mode", "auto", mode="auto"))
    check("explicit_off", lambda: ba("--CuMap.mode", "off", mode="off"))
    check(
        "off_conflict",
        lambda: ba(
            "--CuMap.mode",
            "off",
            "--BundleAdjustment.backend",
            "CUNLS",
            parse_error="conflict",
        ),
    )
    check(
        "strict_conflict",
        lambda: ba(
            "--CuMap.mode",
            "strict",
            "--BundleAdjustment.backend",
            "CERES",
            parse_error="conflict",
        ),
    )
    check("bad_stage", lambda: ba("--CuMap.stages", "bad", parse_error="stage"))
    check(
        "duplicate_stage",
        lambda: ba(
            "--CuMap.stages", "ba_global,ba_global", parse_error="stage"
        ),
    )
    check("bad_mode", lambda: ba("--CuMap.mode", "on", parse_error="mode"))
    check("bad_gpu", lambda: ba("--CuMap.device", "-2", parse_error="device"))
    check(
        "two_gpus",
        lambda: ba(
            "--CuMap.device",
            "0",
            "--BundleAdjustmentCeres.gpu_index",
            "0,1",
            parse_error="conflict",
        ),
    )
    check(
        "inherit_device",
        lambda: ba(
            "--CuMap.mode",
            "auto",
            "--BundleAdjustmentCeres.gpu_index",
            "0",
            mode="auto",
            device=0,
        ),
    )
    check("mapper_conflict", gpu_conflict, "mapper", "Mapper.ba_gpu_index")
    check(
        "global_mapper_conflict",
        gpu_conflict,
        "global_mapper",
        "GlobalMapper.gp_gpu_index",
    )
    check(
        "matching_conflict",
        gpu_conflict,
        "exhaustive_matcher",
        "FeatureMatching.gpu_index",
    )
    check("ini", round_trip)
    check("zero_coverage", untriggered)
    strict = ("--CuMap.mode", "strict", "--CuMap.stages", "ba_global")
    if gpu:
        check("strict", lambda: ba(*strict, mode="strict", expected="CUNLS"))
        check(
            "explicit_backend",
            lambda: ba("--BundleAdjustment.backend", "CUNLS", expected="CUNLS"),
        )
        check(
            "missing_device",
            lambda: ba(
                *strict, "--CuMap.device", "9999", solver_error="device"
            ),
        )
        check("unsupported_model", unsupported)
    else:
        check("no_cunls", lambda: ba(*strict, solver_error="CUNLS_ENABLED=OFF"))
        check(
            "unavailable_backend",
            lambda: ba(
                "--BundleAdjustment.backend",
                "CUNLS",
                solver_error="CUNLS_ENABLED=OFF",
            ),
        )
    dump(root / "checks.json", checks)
    return checks


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--cpu", type=Path)
    p.add_argument("--gpu", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if not (args.cpu or args.gpu):
        p.error("supply --cpu or --gpu")
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
    ctx = (
        contextlib.nullcontext(args.output)
        if args.output
        else tempfile.TemporaryDirectory()
    )
    with ctx as path:
        checks = []
        for mode, exe in (("cpu", args.cpu), ("gpu", args.gpu)):
            if exe:
                if not exe.is_absolute() or not exe.is_file():
                    p.error(f"expected absolute executable path: {exe}")
                checks.extend(
                    run_checks(exe, Path(path).resolve() / mode, mode == "gpu")
                )
        failed = sum(row["status"] != "PASS" for row in checks)
        print(f"{len(checks) - failed}/{len(checks)} passed")
        if failed:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
