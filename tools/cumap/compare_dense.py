# SPDX-License-Identifier: BSD-3-Clause
"""Compare two cuMAP executables on a complete undistorted COLMAP workspace."""

import argparse
import hashlib
import json
from pathlib import Path, PureWindowsPath
import shutil
import subprocess
from time import perf_counter


MAPS = ("depth_maps", "normal_maps", "consistency_graphs")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def prepare(source, work):
    # PatchMatch silently skips existing results. Copy inputs only.
    for name in ("images", "sparse"):
        shutil.copytree(source / name, work / name)
    stereo = work / "stereo"
    stereo.mkdir()
    for name in ("patch-match.cfg", "fusion.cfg"):
        shutil.copy2(source / "stereo" / name, stereo / name)
    config = (stereo / "patch-match.cfg").read_text(encoding="utf-8").splitlines()
    lines = [s.strip() for s in config if s.strip() and not s.lstrip().startswith("#")]
    if not lines or len(lines) % 2:
        raise ValueError("Expected reference and source pairs in patch-match.cfg")
    references = set()
    for image in lines[::2]:
        path = PureWindowsPath(image)
        if path.anchor or ".." in path.parts or ":" in image:
            raise ValueError(f"Expected a relative image path, got {image!r}")
        if not (work / "images" / image).is_file():
            raise FileNotFoundError(image)
        references.add(Path(image).as_posix())
    for name in MAPS:
        for image in references:
            (stereo / name / image).parent.mkdir(parents=True, exist_ok=True)
    return references


def check_map(path, channels):
    with path.open("rb") as stream:
        w, h, c, _ = stream.read(96).split(b"&", 3)
    header_size = len(w) + len(h) + len(c) + 3
    expected_size = header_size + int(w) * int(h) * channels * 4
    if (min(int(w), int(h)) < 1 or int(c) != channels
            or path.stat().st_size != expected_size):
        raise ValueError(f"Invalid map dimensions or payload in {path}")


def check_fusion(out):
    with (out / "fused.ply").open("rb") as stream:
        count = next(int(s.split()[2]) for s in stream if s.startswith(b"element vertex "))
    with (out / "fused.ply.vis").open("rb") as stream:
        visible = int.from_bytes(stream.read(8), "little")
    if not count or count != visible:
        raise ValueError(f"Empty or inconsistent fusion output in {out}")


def compare(args, exe, name):
    out = args.output / name
    work = out / "work"
    references = prepare(args.workspace, work)
    times = {}

    def run(command, *options):
        log = out / (command + ".log")
        with log.open("wb") as stream:
            start = perf_counter()
            result = subprocess.run(
                [exe, command, "--workspace_path", work, *map(str, options)],
                stdout=stream, stderr=subprocess.STDOUT,
            )
            times[command] = perf_counter() - start
        if result.returncode:
            raise RuntimeError(f"{command} failed, see {log}")
        print(f"{name} {command} {times[command]:.3f}s", flush=True)

    run("patch_match_stereo",
        "--PatchMatchStereo.gpu_index", args.gpu,
        "--PatchMatchStereo.write_consistency_graph", 1,
        "--PatchMatchStereo.max_image_size", args.max_image_size,
        "--PatchMatchStereo.num_samples", args.samples,
        "--PatchMatchStereo.num_iterations", args.iterations,
        "--PatchMatchStereo.window_radius", args.radius,
        "--PatchMatchStereo.window_step", args.step)
    stereo = work / "stereo"
    files = []
    for directory in MAPS:
        for kind in ("photometric", "geometric"):
            root = stereo / directory
            suffix = f".{kind}.bin"
            outputs = list(root.rglob("*" + suffix))
            names = {p.relative_to(root).as_posix()[:-len(suffix)] for p in outputs}
            if names != references or any(p.stat().st_size == 0 for p in outputs):
                raise RuntimeError(f"Incomplete {kind} {directory} in {stereo}")
            if directory != "consistency_graphs":
                for path in outputs:
                    check_map(path, 1 if directory == "depth_maps" else 3)
            files.extend(outputs)
    if not args.maps_only:
        fusion = (stereo / "fusion.cfg").read_text(encoding="utf-8").splitlines()
        names = {Path(s.strip()).as_posix() for s in fusion if s.strip()}
        if not names or not names.issubset(references):
            raise ValueError("fusion.cfg must list images with complete stereo maps")
        # A single worker makes the visitation and point order comparable.
        run("stereo_fusion", "--input_type", "geometric",
            "--StereoFusion.num_threads", 1, "--output_path", out / "fused.ply")
        check_fusion(out)
        files.extend([out / "fused.ply", out / "fused.ply.vis"])
        if args.mesh:
            run("mesh_texturer", "--input_path", args.mesh,
                "--output_path", out / "textured")
            files.extend([out / "textured" / f for f in ("mesh.ply", "texture.png")])
    return {
        "exe_sha256": digest(exe),
        "seconds": times,
        "files": {p.relative_to(out).as_posix(): digest(p) for p in sorted(files)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "workspace", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    extra = parser.add_mutually_exclusive_group()
    extra.add_argument("--mesh", type=Path, help="Fixed triangle mesh for both runs")
    extra.add_argument("--maps-only", action="store_true")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--max-image-size", type=int, default=-1)
    parser.add_argument("--samples", type=int, default=15)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--radius", type=int, default=5)
    parser.add_argument("--step", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.workspace = args.workspace.resolve()
    if args.workspace == args.output or args.workspace in args.output.parents:
        parser.error("Keep the output directory outside the input workspace")
    for name in ("images", "sparse"):
        if (args.workspace / name).resolve() in args.output.parents:
            parser.error("Keep the output outside linked input directories")
    args.output.mkdir(parents=True, exist_ok=False)
    base = compare(args, args.baseline.resolve(), "baseline")
    candidate = compare(args, args.candidate.resolve(), "candidate")
    files = set(base["files"]) | set(candidate["files"])
    changed = sorted(
        f for f in files if base["files"].get(f) != candidate["files"].get(f)
    )
    summary = {
        "options": vars(args),
        "baseline": base,
        "candidate": candidate,
        "different": changed,
    }
    (args.output / "results.json").write_text(
        json.dumps(summary, default=str, indent=2) + "\n", encoding="utf-8")
    print(f"{len(files) - len(changed)}/{len(files)} outputs byte-identical")
    if changed:
        raise SystemExit("Differences recorded in results.json")


if __name__ == "__main__":
    main()
