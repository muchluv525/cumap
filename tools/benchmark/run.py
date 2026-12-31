# SPDX-License-Identifier: BSD-3-Clause
"""Unified CLI for cuMAP v1.1 multi-dataset incremental SfM benchmark."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import prepare_all  # noqa: E402
from report import generate_reports  # noqa: E402
from runner import run_suite  # noqa: E402


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("prepare")
    sp.add_argument("--config", type=Path, required=True)
    sp.add_argument("--datasets", default=None, help="comma-separated dataset names")
    sp.add_argument("--skip-snapshots", action="store_true")

    ss = sub.add_parser("smoke")
    ss.add_argument("--config", type=Path, required=True)
    ss.add_argument("--dataset", default="south-building")
    ss.add_argument("--suite", default="t1,t2,t3")
    ss.add_argument("--groups", default="U,D,O")

    sr = sub.add_parser("run")
    sr.add_argument("--config", type=Path, required=True)
    sr.add_argument("--suite", default="all", help="all or comma-separated t1,t2,t3")
    sr.add_argument("--datasets", default=None, help="comma-separated dataset names")
    sr.add_argument("--groups", default="U,D")
    sr.add_argument("--repeat", type=int, default=5)
    sr.add_argument("--warmup", type=int, default=1)
    sr.add_argument("--resume", action="store_true")

    srp = sub.add_parser("report")
    srp.add_argument("--config", type=Path, required=True)

    args = p.parse_args()
    cfg = load_yaml(args.config)
    thr_path = args.config.parent / "thresholds.yaml"
    thresholds = load_yaml(thr_path)
    runs_dir = Path(cfg["paths"]["runs_dir"])
    runs_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.config, runs_dir / "benchmark.yaml")
    shutil.copy2(thr_path, runs_dir / "thresholds.yaml")

    if args.cmd == "prepare":
        ds_list = args.datasets.split(",") if args.datasets else None
        manifest = prepare_all(cfg, selected_datasets=ds_list, skip_snapshots=args.skip_snapshots)
        print(json.dumps({k: {"status": v["status"], "image_count": v.get("image_count")} for k, v in manifest["datasets"].items()}, indent=2))
        return 0 if all(v["status"] == "OK" for v in manifest["datasets"].values() if not ds_list or v["name"] in ds_list) else 1

    manifest_path = runs_dir / "dataset_manifest.json"
    if not manifest_path.is_file():
        print(f"Missing manifest: {manifest_path}. Run prepare first.", file=sys.stderr)
        return 2
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if args.cmd == "smoke":
        suites = args.suite.split(",")
        groups = args.groups.split(",")
        run_suite(cfg, thresholds, manifest, suites, [args.dataset], groups, repeat=1, warmup=0, resume=False)
        return 0

    if args.cmd == "run":
        suites = ["t1", "t2", "t3"] if args.suite == "all" else args.suite.split(",")
        ds_list = args.datasets.split(",") if args.datasets else [d["name"] for d in cfg["datasets"]]
        groups = args.groups.split(",")
        run_suite(cfg, thresholds, manifest, suites, ds_list, groups, repeat=args.repeat, warmup=args.warmup, resume=args.resume)
        return 0

    if args.cmd == "report":
        return generate_reports(cfg, thresholds, manifest)

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
