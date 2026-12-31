# SPDX-License-Identifier: BSD-3-Clause
"""Time only the Windows version command, alternating executable order.

Run with binaries in their build directories, with a private process PATH.
This isolates startup overhead and never counts it as reconstruction speed.
"""
import argparse
import hashlib
import json
import statistics
import subprocess
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    variants = ["baseline", "eager", "delayed"]
    for variant in variants:
        parser.add_argument(f"--{variant}", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeat < 5:
        parser.error("use at least 5 trials")
    result = {}
    for v in variants:
        exe = getattr(args, v)
        if not exe.is_absolute() or not exe.is_file():
            parser.error(f"expected absolute path to executable: {exe}")
        result[v] = {
            "executable": str(exe),
            "sha256": hashlib.sha256(exe.read_bytes()).hexdigest(),
            "wall_ms": [],
        }
    for i in range(args.repeat):
        for v in variants if i % 2 == 0 else reversed(variants):
            begin = time.perf_counter()
            p = subprocess.run(
                [result[v]["executable"], "version"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=30,
            )
            result[v]["wall_ms"].append((time.perf_counter() - begin) * 1000)
            result[v]["version"] = p.stdout.decode(errors="replace").strip()
    for v in variants:
        result[v]["median_ms"] = statistics.median(result[v]["wall_ms"])
        print(v, result[v]["median_ms"])
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
