# SPDX-License-Identifier: BSD-3-Clause
"""Fetch or verify the pinned COLMAP photo archives, without overwriting."""

import argparse
import hashlib
import json
import re
import shutil
import stat
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import urlsplit

SOURCE = "https://colmap.github.io/datasets.html"
RELEASE = "https://github.com/colmap/colmap/releases/download/3.11.1/"
# Locally measured fingerprints of the downloads from the above official
# release. The GitHub asset metadata supplied sizes but no SHA-256 digests.
DATA = {
    "south-building": {
        "archive_size": 419421847,
        "archive_sha256": (
            "d210016bd2de20936a5f02b87fd38a76bf0440c42d045231218372cf9db9a7a1"
        ),
        "count": 128,
        "credit": "Christopher Zach",
    },
    "gerrard-hall": {
        "archive_size": 1005335375,
        "archive_sha256": (
            "58db914f54da5c39c0938121a30e50b7f665281f6bc6f597a93579a1ec616268"
        ),
        "count": 100,
        "credit": None,
    },
}
CHUNK = 1024 * 1024


def fetch(url, path, size):
    request = urllib.request.Request(
        url, headers={"User-Agent": "cuMAP-dataset-fetcher/1"}
    )
    with urllib.request.urlopen(request, timeout=90) as response:
        if urlsplit(response.geturl()).scheme != "https":
            raise ValueError("Refusing an insecure download redirect")
        written = 0
        with path.open("xb") as out:
            while block := response.read(CHUNK):
                written += len(block)
                if written > size:
                    raise ValueError(f"Unexpected archive size for {path}")
                out.write(block)


def check_members(archive, name, count):
    """The pinned archives contain only photos, a DB and a text model."""
    allowed = re.compile(
        re.escape(name)
        + r"/(?:database\.db|images/[A-Za-z0-9_-]+\.JPG"
        + r"|sparse/(?:cameras|images|points3D)\.txt)"
    )
    folders = {name + "/", name + "/images/", name + "/sparse/"}
    names = set()
    for info in archive.infolist():
        if stat.S_ISLNK(info.external_attr >> 16):
            raise ValueError("Unexpected symlink in official dataset")
        if info.filename in folders:
            continue
        if not allowed.fullmatch(info.filename):
            raise ValueError(f"Unexpected archive entry {info.filename!r}")
        if info.filename.lower() in names:
            raise ValueError("Duplicate archive entry")
        names.add(info.filename.lower())
    if len(names) != count + 4:
        raise ValueError(f"Unexpected number of entries in {name}")


def verify(path, name, out=None):
    info = DATA[name]
    if path.stat().st_size != info["archive_size"]:
        raise ValueError(f"Size mismatch for {path}")
    digest = hashlib.sha256()
    # Verify and extract from the very same open handle.
    with path.open("rb") as src:
        while block := src.read(CHUNK):
            digest.update(block)
        if digest.hexdigest() != info["archive_sha256"]:
            raise ValueError(f"SHA-256 mismatch for {path}")
        with zipfile.ZipFile(src) as archive:
            check_members(archive, name, info["count"])
            if out is None:
                bad = archive.testzip()
                if bad is not None:
                    raise ValueError(f"ZIP CRC error in {bad}")
            else:
                (out / name).mkdir()
                for entry in archive.infolist():
                    if entry.is_dir():
                        continue
                    target = out / entry.filename
                    target.parent.mkdir(exist_ok=True)
                    with archive.open(entry) as f, target.open("xb") as dest:
                        shutil.copyfileobj(f, dest, length=CHUNK)
    return {
        **info,
        "name": name,
        "source": SOURCE,
        "url": RELEASE + name + ".zip",
        "license": (
            "No dataset-specific license found on the download page or in "
            "the archive. Local evaluation only."
        ),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--dataset", choices=[*DATA, "all"], default="south-building"
    )
    p.add_argument("--output", type=Path, help="New directory for downloads")
    p.add_argument("--archive-dir", type=Path, help="Read existing ZIPs offline")
    p.add_argument("--check-only", action="store_true", help="No writes")
    args = p.parse_args()
    if args.check_only:
        if args.output or not args.archive_dir:
            p.error("--check-only requires --archive-dir and no --output")
    elif args.output:
        args.output.mkdir(parents=True, exist_ok=False)
    else:
        p.error("Provide a new --output directory")
    selected = list(DATA) if args.dataset == "all" else [args.dataset]
    results = {}
    for name in selected:
        filename = name + ".zip"
        path = (args.archive_dir or args.output) / filename
        if not args.archive_dir:
            print("Downloading", RELEASE + filename, flush=True)
            fetch(RELEASE + filename, path, DATA[name]["archive_size"])
        info = verify(path, name, args.output)
        print(name, info["count"], "images", info["archive_sha256"])
        if args.output:
            with (args.output / (name + ".json")).open(
                "x", encoding="utf-8"
            ) as target:
                json.dump(info, target, indent=2)
                target.write("\n")
        results[name] = info
    if args.output:
        with (args.output / "manifest.json").open("x", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
