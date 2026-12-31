# SPDX-License-Identifier: BSD-3-Clause
"""Build a private x64 METIS 5.2.1 DLL from pinned, unmodified source tarballs.

Run in an x64 Native Tools Command Prompt for VS 2022.
python build_metis_tls.py --archives . --out tls-1
Omit --archives to download the two source archives from GitHub.
No files in either vcpkg or any COLMAP tree are changed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import urllib.request

# Source pins and checksums match the metis and gklib vcpkg portfiles.
PINS = {
    "METIS": (
        "a6e6a2cfa92f93a3ee2971ebc9ddfc3b0b581ab2",
        "c41168788c287ed9baea3c43c1ea8ef7d0bbdaa340a03cbbb5d0ba2d928d8a6d"
        "d83e2b77e7d3fabc58ac6d2b59a4be0492940e31460fe5e1807849cb98e80d2e",
        "LICENSE",
    ),
    "GKlib": (
        "6e7951358fd896e2abed7887196b6871aac9f2f8",
        "54ba87f2c47e025ada0fe6fe608d9d144df5cd13e97e71892dbba4d50cd96409"
        "add309937a540cdf8bd2632cbfbc0e22e080a32d114ba6037008c8676aa8d88d",
        "LICENSE.txt",
    ),
}

# Force the same MSVC TLS declaration for both storage and extern references.
# Use the compiler's modern inttypes.h instead of the historical GKlib shim.
PLATFORM = """#if !defined(_MSC_VER) || !defined(_M_X64)
#error Use an x64 MSVC developer environment
#endif
#include <inttypes.h>
#define _MSC_STDINT_H_
#define _MSC_INTTYPES_H_
#define __thread __declspec(thread)
"""


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--archives", type=Path)
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    dist = root / "dist"
    dist.mkdir()
    meta = {"sources": {}, "idx_bits": 32, "real_bits": 32,
            "thread_declaration": "__declspec(thread)",
            "compiler": shutil.which("cl.exe"),
            "build_script_sha256": digest(Path(__file__))}
    for name, (commit, sha, license_name) in PINS.items():
        url = f"https://codeload.github.com/KarypisLab/{name}/tar.gz/{commit}"
        prefix = f"{name}-{commit}"
        tar = (args.archives or root) / (prefix + ".tar.gz")
        if args.archives is None:
            with urllib.request.urlopen(url, timeout=120) as f:
                with tar.open("xb") as target:
                    shutil.copyfileobj(f, target)
        if hashlib.sha512(tar.read_bytes()).hexdigest() != sha:
            raise ValueError(f"SHA-512 mismatch {tar}")
        src = root / name
        src.mkdir()
        with tarfile.open(tar, "r:gz") as archive:
            for member in archive:
                if member.isdir():
                    continue
                filename = member.name
                if (not member.isfile() or not filename.startswith(prefix + "/")
                        or ":" in filename or "\\" in filename
                        or ".." in filename.split("/")):
                    raise ValueError(f"Unsafe archive member {filename}")
                path = src / filename[len(prefix) + 1:]
                path.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as data, path.open("xb") as out:
                    shutil.copyfileobj(data, out)
        license_file = dist / f"LICENSE-{name}.txt"
        shutil.copyfile(src / license_name, license_file)
        meta["sources"][name] = {
            "url": url, "commit": commit, "archive_sha512": sha,
            "archive_sha256": digest(tar),
            "license_sha256": digest(license_file)
        }

    shim = root / "msvc_tls.h"
    shim.write_text(PLATFORM, encoding="ascii")
    gklib = root / "GKlib"
    metis = root / "METIS"
    gk = root / "obj-gk"
    mt = root / "obj-metis"
    gk.mkdir()
    mt.mkdir()
    common = [
        "cl.exe", "/nologo", "/c", "/TC", "/O2", "/MD", "/MP4",
        "/DNDEBUG", "/DNDEBUG2", "/DWIN32", "/DMSC",
        "/D_CRT_SECURE_NO_DEPRECATE", "/DUSE_GKREGEX", "/FI" + str(shim),
        "/I" + str(gklib / "include"), "/I" + str(gklib / "include/win32")
    ]
    commands = [
        (gk, common + sorted((gklib / "src").glob("*.c"))
         + [gklib / "src/win32/adapt.c"]),
        (mt, common + ["/D_WINDLL", "/DIDXTYPEWIDTH=32", "/DREALTYPEWIDTH=32",
                       "/I" + str(metis / "include"),
                       "/I" + str(metis / "libmetis")]
         + sorted((metis / "libmetis").glob("*.c"))),
    ]

    def run(where, argv):
        argv = [str(s) for s in argv]
        with (root / "commands.txt").open("a", encoding="utf-8") as f:
            print(where, subprocess.list2cmdline(argv), file=f)
        subprocess.run(argv, cwd=where, check=True)

    for where, argv in commands:
        run(where, argv)
    run(gk, ["lib.exe", "/nologo", "/out:GKlib.lib"] + sorted(gk.glob("*.obj")))
    dll = dist / "metis.dll"
    run(mt, ["link.exe", "/nologo", "/dll", "/machine:x64", "/Brepro",
             "/out:" + str(dll), "/implib:metis.lib", gk / "GKlib.lib"]
        + sorted(mt.glob("*.obj")))
    meta["metis.dll_sha256"] = digest(dll)
    (dist / "provenance.json").write_text(json.dumps(meta, indent=2) + "\n",
                                           encoding="utf-8")
    print(dll, meta["metis.dll_sha256"])


if __name__ == "__main__":
    main()
