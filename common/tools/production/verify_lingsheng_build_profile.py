#!/usr/bin/env python3
"""Validate the installed production toolchain identity; no local test execution."""
from __future__ import annotations

import hashlib
import pathlib
import platform
import subprocess
import sys


COMPILER = "/work_ssd/software/HPCKit/26.0.RC1/compiler/bisheng/bin/clang++"

MPICXX = (
    "/work_ssd/software/HPCKit/26.0.RC1/hmpi/bisheng/release/hmpi/bin/mpicxx"
)

MPIRUN = (
    "/work_ssd/software/HPCKit/26.0.RC1/hmpi/bisheng/release/hmpi/bin/mpirun"
)

LIBRARIES = (
    "/work_ssd/software/HPCKit/26.0.RC1/kml/bisheng/lib/sve512/"
    "libkscalapack_full.so",
    "/work_ssd/software/HPCKit/26.0.RC1/kml/bisheng/lib/sve512/"
    "libklapack_full.so",
    "/work_ssd/software/HPCKit/26.0.RC1/kml/bisheng/lib/sme/kblas/multi/"
    "libkblas.so.1.26.0.RC1",
    "/work_ssd/software/HPCKit/26.0.RC1/kml/bisheng/lib/sve512/"
    "libkservice.so.1.26.0.RC1",
)

SONAMES = (
    None,
    None,
    "libkblas.so.1",
    "libkservice.so.1",
)

HEADERS = {
    "/work_ssd/software/HPCKit/26.0.RC1/kml/bisheng/include/klapack.h":
        "a79ccbf76a5004391203af8ce653d68c1b6e922503f4ac5a47251e488f89fbc1",
    "/work_ssd/software/HPCKit/26.0.RC1/kml/bisheng/include/kscalapack.h":
        "d63b4a730e8a53142af912293d8a6b0ded8a91e10f841069edaf9be5415fba8a",
}

TOOL_HASHES = {
    COMPILER: "b180178c4f402e08d3be06e0d4eb03f9634ee76f0337fec54ca654088b9c00a6",
    MPICXX: "5988567f02da4466e68961a9e6f6368a5af0f6abb2a64656b0b5865c17f61f4d",
    MPIRUN: "d07534c2f70e87cfbfd114461fb478f5e0aa6caf526af4544ba06a2347610cf9",
}

LIBRARY_HASHES = {
    LIBRARIES[0]: "6481a05b8db6c034e31276c4ad6f6abef250393cd22b46be93ff1f3b533b0b45",
    LIBRARIES[1]: "a0f330c89c575124d77b45443dfad73c66514e617ea964984c77bdbe01999a82",
    LIBRARIES[2]: "c9b2f040c5b4756d426589956059e3865749cd8751eb3914c57d42a9e84ebf3c",
    LIBRARIES[3]: "f1620f4e1a773fd6cd21e686a1cebc87e37b5fd82baf30d8e460284054ee5bb9",
}

def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)

def verify_installed_files() -> None:
    require(
        platform.machine().lower() in {"aarch64", "arm64"},
        "LingSheng profile requires an AArch64 host",
    )
    for path, expected in {**TOOL_HASHES, **LIBRARY_HASHES, **HEADERS}.items():
        candidate = pathlib.Path(path)
        resolved = candidate.resolve(strict=True)
        require(resolved.is_file(), f"target is not a regular file: {path}")
        actual = hashlib.sha256(candidate.read_bytes()).hexdigest()
        require(actual == expected, f"SHA256 mismatch: {path}")
    for path, expected_soname in zip(LIBRARIES, SONAMES):
        completed = subprocess.run(
            ("readelf", "-d", path),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        require(completed.returncode == 0, f"readelf failed: {path}")
        soname_lines = tuple(
            line.strip() for line in completed.stdout.splitlines()
            if "(SONAME)" in line
        )
        if expected_soname is None:
            require(not soname_lines, f"unexpected SONAME: {path}: {soname_lines}")
        else:
            require(
                len(soname_lines) == 1 and
                f"Library soname: [{expected_soname}]" in soname_lines[0],
                f"SONAME mismatch: {path}: {soname_lines}",
            )


def main() -> int:
    try:
        if sys.argv[1:] != ["--verify-installed"]:
            raise ValueError("usage: verify_lingsheng_build_profile.py --verify-installed")
        verify_installed_files()
    except (AssertionError, OSError, ValueError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    print("LINGSHENG_INSTALLED_BUILD_PROFILE_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
