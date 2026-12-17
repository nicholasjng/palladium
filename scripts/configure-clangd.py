#!/usr/bin/env python3
"""Configure the stable CMake build tree used by clangd.

Package builds are isolated: their tree under `build/<wheel tag>` names the
Python and the jaxlib headers of a temporary environment. This tree,
`build/clangd`, is configured against the interpreter that runs the script,
so run it from the project environment.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = ROOT / "build" / "clangd"


def main() -> None:
    if importlib.util.find_spec("jax") is None:
        raise SystemExit("jax is missing; run: uv sync")

    subprocess.run(
        [
            "cmake",
            "-S",
            str(ROOT),
            "-B",
            str(BUILD_DIR),
            "-G",
            "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DPython_EXECUTABLE={sys.executable}",
            f"-DFETCHCONTENT_BASE_DIR={ROOT / 'build' / '_deps'}",
            "-DPALLADIUM_SYNC_COMPILE_COMMANDS=ON",
        ],
        check=True,
    )

    database = ROOT / "compile_commands.json"
    if database.is_symlink():
        database.unlink()
    subprocess.run(
        ["cmake", "--build", str(BUILD_DIR), "--target", "sync_compile_commands"],
        check=True,
    )


if __name__ == "__main__":
    main()
