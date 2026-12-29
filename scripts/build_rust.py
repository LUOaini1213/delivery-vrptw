"""Build the Rust version of the label search and put it next to the Python code.

    python scripts/build_rust.py            # needs cargo (https://rustup.rs) and a linker; then engine="rust" works
    python scripts/build_rust.py --remove   # back to pure Python

No further Python package is needed. The module is built for the stable Python interface (abi3), so one file
works for every Python from 3.11 on. It carries a fingerprint of the sources, so that the tests notice when the
sources have changed since.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys

from common import ROOT

from vrptw.engine import source_fingerprint

CRATE = ROOT / "rust"
TARGET = ROOT / "vrptw" / ("_labels.pyd" if sys.platform == "win32" else "_labels.abi3.so")
BUILT = {"win32": "vrptw_labels.dll", "darwin": "libvrptw_labels.dylib"}.get(sys.platform, "libvrptw_labels.so")


def build(crate=CRATE, target=TARGET, profile="release"):
    env = {**os.environ, "VRPTW_LABELS_SOURCE": source_fingerprint(crate), "PYO3_PYTHON": sys.executable,
           "PYO3_BUILD_EXTENSION_MODULE": "1"}         # Python loads the module, so it must not link libpython
    subprocess.run(["cargo", "build", "--profile", profile, "--locked", "--lib", "--features", "python",
                    "--manifest-path", str(crate / "Cargo.toml")], check=True, env=env)
    folder = env.get("CARGO_TARGET_DIR") or crate / "target"
    shutil.copy2(os.path.join(folder, "debug" if profile == "dev" else profile, BUILT), target)
    return target


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--remove", action="store_true")
    if ap.parse_args().remove:
        TARGET.unlink(missing_ok=True)
        print("removed; the Python version is used")
        return
    if shutil.which("cargo") is None:
        raise SystemExit("cargo was not found; install Rust from https://rustup.rs, or stay with the Python version")
    build()
    check = "from vrptw.engine import available_engines as a; print('engines:', ', '.join(a()))"
    subprocess.run([sys.executable, "-c", check], check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
