"""Apply JAM's RoboTwin task initialization and SAPIEN UTF-8 fixes."""

import argparse
from importlib import metadata
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robotwin", type=Path, required=True)
    args = parser.parse_args()
    sim = args.robotwin.expanduser().resolve()
    if metadata.version("sapien") != "3.0.0b1":
        raise ValueError("Install the pinned RoboTwin dependencies before applying patches.")

    patch = ROOT / "environment/robotwin-task-init.patch"
    apply = ["git", "-C", str(sim), "apply"]
    if subprocess.run([*apply, "--reverse", "--check", str(patch)], capture_output=True).returncode:
        subprocess.run([*apply, str(patch)], check=True)

    # The upstream installer opens URDF and SRDF as UTF-8 on all locales.
    loader = Path(metadata.distribution("sapien").locate_file("sapien/wrapper/urdf_loader.py"))
    original = loader.read_text(encoding="utf-8")
    updated = original
    for name in ("urdf_file", "srdf_file"):
        updated = updated.replace(f'open({name}, "r")', f'open({name}, "r", encoding="utf-8")')
    if updated != original:
        loader.write_text(updated, encoding="utf-8")

    print("RoboTwin task and SAPIEN loader patches applied.")


if __name__ == "__main__":
    main()
