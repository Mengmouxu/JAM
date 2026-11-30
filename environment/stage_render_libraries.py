"""Stage the running NVIDIA driver's graphics libraries for RoboTwin."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import urllib.request

from eval.robotwin.render_preflight import kernel_driver_version, render_library_environment

REQUIRED_LIBRARIES = (
    "libGLX_nvidia", "libEGL_nvidia", "libnvidia-glcore", "libnvidia-eglcore",
    "libnvidia-glvkspirv",
)
ADDITIONAL_LIBRARIES = (
    "libnvidia-glsi", "libnvidia-tls", "libnvidia-rtcore", "libnvidia-allocator",
    "libnvidia-gpucomp",
)
SYSTEM_LIBRARY_DIRS = (
    Path("/usr/lib/x86_64-linux-gnu"), Path("/usr/lib64"), Path("/usr/lib"),
    Path("/usr/local/nvidia/lib64"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runfile", type=Path, help="Extract graphics libraries from this NVIDIA installer")
    parser.add_argument("--download", action="store_true", help="Download the running driver version if needed")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    version = kernel_driver_version()
    output = (args.output or Path.home() / ".cache/jam/nvidia_userlibs" / version).expanduser().resolve()
    required = [f"{name}.so.{version}" for name in REQUIRED_LIBRARIES]
    filenames = [*required, *(f"{name}.so.{version}" for name in ADDITIONAL_LIBRARIES)]
    selected = {
        name: next((directory / name for directory in SYSTEM_LIBRARY_DIRS if (directory / name).is_file()), None)
        for name in filenames
    }
    with tempfile.TemporaryDirectory(prefix="jam-render-") as temporary:
        temp = Path(temporary)
        runfile = args.runfile
        if runfile is None and not all(selected[name] for name in required):
            if not args.download:
                raise RuntimeError("System graphics libraries are incomplete. Pass --runfile or --download.")
            runfile = temp / "driver.run"
            url = f"https://us.download.nvidia.com/XFree86/Linux-x86_64/{version}/NVIDIA-Linux-x86_64-{version}.run"
            urllib.request.urlretrieve(url, runfile)

        if runfile is not None:
            extracted = temp / "extracted"
            subprocess.run(["sh", str(runfile.expanduser().resolve()), "--extract-only", "--target", str(extracted)], check=True)
            selected = {name: next(extracted.rglob(name), None) for name in filenames}

        missing = [name for name in required if selected[name] is None]
        if missing:
            raise RuntimeError(f"Driver package is missing graphics libraries for NVIDIA {version}: {missing}")
        library_dir = output / "lib"
        library_dir.mkdir(parents=True, exist_ok=True)
        for name, source in selected.items():
            if source is not None:
                shutil.copyfile(source, library_dir / name)
        for name, soname in (
            ("libGLX_nvidia", "libGLX_nvidia.so.0"),
            ("libEGL_nvidia", "libEGL_nvidia.so.0"),
            ("libnvidia-allocator", "libnvidia-allocator.so.1"),
        ):
            target = f"{name}.so.{version}"
            link = library_dir / soname
            if selected[target] and not link.is_symlink() and not link.exists():
                link.symlink_to(target)

    for relative, fields in (
        ("share/vulkan/icd.d/nvidia_icd.json", {"library_path": str(library_dir / required[0]), "api_version": "1.3.242"}),
        ("share/glvnd/egl_vendor.d/10_nvidia.json", {"library_path": str(library_dir / required[1])}),
    ):
        manifest = output / relative
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps({"file_format_version": "1.0.0", "ICD": fields}, indent=2) + "\n", encoding="utf-8")
    render_library_environment(userlib_root=output)
    print(f"Render libraries validated: {output}")
    print(f"Set JAM_NVIDIA_USERLIBS to {output} to select this directory explicitly.")


if __name__ == "__main__":
    main()
