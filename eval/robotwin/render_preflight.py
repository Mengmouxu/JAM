"""Fail-fast validation for headless RoboTwin rendering on NVIDIA GPUs."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


DEFAULT_USERLIB_ROOT = Path.home() / ".cache" / "jam" / "nvidia_userlibs"


def kernel_driver_version():
    text = Path("/proc/driver/nvidia/version").read_text(encoding="utf-8")
    match = re.search(r"\b(\d+\.\d+\.\d+)\b", text)
    if match is None:
        raise RuntimeError("Could not parse NVIDIA driver version from /proc")
    return match.group(1)


def _contains_forbidden_cuda_library(root):
    return any(Path(root).rglob("libcuda.so*"))


def _driver_icd(manifests, library_name, version, ld_paths):
    """Find a system ICD whose vendor library matches the running driver."""
    for directory in manifests:
        for manifest in sorted(directory.glob("*nvidia*.json")):
            try:
                library = Path(json.loads(manifest.read_text(encoding="utf-8"))["ICD"]["library_path"])
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if not library.name.startswith(library_name):
                continue
            if library.is_absolute():
                candidates = [library]
            elif library.name == str(library):
                candidates = [
                    *(directory / library for directory in ld_paths),
                    *_ldconfig_paths(library.name),
                ]
            else:
                candidates = [manifest.parent / library]
            existing = next((path for path in candidates if path.is_file()), None)
            if existing is not None and existing.resolve().name == f"{library_name}.so.{version}":
                return manifest
    return None


def _ldconfig_paths(soname):
    ldconfig = shutil.which("ldconfig")
    if ldconfig is None and Path("/sbin/ldconfig").is_file():
        ldconfig = "/sbin/ldconfig"
    if not ldconfig:
        return []
    listing = subprocess.run([ldconfig, "-p"], capture_output=True, text=True, check=False)
    return [
        Path(line.split("=>", 1)[1].strip())
        for line in listing.stdout.splitlines()
        if line.lstrip().startswith(f"{soname} ") and "=>" in line
    ]


def render_library_environment(*, userlib_root=None):
    """Configure an isolated RoboTwin worker to use the host NVIDIA driver."""
    version = kernel_driver_version()
    env = os.environ.copy()
    env.pop("MUJOCO_GL", None)
    env.pop("PYOPENGL_PLATFORM", None)
    env["JAM_NVIDIA_DRIVER_VERSION"] = version

    override = userlib_root or os.environ.get("JAM_NVIDIA_USERLIBS")
    if not override:
        paths = [Path(item) for item in env.get("LD_LIBRARY_PATH", "").split(":") if item]
        vulkan = _driver_icd(
            [Path("/etc/vulkan/icd.d"), Path("/usr/share/vulkan/icd.d")],
            "libGLX_nvidia", version, paths,
        )
        egl = _driver_icd(
            [Path("/etc/glvnd/egl_vendor.d"), Path("/usr/share/glvnd/egl_vendor.d")],
            "libEGL_nvidia", version, paths,
        )
        if vulkan and egl:
            env["VK_ICD_FILENAMES"] = str(vulkan)
            env["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(egl)
            return env

    base = Path(override or DEFAULT_USERLIB_ROOT / version).expanduser().resolve()
    lib_dir = base / "lib"
    vulkan_icd = base / "share" / "vulkan" / "icd.d" / "nvidia_icd.json"
    egl_icd = base / "share" / "glvnd" / "egl_vendor.d" / "10_nvidia.json"
    required = [
        lib_dir / f"libGLX_nvidia.so.{version}",
        lib_dir / f"libEGL_nvidia.so.{version}",
        lib_dir / f"libnvidia-glcore.so.{version}",
        lib_dir / f"libnvidia-eglcore.so.{version}",
        lib_dir / f"libnvidia-glvkspirv.so.{version}",
        vulkan_icd,
        egl_icd,
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise RuntimeError(
            "Driver-matched RoboTwin rendering libraries are incomplete for "
            f"NVIDIA {version}: {missing}. Set JAM_NVIDIA_USERLIBS to a "
            "complete driver-matched directory; see docs/setup.md."
        )
    if _contains_forbidden_cuda_library(base):
        raise RuntimeError(
            f"{base} contains libcuda.so; JAM render userlibs must never shadow "
            "the kernel driver's CUDA library"
        )

    for icd, name in ((vulkan_icd, "libGLX_nvidia"), (egl_icd, "libEGL_nvidia")):
        payload = json.loads(icd.read_text(encoding="utf-8"))
        library = Path(payload["ICD"]["library_path"])
        expected = lib_dir / f"{name}.so.{version}"
        if not library.is_absolute() or library.resolve() != expected.resolve():
            raise RuntimeError(f"{icd} must reference {expected}")

    old_paths = [
        value
        for value in env.get("LD_LIBRARY_PATH", "").split(":")
        if value and value != str(lib_dir)
    ]
    env["LD_LIBRARY_PATH"] = ":".join([str(lib_dir), *old_paths])
    env["VK_ICD_FILENAMES"] = str(vulkan_icd)
    env["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(egl_icd)
    env["JAM_NVIDIA_USERLIBS"] = str(base)
    return env


def ensure_render_process_environment(*, userlib_root=None):
    """Re-exec once so the dynamic loader sees the selected libraries."""
    expected = render_library_environment(userlib_root=userlib_root)
    keys = (
        "LD_LIBRARY_PATH",
        "VK_ICD_FILENAMES",
        "__EGL_VENDOR_LIBRARY_FILENAMES",
        "JAM_NVIDIA_DRIVER_VERSION",
        "MUJOCO_GL",
        "PYOPENGL_PLATFORM",
    )
    if all(os.environ.get(key) == expected.get(key) for key in keys):
        return
    if os.environ.get("JAM_RENDER_ENV_READY") == "1":
        raise RuntimeError("RoboTwin render environment re-exec did not converge")
    expected["JAM_RENDER_ENV_READY"] = "1"
    os.execve(
        sys.executable,
        [sys.executable, *sys.orig_argv[1:]],
        expected,
    )


def _run_probe(command, *, env, timeout):
    result = subprocess.run(
        command,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=float(timeout),
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Render probe failed ({result.returncode}): {' '.join(command)}\n"
            f"{result.stdout[-4000:]}"
        )
    return result.stdout


def run_render_preflight(
    *,
    userlib_root=None,
    python_executable=None,
    render_device="cuda:0",
    check_vulkan=True,
):
    env = render_library_environment(userlib_root=userlib_root)
    vulkan_device = None
    vulkan_probe_error = None
    if check_vulkan:
        try:
            vulkan_output = _run_probe(
                ["vulkaninfo"],
                env=env,
                timeout=30,
            )
            match = re.search(r"deviceName\s*=\s*(NVIDIA[^\r\n]+)", vulkan_output)
            if match:
                vulkan_device = match.group(1).strip()
            else:
                vulkan_probe_error = "vulkaninfo did not expose an NVIDIA device"
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
            # SAPIEN owns the renderer used by evaluation and is the
            # authoritative probe. Old distro Vulkan loaders can reject a
            # working NVIDIA ICD before SAPIEN loads it itself.
            vulkan_probe_error = str(error)

    python_executable = str(python_executable or sys.executable)
    sapien_probe = r"""
import numpy as np
import sapien
import sys

assert sapien.__version__ == "3.0.0b1", sapien.__version__
render_device = sys.argv[1]
sapien.render.set_camera_shader_dir("rt")
scene = sapien.Scene([
    sapien.physx.PhysxCpuSystem(),
    sapien.render.RenderSystem(render_device),
])
scene.set_ambient_light([0.5, 0.5, 0.5])
cameras = []
for index in range(3):
    camera = scene.add_camera(
        name=f"jam_preflight_{index}",
        width=32,
        height=24,
        fovy=np.deg2rad(60.0),
        near=0.1,
        far=10.0,
    )
    cameras.append(camera)
scene.step()
scene.update_render()
for camera in cameras:
    camera.take_picture()
    color = camera.get_picture("Color")
    assert color.shape == (24, 32, 4), color.shape
print(f"JAM_SAPIEN_THREE_CAMERA_OK={sapien.__version__}")
print(f"JAM_SAPIEN_RENDER_CUDA_ID={scene.render_system.device.cuda_id}")
"""
    sapien_output = _run_probe(
        [python_executable, "-c", sapien_probe, str(render_device)],
        env=env,
        timeout=60,
    )
    match = re.search(r"JAM_SAPIEN_THREE_CAMERA_OK=([^\s]+)", sapien_output)
    if match is None:
        raise RuntimeError("SAPIEN probe completed without the success marker")
    render_match = re.search(
        r"JAM_SAPIEN_RENDER_CUDA_ID=(\d+)",
        sapien_output,
    )
    if render_match is None:
        raise RuntimeError(
            "SAPIEN probe completed without the render-device marker"
        )
    render_cuda_id = int(render_match.group(1))
    expected_cuda_id = int(str(render_device).split(":", 1)[1])
    if render_cuda_id != expected_cuda_id:
        raise RuntimeError(
            f"SAPIEN requested {render_device}, but selected "
            f"cuda:{render_cuda_id}"
        )
    return {
        "driver_version": env["JAM_NVIDIA_DRIVER_VERSION"],
        "userlib_root": env.get("JAM_NVIDIA_USERLIBS"),
        "vulkan_device": vulkan_device or ("sapien-validated" if check_vulkan else "manager-validated"),
        "vulkan_probe_error": vulkan_probe_error,
        "sapien_version": match.group(1),
        "render_device": f"cuda:{render_cuda_id}",
        "sapien_three_camera": True,
        "environment": {
            key: env[key]
            for key in (
                "LD_LIBRARY_PATH",
                "VK_ICD_FILENAMES",
                "__EGL_VENDOR_LIBRARY_FILENAMES",
            )
            if key in env
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--userlib_root", default=None)
    parser.add_argument("--json_out", default=None)
    parser.add_argument("--render_device", default="cuda:0")
    args = parser.parse_args()
    result = run_render_preflight(
        userlib_root=args.userlib_root,
        render_device=args.render_device,
    )
    payload = json.dumps(result, indent=2)
    print(payload)
    if args.json_out:
        path = Path(args.json_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
