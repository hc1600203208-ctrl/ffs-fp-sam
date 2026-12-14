#!/usr/bin/env python3
"""Repack stage 1 and prepare native openEuler/CoreX stage 2/3 build kits."""

import argparse
import hashlib
import json
import shutil
import subprocess
import tarfile
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
NAMES = (
    "satellite_cuda_stage1_ubuntu20_x86_64",
    "satellite_cuda_stage2_openeuler22sp3_aarch64_buildkit",
    "satellite_cuda_stage3_openeuler22sp3_aarch64_buildkit",
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def seal(root, metadata):
    files = {str(path.relative_to(root)): sha256(path)
             for path in root.rglob("*") if path.is_file()}
    metadata["files_sha256"] = files
    (root / "MANIFEST.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (root / "SHA256SUMS").write_text("".join(
        f"{sha256(path)}  {path.relative_to(root)}\n"
        for path in sorted(root.rglob("*")) if path.is_file() and path.name != "SHA256SUMS"
    ), encoding="utf-8")
    archive = root.with_suffix(".tar.gz")
    with tarfile.open(archive, "w:gz") as stream:
        stream.add(root, arcname=root.name)
    print(f"{archive}: {sha256(archive)}")
    return archive


def project_licenses(destination):
    destination.mkdir(parents=True)
    for name in ("LICENSE", "NOTICE", "AUTHORS"):
        shutil.copy2(REPO / name, destination / name)


def stage1(source, ubuntu_licenses, cuda_copyright, output):
    name = NAMES[0]
    root = output / name
    root.mkdir()
    for item in ("bin", "lib", "assets"):
        shutil.copytree(source / item, root / item)
    shutil.copy2(HERE / "DEPLOY_CUDA.txt", root / "DEPLOY_CUDA.txt")
    project_licenses(root / "licenses")
    for source_file in ubuntu_licenses.glob("*.copyright"):
        shutil.copy2(source_file, root / "licenses" / source_file.name)
    shutil.copy2(cuda_copyright, root / "licenses/CUDA-cudart-dev-12-2.copyright")
    (root / "run_satellite.sh").write_text(
        '#!/usr/bin/env bash\nset -euo pipefail\n'
        'root="$(cd "$(dirname "$0")" && pwd)"\n'
        'library_path="$root/lib:${LD_LIBRARY_PATH:-}"\n'
        'if [[ "${1:-}" == --* ]]; then\n'
        '  exec "$root/lib/ld-linux-x86-64.so.2" --library-path "$library_path" '
        '"$root/bin/satellite_renderer_cuda" "$@"\n'
        'fi\n'
        'exec "$root/lib/ld-linux-x86-64.so.2" --library-path "$library_path" '
        '"$root/bin/satellite_renderer_cuda" "${1:-50000}" "$root/assets" cuda\n',
        encoding="utf-8",
    )
    (root / "run_satellite.sh").chmod(0o755)
    (root / "DEPLOY.txt").write_text(
        "Stage 1: Ubuntu 20.04 x86_64 + RTX 3060; native CUDA renderer.\n"
        "Built using CUDA Toolkit 12.2 for sm_86. No Docker is needed at deployment.\n"
        "1. Check uname -m, Ubuntu version, NVIDIA driver and nvidia-smi.\n"
        "2. Run sha256sum -c SHA256SUMS in this directory.\n"
        "3. Run ./run_satellite.sh --probe and ./run_satellite.sh --self-test-gpu "
        "assets meshes/0/textured_mesh.obj /tmp/satellite_gpu.png.\n"
        "4. Stop the old renderer, configure the Ethernet link and run "
        "./run_satellite.sh 50000.\n"
        "5. Start the unchanged ground App, click Configure and start satellite, "
        "then start the ground tracker.\n"
        "The GPU driver is supplied by the host. The program listens on all local "
        "IPv4 addresses; IP is not embedded.\n",
        encoding="utf-8",
    )
    binary = root / "bin/satellite_renderer_cuda"
    header = subprocess.check_output(["readelf", "-h", str(binary)], text=True)
    if "Advanced Micro Devices X86-64" not in header:
        raise RuntimeError("stage 1 binary is not x86_64")
    cubins = subprocess.check_output(["cuobjdump", "--list-elf", str(binary)], text=True)
    if "sm_86.cubin" not in cubins:
        raise RuntimeError("stage 1 binary does not contain sm_86 code")
    return seal(root, {
        "stage": "stage1", "status": "compiled; RTX 3060 target validation pending",
        "target": "Ubuntu 20.04 x86_64 + RTX 3060", "backend": "cuda",
        "loader": "ld-linux-x86-64.so.2", "external_gpu_dependencies": ["NVIDIA GPU driver"],
        "objects": ["assets/meshes/0/textured_mesh.obj", "assets/meshes/1/textured_mesh.obj"],
    })


def target_kit(stage, backend, source_assets, output):
    name = NAMES[1 if stage == "stage2" else 2]
    root = output / name
    root.mkdir()
    shutil.copytree(source_assets, root / "assets")
    shutil.copy2(HERE / "DEPLOY_CUDA.txt", root / "DEPLOY_CUDA.txt")
    project_licenses(root / "licenses")
    source = root / "source/standalone_udp"
    (source / "include").mkdir(parents=True)
    (source / "cuda_renderer").mkdir()
    shutil.copy2(REPO / "standalone_udp/include/sct_protocol.hpp", source / "include")
    for filename in ("satellite_renderer_cuda.cu", "scene.hpp", "wire_png.hpp"):
        shutil.copy2(HERE / filename, source / "cuda_renderer")
    shutil.copy2(HERE / "build_native_corex.sh", root / "build_satellite.sh")
    (root / "build_satellite.sh").chmod(0o755)
    shutil.copy2(HERE / "finalize_native_cuda_bundle.py", root)
    (root / "MODE").write_text(backend + "\n", encoding="ascii")
    (root / "DEPLOY.txt").write_text(
        f"{stage}: native openEuler 22.03 LTS SP3 ARM64, backend={backend}.\n"
        "CASTOS branding is acceptable if its user space is compatible with "
        "openEuler 22.03 LTS SP3/glibc 2.34.\n"
        "This is an OFFLINE SOURCE BUILD KIT. No executable or Docker image is "
        "included, because the build host has no CoreX SDK/GPU.\n"
        "Target prerequisites: installed CoreX 4.1.3/CUDA 10.2 SDK and driver, "
        "g++, Python >=3.9, binutils/readelf, ldd, rpm and tar. No network needed.\n"
        "1. Run uname -m; getconf GNU_LIBC_VERSION; verify CoreX nvcc and ixsmi.\n"
        "2. In this directory run sha256sum -c SHA256SUMS.\n"
        "3. Run ./build_satellite.sh default. It compiles natively, runs a GPU "
        "kernel probe plus CPU/GPU mesh self-tests, and creates a runtime bundle "
        "under dist/. Vendor-confirmed nvcc flags may follow 'default'.\n"
        "4. Extract the generated runtime tar.gz, verify its SHA256SUMS, run "
        "./run_satellite.sh --probe, then ./run_satellite.sh 50000.\n"
        "5. Start the unchanged ground App and tracker; check ACK, stereo images, "
        "truth and ixsmi GPU activity.\n"
        "The runtime package has bin/, lib/, assets/, licenses/, "
        "run_satellite.sh, MANIFEST.json and SHA256SUMS. CoreX proprietary "
        "libraries and the GPU driver remain installed on the target host.\n",
        encoding="utf-8",
    )
    return seal(root, {
        "stage": stage, "status": "requires native CoreX build and GPU validation",
        "target": "openEuler 22.03 LTS SP3 aarch64", "backend": backend,
        "external_gpu_dependencies": ["CoreX 4.1.3 SDK", "CoreX GPU driver"],
        "objects": ["assets/meshes/0/textured_mesh.obj", "assets/meshes/1/textured_mesh.obj"],
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("all", "stage1", "stage2", "stage3"), default="all")
    parser.add_argument("--stage1-source", type=Path,
                        help="previously compiled Ubuntu 20.04 CUDA 12.2 bundle")
    parser.add_argument("--assets-source", type=Path,
                        help="prepared calibration and meshes directory for stage 2/3")
    parser.add_argument("--ubuntu-licenses", type=Path)
    parser.add_argument("--cuda-copyright", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    stages = ("stage1", "stage2", "stage3") if args.stage == "all" else (args.stage,)
    source = args.stage1_source.resolve() if args.stage1_source else None
    if "stage1" in stages:
        if source is None or args.ubuntu_licenses is None or args.cuda_copyright is None:
            parser.error("stage1 requires --stage1-source, --ubuntu-licenses and --cuda-copyright")
        for path in (source / "bin/satellite_renderer_cuda", source / "assets/calibration.txt",
                     source / "lib/ld-linux-x86-64.so.2", args.cuda_copyright):
            if not path.is_file():
                raise FileNotFoundError(path)
        if not args.ubuntu_licenses.is_dir():
            raise FileNotFoundError(args.ubuntu_licenses)
    assets = args.assets_source.resolve() if args.assets_source else (source / "assets" if source else None)
    if any(stage in stages for stage in ("stage2", "stage3")):
        if assets is None:
            parser.error("stage2/3 require --assets-source or --stage1-source")
        for path in (assets / "calibration.txt", assets / "meshes"):
            if not path.exists():
                raise FileNotFoundError(path)
    if output.exists() and not output.is_dir():
        raise RuntimeError(f"output is not a directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    if "stage1" in stages:
        stage1(source, args.ubuntu_licenses, args.cuda_copyright, output)
    if "stage2" in stages:
        target_kit("stage2", "cuda", assets, output)
    if "stage3" in stages:
        target_kit("stage3", "cpu-heartbeat", assets, output)
    archives = sorted(output.glob("satellite_cuda_stage*.tar.gz"))
    (output / "SHA256SUMS").write_text("".join(
        f"{sha256(archive)}  {archive.name}\n" for archive in archives
    ), encoding="utf-8")
    print(f"Prepared {args.stage} native deployment package(s) in {output}")


if __name__ == "__main__":
    main()
