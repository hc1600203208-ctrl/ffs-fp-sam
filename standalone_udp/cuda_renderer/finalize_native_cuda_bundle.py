#!/usr/bin/env python3
"""Bundle a CoreX-built ARM64 renderer for direct openEuler execution."""

import argparse
import hashlib
import json
import platform
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path


VENDOR_PREFIXES = ("libcuda", "libcudart", "libcorex", "libix")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dependencies(binary):
    output = subprocess.check_output(["ldd", str(binary)], text=True)
    paths = set()
    for line in output.splitlines():
        if "not found" in line:
            raise RuntimeError(f"unresolved runtime dependency: {line.strip()}")
        match = re.search(r"=>\s+(/\S+)", line) or re.search(r"^\s*(/\S+)", line)
        if match:
            paths.add(Path(match.group(1)))
    return paths


def loader_for(binary):
    output = subprocess.check_output(["readelf", "-l", str(binary)], text=True)
    match = re.search(r"Requesting program interpreter: ([^\]]+)", output)
    if not match:
        raise RuntimeError("dynamic loader not found in ELF")
    loader = Path(match.group(1))
    if loader.name != "ld-linux-aarch64.so.1" or not loader.is_file():
        raise RuntimeError(f"expected openEuler ARM64 loader, got {loader}")
    return loader


def collect_licenses(destination, libraries):
    packages = set()
    for library in libraries:
        query = subprocess.run(
            ["rpm", "-qf", str(library.resolve()), "--qf", "%{NAME}\n"],
            capture_output=True, text=True,
        )
        if query.returncode:
            raise RuntimeError(f"no RPM owner/license metadata for bundled library: {library}")
        packages.add(query.stdout.strip())
    metadata = []
    for package in sorted(packages):
        fields = subprocess.check_output(
            ["rpm", "-q", package, "--qf", "%{NAME}|%{VERSION}|%{RELEASE}|%{LICENSE}\n"],
            text=True,
        ).strip().split("|", 3)
        metadata.append(dict(zip(("name", "version", "release", "license"), fields)))
        files = subprocess.check_output(["rpm", "-ql", package], text=True).splitlines()
        for filename in files:
            if not (filename.startswith("/usr/share/licenses/") or
                    filename.startswith(f"/usr/share/doc/{package}/")):
                continue
            source = Path(filename)
            if source.is_file():
                target = destination / package / source.relative_to("/")
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
    (destination / "runtime-packages.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def make_bundle(binary, kit, output, stage, backend, sdk):
    if platform.machine() != "aarch64" or platform.libc_ver()[1] != "2.34":
        raise RuntimeError("build the final runtime bundle natively on openEuler ARM64/glibc 2.34")
    if not (kit / "assets/calibration.txt").is_file():
        raise RuntimeError("kit assets are missing")
    header = subprocess.check_output(["readelf", "-h", str(binary)], text=True)
    if not re.search(r"Machine:\s+AArch64", header):
        raise RuntimeError("renderer binary is not AArch64 ELF")
    loader = loader_for(binary)
    libraries = dependencies(binary) | {loader}
    external = []
    bundled = []
    sdk = sdk.resolve()
    for library in sorted(libraries):
        if not library.is_file():
            raise RuntimeError(f"runtime dependency missing: {library}")
        name = library.name
        if name.startswith(VENDOR_PREFIXES) or library.resolve().is_relative_to(sdk):
            external.append(str(library))
        else:
            bundled.append(library)
    if loader not in bundled:
        raise RuntimeError("the ARM64 dynamic loader must be bundled")

    output.mkdir(parents=True, exist_ok=True)
    name = f"satellite_cuda_{stage}_openeuler22sp3_aarch64"
    if (output / name).exists() or (output / f"{name}.tar.gz").exists():
        raise RuntimeError(f"output exists: {output / name}")
    with tempfile.TemporaryDirectory(dir=output) as temporary:
        root = Path(temporary) / name
        (root / "bin").mkdir(parents=True)
        (root / "lib").mkdir()
        (root / "licenses").mkdir()
        shutil.copy2(binary, root / "bin/satellite_renderer_cuda")
        shutil.copytree(kit / "assets", root / "assets")
        for license_name in ("LICENSE", "NOTICE", "AUTHORS"):
            source = kit / "licenses" / license_name
            if source.is_file():
                shutil.copy2(source, root / "licenses" / license_name)
        for library in bundled:
            shutil.copy2(library.resolve(), root / "lib" / library.name)
        collect_licenses(root / "licenses", bundled)
        (root / "run_satellite.sh").write_text(
            '#!/usr/bin/env bash\nset -euo pipefail\n'
            'root="$(cd "$(dirname "$0")" && pwd)"\n'
            'sdk="${COREX_HOME:-/usr/local/corex-4.1.3}"\n'
            'export LD_LIBRARY_PATH="$sdk/lib64:$sdk/lib:${LD_LIBRARY_PATH:-}"\n'
            'if [[ "${1:-}" == --* ]]; then\n'
            '  exec "$root/lib/ld-linux-aarch64.so.1" --library-path '
            '"$root/lib:$LD_LIBRARY_PATH" "$root/bin/satellite_renderer_cuda" "$@"\n'
            'fi\n'
            'exec "$root/lib/ld-linux-aarch64.so.1" --library-path '
            f'"$root/lib:$LD_LIBRARY_PATH" "$root/bin/satellite_renderer_cuda" '
            f'"${{1:-50000}}" "$root/assets" "{backend}"\n',
            encoding="utf-8",
        )
        (root / "run_satellite.sh").chmod(0o755)
        (root / "DEPLOY.txt").write_text(
            f"Stage: {stage}; backend: {backend}\n"
            "Target: native openEuler 22.03 LTS SP3 ARM64 (CASTOS wrapper is acceptable).\n"
            "GPU driver and CoreX runtime must be installed on the target host.\n"
            "1. Verify: uname -m; cat /etc/os-release; sha256sum -c SHA256SUMS\n"
            "2. Probe: ./run_satellite.sh --probe\n"
            "3. GPU mesh test: ./run_satellite.sh --self-test-gpu assets "
            "meshes/0/textured_mesh.obj /tmp/satellite_gpu.png\n"
            "4. Stop the old satellite renderer, configure the Ethernet link, then "
            "run: ./run_satellite.sh 50000\n"
            "5. Start the unchanged ground App and tracker; check ACK, stereo images, "
            "truth and GPU activity with ixsmi.\n"
            "The renderer listens on all local IPv4 addresses; IP is not embedded.\n",
            encoding="utf-8",
        )
        files = {str(path.relative_to(root)): sha256(path)
                 for path in root.rglob("*") if path.is_file()}
        manifest = {
            "stage": stage, "backend": backend, "target": "openEuler 22.03 LTS SP3 ARM64",
            "machine": platform.machine(), "glibc": platform.libc_ver()[1],
            "loader": loader.name, "external_gpu_libraries": external,
            "files_sha256": files,
        }
        (root / "MANIFEST.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (root / "SHA256SUMS").write_text("".join(
            f"{sha256(path)}  {path.relative_to(root)}\n"
            for path in sorted(root.rglob("*")) if path.is_file() and path.name != "SHA256SUMS"
        ), encoding="utf-8")
        shutil.move(str(root), output / name)
    archive = output / f"{name}.tar.gz"
    with tarfile.open(archive, "w:gz") as stream:
        stream.add(output / name, arcname=name)
    (output / f"{name}.tar.gz.sha256").write_text(
        f"{sha256(archive)}  {archive.name}\n", encoding="utf-8"
    )
    print(f"Native runtime bundle: {archive}")
    if external:
        print("GPU libraries kept external on the target host:", *external, sep="\n  ")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--kit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("stage2", "stage3"), required=True)
    parser.add_argument("--backend", choices=("cuda", "cpu-heartbeat"), required=True)
    parser.add_argument("--sdk", type=Path, required=True)
    args = parser.parse_args()
    make_bundle(args.binary.resolve(), args.kit.resolve(), args.output.resolve(),
                args.stage, args.backend, args.sdk)


if __name__ == "__main__":
    main()
