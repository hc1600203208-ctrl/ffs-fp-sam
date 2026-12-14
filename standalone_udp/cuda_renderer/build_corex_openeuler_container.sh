#!/usr/bin/env bash
# Run on the ARM64 CASTOS host. Build and probe inside an openEuler ARM64 image.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
if [[ $# -lt 2 ]]; then
  echo "usage: $0 <existing-assets-dir> <output-dir> [CUDA-SM|default] [extra nvcc flags...]" >&2
  exit 2
fi
if [[ "$(uname -m)" != aarch64 ]]; then
  echo "Run this wrapper on the native aarch64 satellite host, not an x86_64 emulator." >&2
  exit 2
fi
assets="$(realpath "$1")"
output="$(realpath -m "$2")"
arch="${3:-default}"
if [[ $# -ge 3 ]]; then shift 3; else shift "$#"; fi
if [[ "$arch" != default && ! "$arch" =~ ^[0-9]+$ ]]; then
  echo "CUDA-SM must be numeric or 'default'" >&2
  exit 2
fi
if [[ ! -f "$assets/calibration.txt" || ! -d "$assets/meshes" ]]; then
  echo "assets must contain calibration.txt and meshes/: $assets" >&2
  exit 2
fi
sdk="${COREX_HOME:-/usr/local/corex-4.1.3}"
if [[ ! -x "$sdk/bin/nvcc" ]]; then
  echo "CoreX nvcc missing: $sdk/bin/nvcc" >&2
  exit 2
fi
engine="${CONTAINER_CLI:-docker}"
image="${COREX_OE_IMAGE:-satellite-udp-builder:openeuler22sp3-aarch64}"
if ! "$engine" image inspect "$image" >/dev/null 2>&1; then
  echo "openEuler ARM64 builder image not found: $image" >&2
  exit 2
fi
mkdir -p "$output"
bundle="satellite_cuda_corex_openeuler22sp3_aarch64_${arch}"
if [[ -e "$output/$bundle" || -e "$output/$bundle.tar.gz" ]]; then
  echo "output bundle already exists: $output/$bundle" >&2
  exit 2
fi

# Privileged mode is used only for the initial vendor GPU access test. Replace
# it with vendor-documented device mounts before production deployment.
"$engine" run --rm --platform linux/arm64 --privileged --network host \
  -v "$repo:/workspace:ro" -v "$assets:/assets:ro" -v "$output:/out" \
  -v "$sdk:$sdk:ro" \
  -e CUDA_NVCC="$sdk/bin/nvcc" \
  -e CUDA_CUDART="${CUDA_CUDART:-static}" \
  -e CUDA_HOST_CXX="${CUDA_HOST_CXX:-}" \
  -e LD_LIBRARY_PATH="$sdk/lib64" \
  -e CUDA_ARCH="$arch" -e CUDA_BUNDLE="$bundle" \
  "$image" bash -lc '
    set -euo pipefail
    . /etc/os-release
    test "$ID" = openEuler
    test "$VERSION_ID" = 22.03
    case "$VERSION" in *LTS-SP3*) ;; *) echo "Expected openEuler 22.03 LTS-SP3" >&2; exit 1;; esac
    test "$(uname -m)" = aarch64
    echo "Container: $PRETTY_NAME, $(uname -m)"
    "$CUDA_NVCC" --version
    /workspace/standalone_udp/cuda_renderer/build.sh /assets "/out/$CUDA_BUNDLE" "$CUDA_ARCH" "$@"
    readelf -h "/out/$CUDA_BUNDLE/bin/satellite_renderer_cuda" | grep -q "Machine:.*AArch64"
    "/out/$CUDA_BUNDLE/bin/satellite_renderer_cuda" --probe
    "/out/$CUDA_BUNDLE/bin/satellite_renderer_cuda" --self-test-gpu \
      "/out/$CUDA_BUNDLE/assets" meshes/0/textured_mesh.obj /tmp/corex_gpu_check.png
    (cd "/out/$CUDA_BUNDLE" && sha256sum -c SHA256SUMS)
    tar -czf "/out/$CUDA_BUNDLE.tar.gz" -C /out "$CUDA_BUNDLE"
    sha256sum "/out/$CUDA_BUNDLE.tar.gz"
  ' corex-build "$@"
