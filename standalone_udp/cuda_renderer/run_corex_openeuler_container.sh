#!/usr/bin/env bash
# Run the compiled ARM64 CUDA renderer inside the same openEuler image used to build it.
set -euo pipefail

if [[ $# -lt 1 || $# -gt 3 ]]; then
  echo "usage: $0 <compiled-bundle-dir> [cuda|cpu-heartbeat] [udp-port=50000]" >&2
  exit 2
fi
if [[ "$(uname -m)" != aarch64 ]]; then
  echo "Run on the native ARM64 satellite host." >&2
  exit 2
fi
bundle="$(realpath "$1")"
backend="${2:-cuda}"
port="${3:-50000}"
if [[ "$backend" != cuda && "$backend" != cpu-heartbeat ]]; then
  echo "backend must be cuda or cpu-heartbeat" >&2
  exit 2
fi
if [[ ! "$port" =~ ^[0-9]+$ || "$port" -lt 1 || "$port" -gt 65535 ]]; then
  echo "port must be in 1..65535" >&2
  exit 2
fi
if [[ ! -x "$bundle/bin/satellite_renderer_cuda" || ! -f "$bundle/SHA256SUMS" ]]; then
  echo "compiled bundle is incomplete: $bundle" >&2
  exit 2
fi
sdk="${COREX_HOME:-/usr/local/corex-4.1.3}"
if [[ ! -d "$sdk/lib64" ]]; then
  echo "CoreX runtime directory missing: $sdk/lib64" >&2
  exit 2
fi
engine="${CONTAINER_CLI:-docker}"
image="${COREX_OE_IMAGE:-satellite-udp-builder:openeuler22sp3-aarch64}"
"$engine" run --rm -i --platform linux/arm64 --privileged --network host \
  -v "$bundle:/bundle:ro" -v "$sdk:$sdk:ro" \
  -e LD_LIBRARY_PATH="$sdk/lib64" \
  -e CUDA_BACKEND="$backend" -e UDP_PORT="$port" \
  "$image" bash -lc '
    set -euo pipefail
    . /etc/os-release
    test "$ID" = openEuler
    test "$VERSION_ID" = 22.03
    case "$VERSION" in *LTS-SP3*) ;; *) exit 1;; esac
    test "$(uname -m)" = aarch64
    (cd /bundle && sha256sum -c SHA256SUMS)
    readelf -h /bundle/bin/satellite_renderer_cuda | grep -q "Machine:.*AArch64"
    /bundle/bin/satellite_renderer_cuda --probe
    exec /bundle/run_satellite_cuda.sh "$UDP_PORT" "$CUDA_BACKEND"
  '
