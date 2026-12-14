#!/usr/bin/env bash
# Entry point shipped in the stage 2 and stage 3 offline transfer kits.
set -euo pipefail

root="$(cd "$(dirname "$0")" && pwd)"
if [[ $# -lt 1 ]]; then
  echo "usage: $0 build [vendor-arch|default] [extra nvcc flags...] | run [udp-port=50000]" >&2
  exit 2
fi
if [[ "$(uname -m)" != aarch64 ]]; then
  echo "This kit must be built and run on a native ARM64 host." >&2
  exit 2
fi
backend="$(cat "$root/MODE")"
if [[ "$backend" != cuda && "$backend" != cpu-heartbeat ]]; then
  echo "invalid stage mode: $backend" >&2
  exit 2
fi
cd "$root"
sha256sum -c SHA256SUMS
work="$root/work"
case "$1" in
  build)
    shift
    arch="${1:-default}"
    if [[ $# -gt 0 ]]; then shift; fi
    if [[ -e "$work" ]]; then
      echo "work/ already exists; archive or remove it explicitly before rebuilding." >&2
      exit 2
    fi
    mkdir -p "$work"
    tar -xzf satellite_cuda_source.tar.gz -C "$work"
    tar -xzf satellite_cuda_assets.tar.gz -C "$work"
    if [[ -f satellite_cuda_openeuler_builder_arm64.tar.gz ]]; then
      gzip -dc satellite_cuda_openeuler_builder_arm64.tar.gz | "${CONTAINER_CLI:-docker}" load
    fi
    "$work/satellite_cuda_source/standalone_udp/cuda_renderer/build_corex_openeuler_container.sh" \
      "$work/assets" "$work/output" "$arch" "$@"
    printf '%s\n' "$arch" > "$work/ARCH"
    echo "Build and GPU self-test passed in openEuler; bundle: $work/output/satellite_cuda_corex_openeuler22sp3_aarch64_${arch}.tar.gz"
    ;;
  run)
    if [[ $# -gt 2 ]]; then echo "usage: $0 run [udp-port=50000]" >&2; exit 2; fi
    port="${2:-50000}"
    if [[ ! -f "$work/ARCH" ]]; then
      echo "Run build first; no validated CoreX bundle is present." >&2
      exit 2
    fi
    arch="$(cat "$work/ARCH")"
    "$work/satellite_cuda_source/standalone_udp/cuda_renderer/run_corex_openeuler_container.sh" \
      "$work/output/satellite_cuda_corex_openeuler22sp3_aarch64_${arch}" "$backend" "$port"
    ;;
  *) echo "unknown command: $1" >&2; exit 2;;
esac
