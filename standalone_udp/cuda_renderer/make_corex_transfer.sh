#!/usr/bin/env bash
# Prepare only the CUDA source, target assets, and optional ARM64 builder image.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "usage: $0 <existing-assets-dir> <new-output-dir> [--include-image]" >&2
  exit 2
fi
assets="$(realpath "$1")"
output="$2"
if [[ ! -f "$assets/calibration.txt" || ! -d "$assets/meshes" ]]; then
  echo "assets must contain calibration.txt and meshes/: $assets" >&2
  exit 2
fi
if [[ -e "$output" ]]; then
  echo "output directory already exists: $output" >&2
  exit 2
fi
if [[ $# -eq 3 && "$3" != --include-image ]]; then
  echo "unknown option: $3" >&2
  exit 2
fi

mkdir -p "$output"
output="$(realpath "$output")"
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
source_root="$scratch/satellite_cuda_source"
mkdir -p "$source_root/standalone_udp/include" "$source_root/standalone_udp/app" \
  "$source_root/standalone_udp/cuda_renderer"
cp "$repo/LICENSE" "$repo/NOTICE" "$source_root/"
cp "$repo/standalone_udp/include/sct_protocol.hpp" "$source_root/standalone_udp/include/"
cp "$repo/standalone_udp/app/udp_wire.py" "$repo/standalone_udp/app/sct_protocol.py" \
  "$source_root/standalone_udp/app/"
for name in build.sh build_corex_openeuler_container.sh run_corex_openeuler_container.sh make_corex_transfer.sh \
            run_satellite_cuda.sh prepare_assets.py satellite_renderer_cuda.cu \
            scene.hpp wire_png.hpp verify_udp.py DEPLOY_CUDA.txt; do
  cp "$here/$name" "$source_root/standalone_udp/cuda_renderer/"
done
tar -czf "$output/satellite_cuda_source.tar.gz" -C "$scratch" satellite_cuda_source
tar -czf "$output/satellite_cuda_assets.tar.gz" -C "$(dirname "$assets")" "$(basename "$assets")"

if [[ $# -eq 3 ]]; then
  engine="${CONTAINER_CLI:-docker}"
  image="${COREX_OE_IMAGE:-satellite-udp-builder:openeuler22sp3-aarch64}"
  architecture="$($engine image inspect "$image" --format '{{.Architecture}}')"
  if [[ "$architecture" != arm64 ]]; then
    echo "builder image is not ARM64: $image ($architecture)" >&2
    exit 2
  fi
  "$engine" save "$image" | gzip -1 > "$output/satellite_cuda_openeuler_builder_arm64.tar.gz"
fi

(cd "$output" && sha256sum ./*.tar.gz > SHA256SUMS)
echo "Prepared offline transfer files in $output"
cat "$output/SHA256SUMS"
