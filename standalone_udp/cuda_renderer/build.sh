#!/usr/bin/env bash
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
if [[ $# -lt 3 ]]; then
  echo "usage: CUDA_NVCC=/path/to/nvcc $0 <existing-assets-dir> <output-dir> <CUDA-SM|default> [extra nvcc flags...]" >&2
  echo "examples: 86 for RTX 3060; default omits -arch for a vendor compiler pending --probe" >&2
  exit 2
fi
asset_source="$(realpath "$1")"
output="$2"
arch="$3"
extra_options=("${@:4}")
arch_options=()
if [[ "$arch" == default ]]; then
  echo "Using compiler default GPU target; a successful build does not prove device compatibility." >&2
elif [[ "$arch" =~ ^[0-9]+$ ]]; then
  arch_options=("-arch=sm_${arch}")
else
  echo "CUDA-SM must be numeric (e.g. 86 for RTX 3060) or 'default'" >&2
  exit 2
fi
cuda_root="${CUDA_HOME:-/usr/local/cuda}"
nvcc="${CUDA_NVCC:-$cuda_root/bin/nvcc}"
cudart="${CUDA_CUDART:-static}"
if [[ "$cudart" != static && "$cudart" != shared ]]; then
  echo "CUDA_CUDART must be static or shared" >&2
  exit 2
fi
if [[ ! -x "$nvcc" ]]; then
  echo "nvcc not found: $nvcc" >&2
  exit 2
fi
if [[ ! -f "$asset_source/calibration.txt" || ! -d "$asset_source/meshes" ]]; then
  echo "source must contain calibration.txt and meshes/" >&2
  exit 2
fi
if [[ -e "$output" ]]; then
  echo "output directory already exists; choose a new one or remove it explicitly: $output" >&2
  exit 2
fi
mkdir -p "$output/bin"
compiler_options=()
if [[ -n "${CUDA_HOST_CXX:-}" ]]; then compiler_options+=("-ccbin=$CUDA_HOST_CXX"); fi
"$nvcc" -std=c++14 -O2 "${arch_options[@]}" "${extra_options[@]}" "-cudart=$cudart" \
  "${compiler_options[@]}" -Xcompiler=-Wall,-Wextra,-pthread \
  -o "$output/bin/satellite_renderer_cuda" "$here/satellite_renderer_cuda.cu"
python3 "$here/prepare_assets.py" --source "$asset_source" --output "$output/assets"
cp "$here/run_satellite_cuda.sh" "$output/run_satellite_cuda.sh"
cp "$here/DEPLOY_CUDA.txt" "$output/DEPLOY_CUDA.txt"
cp "$repo/LICENSE" "$repo/NOTICE" "$output/"
(cd "$output" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
echo "Built: $output"
echo "Runtime dynamic libraries:"
ldd "$output/bin/satellite_renderer_cuda"
