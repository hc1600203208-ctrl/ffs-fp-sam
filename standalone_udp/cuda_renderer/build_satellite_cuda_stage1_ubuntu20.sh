#!/usr/bin/env bash
# Build an Ubuntu 20.04 / CUDA 12.2 / sm_86 runtime archive in one command.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
config="$(realpath "${1:-$repo/fp/src/foundationpose_cpp/config/foundationpose_stereo_tracker_multi_bluegold_example.yaml}")"
output="$(realpath -m "${2:-$here/dist/build_$(date +%Y%m%d_%H%M%S)_$$}")"
image="${STAGE1_CUDA_IMAGE:-nvidia/cuda:12.2.2-devel-ubuntu20.04}"
engine="${CONTAINER_CLI:-docker}"

if [[ "$(uname -m)" != x86_64 ]]; then
  echo "Stage 1 requires an x86_64 build host." >&2
  exit 2
fi
if [[ ! -f "$config" ]]; then
  echo "Configuration file not found: $config" >&2
  exit 2
fi
if [[ -e "$output/satellite_cuda_stage1_ubuntu20_x86_64" ||
      -e "$output/satellite_cuda_stage1_ubuntu20_x86_64.tar.gz" ]]; then
  echo "Stage 1 output already exists under $output; choose a new output directory." >&2
  exit 2
fi
mkdir -p "$here/dist" "$output"
scratch="$(mktemp -d "$here/dist/.stage1_build_XXXXXXXX")"
trap 'rm -rf "$scratch"' EXIT
python3 "$here/prepare_config_assets.py" --config "$config" --output "$scratch/raw_assets"
python3 "$here/prepare_assets.py" --source "$scratch/raw_assets" --output "$scratch/assets"
mkdir -p "$scratch/bin" "$scratch/lib" "$scratch/licenses"

"$engine" run --rm --platform linux/amd64 --user "$(id -u):$(id -g)" \
  -v "$repo:/workspace:ro" -v "$scratch:/work" \
  "$image" bash -lc '
    set -euo pipefail
    . /etc/os-release
    test "$ID" = ubuntu && test "$VERSION_ID" = 20.04
    /usr/local/cuda/bin/nvcc --version | grep -q "release 12.2"
    /usr/local/cuda/bin/nvcc -std=c++14 -O2 -arch=sm_86 -cudart=static \
      -Xcompiler=-Wall,-Wextra,-pthread \
      -o /work/bin/satellite_renderer_cuda \
      /workspace/standalone_udp/cuda_renderer/satellite_renderer_cuda.cu
    readelf -h /work/bin/satellite_renderer_cuda | grep -q "Machine:.*X86-64"
    /usr/local/cuda/bin/cuobjdump --list-elf /work/bin/satellite_renderer_cuda | grep -q sm_86
    interpreter="$(readelf -l /work/bin/satellite_renderer_cuda | sed -n "s/.*Requesting program interpreter: \([^]]*\)].*/\1/p")"
    test -n "$interpreter"
    cp -L "$interpreter" /work/lib/
    ldd /work/bin/satellite_renderer_cuda | awk '\''/=> \// {print $3} /^\// {print $1}'\'' | while read -r library; do
      cp -L "$library" /work/lib/
    done
    for package in libc6 libstdc++6 libgcc-s1 cuda-cudart-dev-12-2; do
      cp "/usr/share/doc/$package/copyright" "/work/licenses/$package.copyright"
    done
    first_mesh="$(head -n 1 /work/assets/mesh_manifest.txt)"
    /work/bin/satellite_renderer_cuda --self-test-cpu \
      /work/assets "$first_mesh" /work/cpu_check.png
    test -s /work/cpu_check.png
  '

python3 "$here/make_three_stage_native_packages.py" --stage stage1 \
  --binary "$scratch/bin/satellite_renderer_cuda" \
  --runtime-libs "$scratch/lib" --assets-source "$scratch/assets" \
  --ubuntu-licenses "$scratch/licenses" \
  --cuda-copyright "$scratch/licenses/cuda-cudart-dev-12-2.copyright" \
  --output "$output"
(cd "$output" && sha256sum -c SHA256SUMS)
echo "Stage 1 runtime archive: $output/satellite_cuda_stage1_ubuntu20_x86_64.tar.gz"
