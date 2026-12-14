#!/usr/bin/env bash
# Build and validate the CUDA renderer directly on the ARM64 openEuler host.
set -euo pipefail

root="$(cd "$(dirname "$0")" && pwd)"
if [[ "$(uname -m)" != aarch64 ]]; then
  echo "This build kit requires a native ARM64 target host." >&2
  exit 2
fi
if [[ "$(getconf GNU_LIBC_VERSION)" != 'glibc 2.34' ]]; then
  echo "Expected the openEuler 22.03 LTS SP3 glibc 2.34 environment." >&2
  exit 2
fi
cat /etc/os-release | head -5
for tool in g++ python3 readelf ldd rpm sha256sum; do
  command -v "$tool" >/dev/null || { echo "missing build tool: $tool" >&2; exit 2; }
done
python3 -c 'import sys; assert sys.version_info >= (3, 9), "Python >= 3.9 is required"'
(cd "$root" && sha256sum -c SHA256SUMS)

sdk="${COREX_HOME:-/usr/local/corex-4.1.3}"
nvcc="${CUDA_NVCC:-$sdk/bin/nvcc}"
if [[ ! -x "$nvcc" ]]; then
  echo "CoreX nvcc not found: $nvcc" >&2
  exit 2
fi
if [[ ! -d "$sdk/lib64" && ! -d "$sdk/lib" ]]; then
  echo "CoreX runtime libraries not found under $sdk" >&2
  exit 2
fi
export LD_LIBRARY_PATH="$sdk/lib64:$sdk/lib:${LD_LIBRARY_PATH:-}"
"$nvcc" --version
arch="${1:-default}"
if [[ $# -gt 0 ]]; then shift; fi
arch_flags=()
if [[ "$arch" == default ]]; then
  echo "Using the CoreX compiler default GPU target; GPU probe will verify execution."
elif [[ "$arch" =~ ^[0-9]+$ ]]; then
  arch_flags=("-arch=sm_${arch}")
else
  echo "First argument must be default or a vendor-confirmed numeric architecture." >&2
  exit 2
fi
cudart="${CUDA_CUDART:-shared}"
if [[ "$cudart" != static && "$cudart" != shared ]]; then
  echo "CUDA_CUDART must be static or shared." >&2
  exit 2
fi
build="$root/build"
if [[ -e "$build" ]]; then
  echo "Build directory already exists: $build (archive or remove it before retry)." >&2
  exit 2
fi
mkdir -p "$build"
compiler_flags=()
if [[ -n "${CUDA_HOST_CXX:-}" ]]; then compiler_flags+=("-ccbin=$CUDA_HOST_CXX"); fi
"$nvcc" -std=c++14 -O2 "${arch_flags[@]}" "$@" "-cudart=$cudart" \
  "${compiler_flags[@]}" -Xcompiler=-Wall,-Wextra,-pthread \
  -o "$build/satellite_renderer_cuda" \
  "$root/source/standalone_udp/cuda_renderer/satellite_renderer_cuda.cu"
readelf -h "$build/satellite_renderer_cuda" | grep -q 'Machine:.*AArch64'
"$build/satellite_renderer_cuda" --probe
first_mesh="$(head -n 1 "$root/assets/mesh_manifest.txt")"
"$build/satellite_renderer_cuda" --self-test-cpu \
  "$root/assets" "$first_mesh" "$build/self_test_cpu.png"
"$build/satellite_renderer_cuda" --self-test-gpu \
  "$root/assets" "$first_mesh" "$build/self_test_gpu.png"
test -s "$build/self_test_cpu.png"
test -s "$build/self_test_gpu.png"
backend="$(cat "$root/MODE")"
case "$backend" in cuda) stage=stage2;; cpu-heartbeat) stage=stage3;;
  *) echo "invalid bundle mode: $backend" >&2; exit 2;;
esac
python3 "$root/finalize_native_cuda_bundle.py" \
  --binary "$build/satellite_renderer_cuda" --kit "$root" \
  --output "$root/dist" --stage "$stage" --backend "$backend" --sdk "$sdk"
echo "Build passed. Extract the runtime tar.gz from $root/dist/ and use ./run_satellite.sh 50000."
