#!/usr/bin/env bash
# Build the RTX 3060 sm_86 satellite bundle against Ubuntu 20.04 and CUDA 12.2.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
if [[ $# -ne 2 ]]; then
  echo "usage: $0 <existing-assets-dir> <new-output-dir>" >&2
  exit 2
fi
if [[ "$(uname -m)" != x86_64 ]]; then
  echo "Stage 1 requires an x86_64 builder." >&2
  exit 2
fi
assets="$(realpath "$1")"
output="$(realpath -m "$2")"
if [[ ! -f "$assets/calibration.txt" || ! -d "$assets/meshes" ]]; then
  echo "assets must contain calibration.txt and meshes/: $assets" >&2
  exit 2
fi
if [[ -e "$output" || -e "$output.tar.gz" ]]; then
  echo "output already exists: $output" >&2
  exit 2
fi
engine="${CONTAINER_CLI:-docker}"
image="${STAGE1_CUDA_IMAGE:-nvidia/cuda:12.2.2-devel-ubuntu20.04}"
mkdir -p "$output/bin" "$output/lib" "$output/licenses"
python3 "$here/prepare_assets.py" --source "$assets" --output "$output/assets"

"$engine" run --rm --platform linux/amd64 \
  -v "$repo:/workspace:ro" -v "$output:/out" \
  "$image" bash -lc '
    set -euo pipefail
    . /etc/os-release
    test "$ID" = ubuntu
    test "$VERSION_ID" = 20.04
    /usr/local/cuda/bin/nvcc --version | grep -q "release 12.2"
    cp /usr/share/doc/cuda-cudart-dev-12-2/copyright \
      /out/licenses/CUDA-cudart-dev-12-2.copyright
    /usr/local/cuda/bin/nvcc -std=c++14 -O2 -arch=sm_86 -cudart=static \
      -Xcompiler=-Wall,-Wextra,-pthread \
      -o /out/bin/satellite_renderer_cuda \
      /workspace/standalone_udp/cuda_renderer/satellite_renderer_cuda.cu
    readelf -h /out/bin/satellite_renderer_cuda | grep -q "Machine:.*X86-64"
    interpreter="$(readelf -l /out/bin/satellite_renderer_cuda | sed -n "s/.*Requesting program interpreter: \([^]]*\)].*/\1/p")"
    test -n "$interpreter"
    cp -L "$interpreter" /out/lib/
    ldd /out/bin/satellite_renderer_cuda | awk '\''/=> \// {print $3} /^\// {print $1}'\'' | while read -r library; do
      cp -L "$library" /out/lib/
    done
    /out/bin/satellite_renderer_cuda --self-test-cpu \
      /out/assets meshes/0/textured_mesh.obj /tmp/stage1_cpu_check.png
    test -s /tmp/stage1_cpu_check.png
  '

cat > "$output/run_satellite_cuda.sh" <<'SCRIPT'
#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
library_path="$root/lib"
if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then library_path+=":$LD_LIBRARY_PATH"; fi
if [[ "${1:-}" == --* ]]; then
  exec "$root/lib/ld-linux-x86-64.so.2" --library-path "$library_path" \
    "$root/bin/satellite_renderer_cuda" "$@"
fi
exec "$root/lib/ld-linux-x86-64.so.2" --library-path "$library_path" \
  "$root/bin/satellite_renderer_cuda" "${1:-50000}" "$root/assets" "${2:-cuda}"
SCRIPT
chmod +x "$output/run_satellite_cuda.sh"
cp "$repo/LICENSE" "$repo/NOTICE" "$here/DEPLOY_CUDA.txt" "$output/"
cat > "$output/STAGE.txt" <<'TEXT'
Stage 1: Ubuntu 20.04 x86_64 + RTX 3060 (sm_86), built with CUDA Toolkit 12.2.
Run mode: cuda. Requires a compatible NVIDIA driver on the target.
The bundled C/C++ runtime libraries are from the Ubuntu 20.04 build image.
The NVIDIA GPU driver is not bundled. Verify --probe and GPU self-test on RTX 3060.
TEXT
(cd "$output" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
tar -czf "$output.tar.gz" -C "$(dirname "$output")" "$(basename "$output")"
sha256sum "$output.tar.gz"
