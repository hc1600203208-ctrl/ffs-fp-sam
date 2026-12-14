#!/usr/bin/env bash
# Produce one runnable CUDA 12.2 x86_64 bundle and two openEuler ARM64 CoreX kits.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "usage: $0 <existing-assets-dir> [new-output-dir]" >&2
  exit 2
fi
assets="$(realpath "$1")"
output="$(realpath -m "${2:-$here/dist/three_stage_$(date +%Y%m%d)}")"
if [[ -e "$output" ]]; then
  echo "output directory already exists: $output" >&2
  exit 2
fi
mkdir -p "$output"

stage1="$output/stage1_ubuntu20_cuda122_sm86"
"$here/build_stage1_ubuntu20_cuda122.sh" "$assets" "$stage1"

for stage in stage2_corex_gpu stage3_corex_cpu_gpu; do
  case "$stage" in
    stage2_corex_gpu) backend=cuda;;
    stage3_corex_cpu_gpu) backend=cpu-heartbeat;;
  esac
  kit="$output/$stage"
  "$here/make_corex_transfer.sh" "$assets" "$kit" --include-image
  cp "$here/stage_target.sh" "$kit/stage_target.sh"
  cp "$here/DEPLOY_CUDA.txt" "$kit/DEPLOY_CUDA.txt"
  printf '%s\n' "$backend" > "$kit/MODE"
  cat > "$kit/STAGE.txt" <<TEXT
$stage: openEuler 22.03 LTS SP3 ARM64 container on the CASTOS host.
GPU SDK: target host CoreX 4.1.3 / CUDA 10.2. Requested backend: $backend.
This is an offline BUILD KIT, not a precompiled CoreX executable.
CoreX SDK and GPU driver are supplied by the target host, not this archive.
Run ./stage_target.sh build on the native ARM64 host. The builder performs
a real GPU probe and GPU mesh self-test before creating the application tarball.
Then run ./stage_target.sh run 50000. Check host ixsmi during operation.
TEXT
  (cd "$kit" && find . -maxdepth 1 -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
  tar -czf "$kit.tar.gz" -C "$output" "$stage"
done
(cd "$output" && sha256sum stage1_ubuntu20_cuda122_sm86.tar.gz \
  stage2_corex_gpu.tar.gz stage3_corex_cpu_gpu.tar.gz > SHA256SUMS)
echo "Three stage packages prepared: $output"
cat "$output/SHA256SUMS"
