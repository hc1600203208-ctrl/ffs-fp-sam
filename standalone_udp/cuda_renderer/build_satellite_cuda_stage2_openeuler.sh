#!/usr/bin/env bash
# Prepare the offline native CoreX GPU renderer build kit in one command.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
config="$(realpath "${1:-$repo/fp/src/foundationpose_cpp/config/foundationpose_stereo_tracker_multi_bluegold_example.yaml}")"
output="$(realpath -m "${2:-$here/dist/build_$(date +%Y%m%d_%H%M%S)_$$}")"
if [[ ! -f "$config" ]]; then
  echo "Configuration file not found: $config" >&2
  exit 2
fi
if [[ -e "$output/satellite_cuda_stage2_openeuler22sp3_aarch64_buildkit" ||
      -e "$output/satellite_cuda_stage2_openeuler22sp3_aarch64_buildkit.tar.gz" ]]; then
  echo "Stage 2 output already exists under $output; choose a new output directory." >&2
  exit 2
fi
mkdir -p "$here/dist" "$output"
scratch="$(mktemp -d "$here/dist/.stage2_build_XXXXXXXX")"
trap 'rm -rf "$scratch"' EXIT
python3 "$here/prepare_config_assets.py" --config "$config" --output "$scratch/raw_assets"
python3 "$here/prepare_assets.py" --source "$scratch/raw_assets" --output "$scratch/assets"
python3 "$here/make_three_stage_native_packages.py" --stage stage2 \
  --assets-source "$scratch/assets" --output "$output"
(cd "$output" && sha256sum -c SHA256SUMS)
echo "Stage 2 offline build kit: $output/satellite_cuda_stage2_openeuler22sp3_aarch64_buildkit.tar.gz"
