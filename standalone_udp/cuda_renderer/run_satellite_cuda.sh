#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
exec "$root/bin/satellite_renderer_cuda" "${1:-50000}" "$root/assets" "${2:-cuda}"
