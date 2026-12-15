#!/bin/bash
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
dst=$(realpath -m -- "${1:?output directory required}")
mkdir -p "$dst"
hipcc=$(command -v hipcc || echo /opt/dtk/bin/hipcc)
"$hipcc" -O3 -std=c++17 -fPIC -shared --offload-arch=gfx936 "$src/idx_rows.hip" -o "$dst/libpage-rows.so"
(cd "$dst" && sha256sum libpage-rows.so)
