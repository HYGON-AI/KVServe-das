#!/bin/bash
set -euo pipefail
ops=$(cd -- "$(dirname -- "$0")/.." && pwd)
dst=$(realpath -m -- "$1")
mkdir -p "$dst"
hipcc=$(command -v hipcc || echo /opt/dtk/bin/hipcc)
python3 "$ops/store_r40/make_storage_r40.py" "$ops/selected153/compact140.hip" \
 "$ops/../../sglang/overlays/pd/fp8_128k/packet127-native/r40table.bin" "$dst/storage_r40.hip"
"$hipcc" -O3 -std=c++17 -fPIC -shared --offload-arch=gfx936 \
  -I"$ops/pd/packet127/source" -I"$ops/lc67" -I"$ops/lc67/include" -I"$ops/lc67/lc-source" \
  -DPACKET_MODE=1 -DLUT_KEY=1 -DLUT_VALUE=1 -DREGISTER_VALUE=1 -DFRAME_SCAN=1 -DINGRESS_MODE=1 \
  -DLC_LAYOUT=1 -DRESTORE_ORDER=2 -DREGISTER_KEY=1 -DRESTORE_OCC=3 \
  "$dst/storage_r40.hip" -o "$dst/libstore-r40.so"
(cd "$dst" && sha256sum libstore-r40.so storage_r40.hip)
