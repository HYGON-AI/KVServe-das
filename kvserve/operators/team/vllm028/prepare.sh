#!/usr/bin/env bash
# Modified by Hygon Information Technology Co., Ltd., 2026.
# Run on an allocated node before launching either test.
set -euo pipefail
[[ "${SLURM_JOB_ID:-}" =~ ^[0-9]+$ ]] || { echo "Run inside a Slurm allocation." >&2; exit 2; }
[[ -z "${KVSERVE_NODE:-}" || "$(hostname -s)" == "${KVSERVE_NODE%%.*}" ]]
root=$(cd "$(dirname "$0")/.." && pwd -P)
kit=${KVSERVE_STORE_HANDOFF_DIR:-${KVSERVE_SHARED_DIR:-/srv/kvserve}/vllm-performance-dependencies}
image=${KVSERVE_VLLM_IMAGE:-sha256:58279db9e5bb9fe6c0e5c682c7be4c1987eca3102081e82f6c3a241a7c702e6f}
connector=/usr/local/lib/python3.10/dist-packages/vllm_hcu/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py
[[ ! -e "$root/store" && ! -e "$root/run/mooncake_connector.py" ]] || {
    echo "Use a fresh checkout or unpacked working directory for prepare." >&2; exit 2;
}
mkdir -p "$root/run"
tmp=$(mktemp -d "$root/run/prepare.XXXXXX")
trap 'rm -r -- "$tmp"' EXIT
docker run --rm --pull=never --network none --memory 128m --cpus 1 --entrypoint cat \
  "$image" "$connector" > "$tmp/connector.py"
python3 "$root/vllm028/patch_connector.py" "$tmp/connector.py" "$tmp/patched.py"
mkdir "$tmp/store"
archive=KVServe_vLLM_Mooncake_INT4_Handoff_20261117.tar.gz
(cd "$kit" && printf '%s  %s\n' \
  9dbe8b0eeea951ad998b78dcc88168316373c9e0cee3ffd8c2bf23e44e847557 "$archive" | sha256sum -c -)
tar -xzf "$kit/$archive" --strip-components=1 -C "$tmp/store"
(cd "$tmp/store" && sha256sum -c SHA256SUMS >/dev/null)
if [[ -d "$root/store_base" ]]; then
  cp -r "$root/store_base/." "$tmp/store/"
fi
cp -r "$root/src/kvserve_v1" "$tmp/store/"
# Build the optional P0/P1 operator chain once in the exact DTK/PyTorch image.
# Native binaries are intentionally kept out of Git and copied into each
# generated Store workspace. KVSERVE_BUILD_COMPOSABLE=0 skips this optional
# step for legacy INT4-only deployments.
if [[ "${KVSERVE_BUILD_COMPOSABLE:-1}" == 1 ]]; then
  mkdir -p "$root/run/native" "$tmp/store/native"
  if ! compgen -G "$root/run/native/kvserve_hcu_p0_hip_ops*.so" >/dev/null || \
     [[ ! -f "$root/run/native/libkvserve_hcu_p1_bitpack4.so" ]]; then
    docker run --rm --pull=never --network none --memory 12g --cpus 4 \
      -v /opt/hyhal:/opt/hyhal:ro -v /usr/local/hyhal:/usr/local/hyhal:ro \
      -v "$root/operators:/operators:ro" -v "$root/run/native:/native:rw" \
      -e MAX_JOBS=2 --entrypoint python3 "$image" \
      /operators/build_runtime.py --out /native
  fi
  cp "$root/run/native"/*.so "$tmp/store/native/"
fi
operators="$tmp/store/kvserve_v1/compression/runtime/hcu/operators"
if [[ ! -f "$operators/scnet_native_submit.cpython-310-x86_64-linux-gnu.so" ]]; then
  docker run --rm --pull=never --network none --memory 512m --cpus 1 \
    --user "$(id -u):$(id -g)" --volume "$operators:/build" --workdir /build \
    --entrypoint python3 "$image" setup.py build_ext --inplace --build-temp /tmp/native-temp --build-lib /tmp/native-lib
fi
python3 "$root/vllm028/patch_store.py" "$tmp/store/mooncake_adapter/store_adapter.py"
python3 - "$tmp/store/mooncake_adapter/launch.sh" <<'PY'
from pathlib import Path
from sys import argv
p = Path(argv[1])
s = p.read_text()
needle = 'PYTHONPATH="${native_path}'
if s.count(needle) == 1:
    s = s.replace(needle, 'PYTHONPATH="/work:${native_path}')
else:
    assert s.count('PYTHONPATH="/work:${native_path}') == 1
p.write_text(s)
PY
mv "$tmp/store" "$root/store"
mv "$tmp/patched.py" "$root/run/mooncake_connector.py"
