#!/usr/bin/env bash
# Modified by Hygon Information Technology Co., Ltd., 2026.
set -euo pipefail
[[ "${SLURM_JOB_ID:-}" =~ ^[0-9]+$ ]] || { echo "Run inside a Slurm allocation." >&2; exit 2; }
[[ -z "${KVSERVE_NODE:-}" || "$(hostname -s)" == "${KVSERVE_NODE%%.*}" ]]
name=codex-int4-mooncake-master-${SLURM_JOB_ID}
image=${KVSERVE_VLLM_IMAGE:-sha256:58279db9e5bb9fe6c0e5c682c7be4c1987eca3102081e82f6c3a241a7c702e6f}
if docker inspect "$name" >/dev/null 2>&1; then
  echo "Master container already exists; inspect it first." >&2; exit 2
fi
for port in 28551 28552 28553; do
  if ss -ltn "sport = :$port" | sed 1d | grep -q .; then
    echo "Port $port is busy." >&2; exit 2
  fi
done
docker run -d --name "$name" --restart=no --network host --ipc host \
  --label "scnet.job=${SLURM_JOB_ID:?}" --label scnet.role=int4-mooncake-master \
  --memory=2g --cpus=4 \
  -v /opt/hyhal:/opt/hyhal:ro -v /usr/local/hyhal:/usr/local/hyhal:ro \
  --entrypoint /bin/bash "$image" -lc \
  'chmod u+x /usr/local/lib/python3.10/dist-packages/mooncake/mooncake_master; exec /usr/local/lib/python3.10/dist-packages/mooncake/mooncake_master --rpc_port=28551 --metrics_port=28552 --http_metadata_server_port=28553 --logtostderr'
