#!/usr/bin/env bash
# Modified by Hygon Information Technology Co., Ltd., 2026.
set -euo pipefail
[[ "${SLURM_JOB_ID:-}" =~ ^[0-9]+$ ]] || { echo "Run inside a Slurm allocation." >&2; exit 2; }
[[ -z "${KVSERVE_NODE:-}" || "$(hostname -s)" == "${KVSERVE_NODE%%.*}" ]]
work=$(cd "$(dirname "$0")/.." && pwd -P)
image=${KVSERVE_VLLM_IMAGE:-sha256:58279db9e5bb9fe6c0e5c682c7be4c1987eca3102081e82f6c3a241a7c702e6f}
suite=${1:?unique tag}
concurrency=${2:-8}
selection=${3:-all}
[[ "$suite" =~ ^[a-z0-9-]+$ ]]
[[ "$concurrency" == 8 || "$concurrency" == 16 ]]
case "$selection" in
  all) profiles=(store-raw store-int4 l2-raw l2-int4) ;;
  store) profiles=(store-raw store-int4) ;;
  l2) profiles=(l2-raw l2-int4) ;;
  store-raw|store-int4|store-int8|store-mixhq4|store-mixhq4plain|l2-raw|l2-int4) profiles=("$selection") ;;
  *) exit 2 ;;
esac
run="$work/runner/$suite"
mkdir "$run"
master=codex-int4-mooncake-master-${SLURM_JOB_ID}
owner="codex-int4-c8-owner-$suite-${SLURM_JOB_ID}"
current=
master_started=0
owner_started=0
cleanup() {
  rc=$?
  trap - EXIT
  if [[ -n "$current" ]]; then
    docker logs "$current" > "$run/$current.log" 2>&1 || true
    docker stop -t 12 "$current" >/dev/null 2>&1 || true
  fi
  if (( owner_started )); then docker stop -t 10 "$owner" >/dev/null 2>&1 || true; fi
  if (( master_started )); then docker stop -t 10 "$master" >/dev/null 2>&1 || true; fi
  printf '%s\n' "$rc" > "$run/exit"
  exit "$rc"
}
trap cleanup EXIT
mark() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$run/status.log"; }
test "$(docker inspect -f '{{.State.Status}} {{index .Config.Labels "scnet.role"}}' "$master")" = "exited int4-mooncake-master"
for port in 18460 28551 28552 28553; do
  if ss -ltn "sport = :$port" | sed 1d | grep -q .; then exit 2; fi
done
docker start "$master" >/dev/null
master_started=1
for ((i=0; i<40; i++)); do ss -ltn 'sport = :28551' | sed 1d | grep -q . && break; sleep .5; done
ss -ltn 'sport = :28551' | sed 1d | grep -q .
owner_memory=52g
owner_segment=42949672960
if [[ "$concurrency" == 16 ]]; then owner_memory=100g; owner_segment=85899345920; fi
docker run -d --name "$owner" --restart=no --network host --ipc host \
  --label "scnet.job=${SLURM_JOB_ID:?}" --label scnet.role=realstore-owner --memory="$owner_memory" --memory-swap="$owner_memory" --cpus=4 \
  --cap-add IPC_LOCK --ulimit memlock=-1:-1 -v /opt/hyhal:/opt/hyhal:ro \
  -v /usr/local/hyhal:/usr/local/hyhal:ro -v "$work:/work" --entrypoint python3 "$image" \
  /work/mooncake_adapter/owner.py --master "${KVSERVE_STORE_IP:?Set KVSERVE_STORE_IP to the Store interface IPv4 address}:28551" --local-host "$KVSERVE_STORE_IP" \
  --segment-bytes "$owner_segment" --tenant-id gpu-store-connector-v1 >/dev/null
owner_started=1
for ((i=0; i<60; i++)); do
  ready=$(docker logs "$owner" 2>&1 | grep '"event": "owner_ready"' | tail -1 || true)
  [[ -n "$ready" ]] && break
  sleep 1
done
[[ -n "$ready" ]]
printf '%s\n' "$ready" > "$run/owner.json"
rpc=$(python3 -c 'import json,sys; print(json.load(sys.stdin)["rpc_endpoint"])' < "$run/owner.json")
data=$(python3 -c 'import json,sys; print(json.load(sys.stdin)["transfer_endpoint"])' < "$run/owner.json")

for profile in "${profiles[@]}"; do
  tag="$suite-$profile"
  mark "launching $profile"
  case "$profile" in
    store-*)
      arm=${profile#store-}
      current="codex-realstore-$arm-$tag-${SLURM_JOB_ID}"
      ARM="$arm" RUN_TAG="$tag" PROOF_OBJECTS=0 MAX_NUM_SEQS="$concurrency" ACTIVE_KV_BYTES=25769803776 \
        PROVIDER_RPC="$rpc" PROVIDER_DATA_ENDPOINT="$data" bash "$work/mooncake_adapter/launch.sh" ;;
    l2-raw)
      current="codex-int4-capacity-raw-$tag-${SLURM_JOB_ID}"
      RAW_CONTAINER_NAME="$current" MAX_NUM_SEQS="$concurrency" POOL_BYTES=25769803776 \
        GPU_L2_SCHED_EVENTS="/work/gpu_l2/$tag-scheduler.jsonl" \
        GPU_L2_MEMORY_EVENTS="/work/gpu_l2/$tag-memory.jsonl" bash "$work/runner/launch_baseline.sh" ;;
    l2-int4)
      current="codex-int4-gpul2-$tag-${SLURM_JOB_ID}"
      RUN_TAG="$tag" MAX_NUM_SEQS="$concurrency" TOTAL_KV_BYTES=25769803776 ACTIVE_KV_BYTES=12884901888 \
        L2_LEASE_MODE=request L2_NO_EVICT="${L2_NO_EVICT:-1}" L2_MATCHED_WORKSPACE=1 \
        L2_ENCODE_BACKEND=fused L2_RESTORE_BACKEND=paged bash "$work/gpu_l2/launch_compressed.sh" ;;
  esac
  for ((i=0; i<140; i++)); do
    if curl -fsS --max-time 2 http://127.0.0.1:18460/health >/dev/null 2>&1; then break; fi
    [[ $(docker inspect -f '{{.State.Running}}' "$current") == true ]]
    sleep 3
  done
  curl -fsS --max-time 3 http://127.0.0.1:18460/health >/dev/null
  mark "replaying $profile"
  docker exec "$current" timeout 2400s python3 -u /work/workload/replay_concurrent.py \
    --trace /work/workload/c48-qwen3-8b-8x5/trace.jsonl \
    --out "/work/workload/run-$tag" --url http://127.0.0.1:18460/v1/completions --concurrency "$concurrency" \
    > "$run/$profile-replay.log" 2>&1
  docker stop -t 15 "$current" >/dev/null
  docker logs "$current" > "$run/$current.log" 2>&1
  current=
  mark "completed $profile"
done
mark "all arms complete"
