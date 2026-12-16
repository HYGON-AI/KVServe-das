#!/usr/bin/env bash
# Run from the login node or inside a Slurm allocation.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd -P)
PROFILE=${1:-int8}
TAG=${2:-kvserve-${PROFILE}-smoke-$(date +%s)}
[[ "$PROFILE" == int8 || "$PROFILE" == int4 || "$PROFILE" == raw || "$PROFILE" == mixhq4 || "$PROFILE" == mixhq4plain ]]
[[ "$TAG" =~ ^[a-z0-9-]+$ ]]
job_id=${KVSERVE_JOB_ID:-${SLURM_JOB_ID:?Set SLURM_JOB_ID or KVSERVE_JOB_ID}}
[[ "$job_id" =~ ^[0-9]+$ ]]
node_list=${SLURM_JOB_NODELIST:-}
if [[ "$job_id" != "${SLURM_JOB_ID:-}" || -z "$node_list" ]]; then
  node_list=$(squeue --noheader --jobs "$job_id" --format '%N')
fi
mapfile -t nodes < <(scontrol show hostnames "${node_list:?The allocation must have assigned nodes}")
prefill=${KVSERVE_NODE:-${nodes[0]:?A Prefill node is required}}
decode=${KVSERVE_PD_DECODE_NODE:-${nodes[1]:?A Decode node is required}}
[[ "$prefill" != "$decode" ]]
prefill_host=${KVSERVE_PD_PREFILL_IP:-$prefill}
decode_host=${KVSERVE_PD_DECODE_IP:-$decode}
pairs=("$prefill prefill" "$decode decode")
started=()
[[ -f "$ROOT/run/mooncake_connector.py" ]]
mkdir "$ROOT/run/$TAG"
finish() {
  rc=$?
  trap - EXIT
  for pair in "${started[@]}"; do
    read -r node role <<<"$pair"
    srun --jobid="$job_id" -N1 -n1 -c1 --overlap --exact -w "$node" \
      bash -lc "docker logs codex-kvsruntime-$TAG-$role > '$ROOT/run/$TAG/$role.log' 2>&1 || true; docker stop -t 10 codex-kvsruntime-$TAG-$role >/dev/null 2>&1 || true" </dev/null || true
  done
  if (( rc == 0 )); then
    if [[ "$PROFILE" == raw ]]; then
      python3 "$ROOT/vllm028/verify_native_pd.py" \
        "$ROOT/run/$TAG/results.json" \
        "$ROOT/run/$TAG/prefill.log" "$ROOT/run/$TAG/decode.log" \
        > "$ROOT/run/$TAG/verified.json" || rc=4
    else
      python3 "$ROOT/vllm028/verify_pd_logs.py" \
        "$ROOT/run/$TAG/results.json" \
        "$ROOT/run/$TAG/prefill.log" "$ROOT/run/$TAG/decode.log" \
        > "$ROOT/run/$TAG/verified.json" || rc=4
    fi
  fi
  echo "$rc" > "$ROOT/run/$TAG/exit-code"
  echo "P/D smoke exit=$rc logs=$ROOT/run/$TAG"
  exit "$rc"
}
trap finish EXIT
for pair in "${pairs[@]}"; do
  read -r node role <<<"$pair"
  echo "Launching $PROFILE/$role on $node"
  srun --jobid="$job_id" -N1 -n1 -c4 --overlap --exact -w "$node" \
    env KVSERVE_PD_EXPECTED_NODE="$node" bash "$ROOT/vllm028/launch_pd.sh" "$role" "$TAG" "$PROFILE" </dev/null
  started+=("$pair")
done
srun --jobid="$job_id" -N1 -n1 -c1 --overlap --exact -w "$prefill" \
  bash -c 'set -e; for spec in "$@"; do ready=0; for n in $(seq 1 100); do if curl -fsS --max-time 2 "http://$spec/health" >/dev/null 2>&1; then ready=1; break; fi; sleep 3; done; if (( !ready )); then echo "NOT_READY $spec"; exit 3; fi; echo "READY $spec"; done' \
  bash "$prefill_host:18660" "$decode_host:18661" </dev/null
srun --jobid="$job_id" -N1 -n1 -c1 --overlap --exact -w "$prefill" \
  python3 "$ROOT/vllm028/check_pd.py" "http://$prefill_host:18660" "http://$decode_host:18661" \
  "http://$prefill_host:19660" "$ROOT/run/$TAG/results.json" </dev/null
# Copy logs in finish() before checking the detailed event counts.
echo "P/D smoke completed successfully for $PROFILE"
