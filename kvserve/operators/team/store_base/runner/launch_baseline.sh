#!/usr/bin/env bash
# Modified by Hygon Information Technology Co., Ltd., 2026.
set -euo pipefail

# Run only within the user's existing allocation. This starts the uncompressed
# prefix-cache baseline and owns exactly one GPU; it never alters the hold job.
[[ "${SLURM_JOB_ID:-}" =~ ^[0-9]+$ ]] || { echo "Run inside a Slurm allocation." >&2; exit 2; }
[[ -z "${KVSERVE_NODE:-}" || "$(hostname -s)" == "${KVSERVE_NODE%%.*}" ]]
image=${KVSERVE_VLLM_IMAGE:-sha256:58279db9e5bb9fe6c0e5c682c7be4c1987eca3102081e82f6c3a241a7c702e6f}
name=${RAW_CONTAINER_NAME:-codex-int4-capacity-raw-${SLURM_JOB_ID}}
work=$(cd "$(dirname "$0")/.." && pwd -P)
model=/srv/kvserve/models/Qwen3-8B
port=18460
pool_bytes=${POOL_BYTES:-12884901888} # 12 GiB total GPU KV budget
events=${GPU_L2_SCHED_EVENTS:-/work/gpu_l2/raw-scheduler.jsonl}
memory_events=${GPU_L2_MEMORY_EVENTS:-/work/gpu_l2/raw-memory.jsonl}
case "$name" in codex-int4-capacity-raw-*) ;; *) echo 'Invalid task-owned name' >&2; exit 2;; esac

docker image inspect "$image" >/dev/null
[[ -r "$model/config.json" && -d "$work" ]]
if docker inspect "$name" >/dev/null 2>&1; then
  echo "Container name already exists; inspect it before reuse." >&2; exit 2
fi
if ss -ltn "sport = :$port" | sed 1d | grep -q .; then
  echo "Port $port is busy." >&2; exit 2
fi
if ! /usr/local/hyhal/bin/hy-smi | awk '$1 == 4 {ok=($6 == "0%" && $7 == "0.0%")} END {exit !ok}'; then
  echo 'Physical HCU 4 is not idle; refusing to start.' >&2; exit 2
fi

docker run -d --name "$name" --restart=no --network host --ipc host \
  --label "scnet.job=${SLURM_JOB_ID:?}" --label scnet.role=int4-capacity-raw \
  --memory=90g --memory-swap=90g --cpus=16 --group-add video \
  --cap-add SYS_PTRACE --cap-add IPC_LOCK --ulimit memlock=-1:-1 \
  --security-opt seccomp=unconfined \
  --device /dev/kfd --device /dev/mkfd --device /dev/dri \
  -v /opt/hyhal:/opt/hyhal:ro -v /usr/local/hyhal:/usr/local/hyhal:ro \
  -v "$model:/models/qwen:ro" -v "$work:/work" \
  -e ROCR_VISIBLE_DEVICES=4 -e HIP_VISIBLE_DEVICES=0 \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e TOKENIZERS_PARALLELISM=false -e OMP_NUM_THREADS=1 \
  -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600 -e PYTHONUNBUFFERED=1 \
  -e PYTHONPATH=/work/gpu_l2:/work/kernel -e PYTHONDONTWRITEBYTECODE=1 \
  -e GPU_L2_SCHED_EVENTS="$events" \
  -e GPU_L2_MEMORY_EVENTS="$memory_events" \
  -e TRITON_CACHE_DIR=/tmp/triton-int4-capacity \
  --entrypoint /bin/bash "$image" -lc \
  "exec vllm serve /models/qwen --host 0.0.0.0 --port $port --served-model-name qwen3-8b --dtype bfloat16 --tensor-parallel-size 1 --distributed-executor-backend uni --max-model-len 40960 --max-num-seqs ${MAX_NUM_SEQS:-4} --max-num-batched-tokens 32768 --gpu-memory-utilization 0.80 --kv-cache-memory-bytes=$pool_bytes --enable-prefix-caching --enable-prompt-tokens-details --enforce-eager --trust-remote-code"
