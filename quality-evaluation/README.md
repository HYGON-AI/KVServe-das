# KVServe Quality Evaluation

From a clean checkout, run `python3 -B benchmarks/prepare_native.py --legacy-dtk --quality-only /work/kvserve-quality` in the pinned build image at the repository root. Use the new directory as the evaluation package. A [full runtime build](../docs/NATIVE_BUILD.md) also prepares this directory under `quality-evaluation/`.

Evaluate Qwen3.8 Flash Next W4A8 with the same HCU SGLang 0.5.18 image as the delivery package. Each run uses four HCUs on one node (TP4) and compares the fixed compression preset against a BF16 baseline on the same engine. [Delivery image setup](../images/README.md)

## Run

On a SCNet compute node in an active Slurm allocation, enter the prepared evaluation package and pass the dataset name, four idle physical HCU IDs, and a writable absolute output path. The launcher reads the Slurm job information from the environment.

```bash
cd /work/kvserve-quality
bash run.sh gpqa-diamond 0,1,2,3 "/srv/kvserve/$USER-sglang-quality/gpqa"
```

Use `aime` or `openmrcr` with a separate output directory for either of the other datasets. The full set runs by default. Use `--limit N` for the first N items, or repeat the same command with the same output path to resume. The launcher prints the container name and output path. Read `report.json` when the run finishes.

The launcher uses the SCNet defaults below. On another system, set these variables to the corresponding copies.

| Variable | Default path and contents |
|---|---|
| `EVAL_COHORTS` | `/srv/kvserve/kvsearch-fp8-e5m2-20261125/cohorts` contains a frozen `prepared.json` under each dataset directory. |
| `EVAL_PROMPTS` | `/srv/kvserve/kvsearch-qwen38-v2/data` contains OpenMRCR conversations under `prompts/`. |
| `EVAL_MODEL` | `/srv/kvserve/models/Qwen3.8-Flash-Next-w4a8-slimquant-ngram-int8-mtp` contains the model weights and tokenizer. |

On the login node, run `bash run.sh openmrcr --check` from the prepared evaluation package to verify the package, dataset files, and model fingerprints.

## Fixed compression presets

| Dataset argument | Frozen set | Main attention K/V |
|---|---|---|
| `gpqa-diamond` | 198 questions | Uniform 4-bit affine across the full prefill |
| `aime` | AIME 2025 I and II, 30 questions | Uniform 4-bit affine across the full prefill |
| `openmrcr` | 300 items | 4/2-bit MixHQ. The 4-bit tier covers the referenced conversation turn and required boundaries, then fills to 40% with the most recent tokens. Falls back to uniform 4-bit if the reference cannot be resolved or the required tokens exceed the budget. |

All three presets disable Hadamard, quantize K by channel and V by token, and use INT4 affine with a group size of 64 for GDN recurrent and convolution state. Auxiliary cache stays in its native format, and LC handles lossless encoding. The compressed arm encodes and restores the full prefill state before the first decode forward. The output directory contains per-item scores for both arms and per-rank restore records.
