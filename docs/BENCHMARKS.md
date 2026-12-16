# 性能评测与复现

本页说明如何运行 SGLang 的 Raw／KVServe 三场景配对测试。模型质量测试和 vLLM 性能测试分别见 [质量评测](../quality-evaluation/README.md) 和 [vLLM 性能评测](../vllm-performance/README.md)。

先按[原生库构建说明](NATIVE_BUILD.md)从源码构建运行包。本页三场景命令以完整运行目录为根目录。

## 64K 默认配置

| 场景 | 默认配置 | 旧版配置选项 |
| --- | --- | --- |
| P/D 分离 | 两端各 TP2，64K 总输入，20 并发，输出 4 token，`fp8-1214` | `--pd-codec-profile legacy` |
| SSD L3 恢复 | 单节点 TP4，64K 历史，8／16 并发，输出 16 token，`fp8-1214-split` | `--store-profile legacy` |
| HBM＋CPU 扩容 | 单节点 TP4，64K 历史，8／16 并发，输出 16 token，`fp8-1214-slab` | `--store-profile legacy` |

默认按 Raw、KVServe 顺序运行。每组计时 4 波。需要查看一个组时可用 `--group raw` 或 `--group kvserve`，只生成计划时省略 `--execute`。详见[三场景结果](results/README.md)和[优化说明](OPTIMIZATIONS.md)。

## 八卡配置

| 场景 | 资源与负载 |
| --- | --- |
| [P/D 分离](PD_TP8.md) | 两台节点，每台 8 卡、4 HCA。32K 总输入，40 并发，输出 4 token，两端 Graph 关闭。 |
| [SSD L3 恢复](STORE_TP8.md) | 单节点 8 卡和本地 NVMe。64K 历史，8 并发，输出 16 token。 |
| [HBM＋CPU 扩容](STORE_TP8.md) | 单节点 8 卡。128K 历史，16 并发，输出 16 token，使用自然 LRU 淘汰。 |

在已分配的 Slurm 作业中运行。两个 P/D 节点需通过同一绝对路径读取仓库和模型。脚本从作业选取节点，并从网卡获取 IPv4 地址。用 `--node` 和 `--decode-node` 可以指定作业中的节点。离线计划用示例地址。下列命令从构建后的运行目录执行。[固定镜像](../images/README.md)

```bash
export KVSERVE_MODEL_DIR=/path/to/model
JOB_ID='<Slurm 作业号>'

bash benchmarks/pd/run.sh --tp 8 --job-id "$JOB_ID" \
  --workdir "/dev/shm/kvserve-pd8-$(date +%Y%m%d-%H%M%S)" --execute

bash benchmarks/ssd_l3/run.sh --tp 8 --concurrency 8 --job-id "$JOB_ID" --execute

bash benchmarks/hbm_cpu_offload/run.sh --tp 8 --job-id "$JOB_ID" --execute
```

P/D TP8 先建立共享前缀和预热，Store 先为各会话建立历史。Store 默认为 Prefill Graph 关闭、Decode breakable Graph 开启。SSD 省略 `--concurrency` 会依次跑 8 和 16 并发。同一台节点上的两个 Store 场景请顺序运行。独立的 128K P/D 实验使用 `benchmarks/pd/run.sh --profile fp8-128k`，其拓扑与常规 TP8 预设不同。完整输入和长前缀参见 [P/D 完整输入](PD_FULL_INPUT.md)。

## 八卡配对实测

下表为 2026 年 12 月 1 日的结果。P/D 两端各 8 卡，两个 Store 场景均为单节点 8 卡。

| 场景 | 实测负载 | 输出吞吐 Raw → KVServe（token/s） | 吞吐倍数 | TTFT P50 降幅 | TTFT P95 降幅 |
| --- | --- | ---: | ---: | ---: | ---: |
| P/D 分离，KVServe 先跑 | 32K/C40 | 18.28 → 44.95 | 2.46× | 69.1% | 69.6% |
| P/D 分离，Raw 先跑 | 32K/C40 | 11.32 → 35.91 | 3.17× | 68.8% | 90.5% |
| SSD L3 恢复 | 64K/C8 | 5.41 → 27.89 | 5.16× | 84.6% | 82.1% |
| HBM＋CPU 扩容 | 128K/C16 | 2.00 → 28.84 | 14.43× | 89.0% | 94.1% |

吞吐倍数和 TTFT 降幅均以同一行的 Raw 为基准。每组正式计时 4 波。P/D 交换了运行次序，Raw 先跑的一次包含较慢波次，已计入整轮统计。[P/D 明细](results/TP8_PD_20261201.json) · [SSD 与扩容明细](results/TP8_STORE_20261201.json)

## 输出与自检

Store 默认写到执行节点的 `/dev/shm`。需要长期保留时，用 `--workdir` 指定仓库之外的新共享绝对路径。计划、配对结果和单组验收分别见 `PLAN.json`、`COMPARISON.csv`／`RESULTS.json` 和各组的 `QUALIFICATION.json`。

```bash
python3 -B benchmarks/verify_package.py
python3 -B benchmarks/check_delivery.py
```

`verify_package.py --images` 可额外校验镜像归档。启动计划审计见 `benchmarks/verify_release.py`，已分配节点上的参数与挂载审计见 `benchmarks/audit_package_cpu.py`。实现与验收见[接入架构](INTEGRATION.md)、[算子路径](ACTIVE_PATHS.md)、[验收范围](ACCEPTANCE.md)和[Raw 基线](RAW_BASELINE.md)。
