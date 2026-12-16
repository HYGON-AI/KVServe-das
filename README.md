# KVServe DAS

**面向 SGLang 的 KV Cache 压缩与分层缓存。**

长上下文推理需要在节点、显存、内存和 SSD 之间传输和恢复大量 KV Cache。KVServe 在这些边界上对缓存进行压缩，在模型需要时恢复数据和状态，减少传输与存储开销，让服务以更低的延迟复用历史上下文。

## 三个核心场景

| 场景 | KVServe 带来的能力 |
| --- | --- |
| **Prefill / Decode 分离** | Prefill 端压缩并批量发送 KV，Decode 端恢复到推理所需的缓存页。复用共享前缀的压缩帧，减少重复编码和跨节点传输量。 |
| **SSD 缓存恢复** | 以压缩形式保存历史缓存，减少从 SSD 读取的字节。优先恢复模型最早依赖的状态，让后续读取和恢复与计算重叠。 |
| **HBM＋CPU 缓存扩容** | 显存优先保留活跃缓存，CPU 内存承载更大的历史缓存池。请求回访时按需恢复，减少因缓存淘汰而重算历史的机会。 |

## 无缝接入 SGLang

KVServe 接入 SGLang 的 **KV 传输和缓存管理路径**，通过 Mooncake Connector 和 Store 处理跨节点传输与分层缓存。应用侧继续使用 SGLang 的请求接口，服务侧沿用原有模型权重和推理流程。

编解码算子按模型的缓存布局适配。以 Qwen3.8 为例，主注意力 KV、QSA 数据和 GDN 状态分别压缩与恢复，PLE 状态精确保留。同一套实现覆盖节点间传输、SSD 恢复和 CPU 扩容，并提供 vLLM 集成的性能评测入口。[接入架构](docs/INTEGRATION.md)

## 从源码准备运行目录

在固定的 Linux DTK 镜像中，从仓库根目录运行 `python3 -B benchmarks/prepare_native.py /work/kvserve-runtime`，随后进入新生成的目录执行 SGLang 评测。只做质量评测时可加 `--quality-only`。构建环境、仍需随包提供的库和校验方式见[原生库构建说明](docs/NATIVE_BUILD.md)。

## 实测表现

在 Qwen3.8 的 64K 测试中，相比对应的 Raw 基线，**P/D 少传约 86%，SSD 少读约 82%**。在另一次 128K、16 并发的单节点八卡扩容测试中，**首 token 延迟 P95 降低 94.1%**。[64K 字节与计时明细](docs/results/FP8_20261214/README.md) · [八卡配对结果](docs/BENCHMARKS.md#八卡配对实测)

## 文档

- [性能评测与复现](docs/BENCHMARKS.md) · [镜像准备](images/README.md)
- [优化经验](OPTIMIZATION_GUIDE.md) · [GLM 5.3 Flash 适配指南](GLM_5_3_FLASH_PORTING.md)
- [模型质量评测](quality-evaluation/README.md) · [vLLM 性能评测](vllm-performance/README.md)

## 上游项目与许可证（Upstream Attribution）

KVServe DAS 基于 [KVServe](https://github.com/hpdss-group/KVServe) 开发，面向海光 HCU 适配 KV Cache 编解码、跨节点传输和分层缓存，并提供 SGLang 集成与 vLLM 评测工具。上游基线固定如下：

- **上游项目**：KVServe
- **上游仓库**：https://github.com/hpdss-group/KVServe.git
- **上游分支**：`v1`
- **上游 Commit**：[`388a7c5234de6e7a34ab10b0aa8abde718ee952f`](https://github.com/hpdss-group/KVServe/commit/388a7c5234de6e7a34ab10b0aa8abde718ee952f)
- **上游许可证**：[Apache-2.0](./LICENSE)

**Modified by Hygon Information Technology Co., Ltd.**

海光信息技术股份有限公司（Hygon Information Technology Co., Ltd.）对本项目的原创贡献和适配修改采用 Apache-2.0 许可证。上游及第三方代码保留各自的版权声明和许可条款，详见 [LICENSE](./LICENSE) 和 [NOTICE](./NOTICE)。

## 第三方声明（Third-Party Notices）

随仓库分发的 SGLang、FlashAttention 和 LC 等组件的来源、版本、使用路径及许可证见 [第三方声明](./THIRD_PARTY_NOTICES.md)。
