# 第三方声明（Third-Party Notices）

以下按本仓库实际携带的代码登记。组件有独立许可证、版权声明或作者清单时，请随对应代码一同保留。海光的版权声明仅适用于海光的原创贡献。

## KVServe

- 上游仓库：<https://github.com/hpdss-group/KVServe.git>，分支 `v1`，固定提交 [`388a7c5234de6e7a34ab10b0aa8abde718ee952f`](https://github.com/hpdss-group/KVServe/tree/388a7c5234de6e7a34ab10b0aa8abde718ee952f)。
- 许可证：[Apache-2.0](./LICENSE)；质量评测目录也保留了 [LICENSE-KVSERVE](./quality-evaluation/LICENSE-KVSERVE)。
- 本地路径：`kvserve/`、`benchmarks/`、`quality-evaluation/`、`vllm-performance/`。适配范围包括 HCU 编解码、跨节点传输、分层缓存及评测。这里列出的是项目基线，各目录还包含下列独立来源。

## HCU SGLang 与嵌套组件

- 仓库：[HYGON-AI/sglang-das](https://github.com/HYGON-AI/sglang-das.git)，对应提交 [`414c323ef3681a87dec34ee4427dca788458d2d3`](https://github.com/HYGON-AI/sglang-das/tree/414c323ef3681a87dec34ee4427dca788458d2d3)，上游为 [sgl-project/sglang](https://github.com/sgl-project/sglang)。
- 分发版本：`0.5.18+dtk2604.torch2110.2610211227.g414c32`。[VERSION.json](./sglang/VERSION.json) 记录了实际安装包和镜像摘要。`sglang/python/sglang/` 来自该安装包，含生成的版本文件和发布时的命名调整；`sglang/overlays/`、`sglang/raw_compat/` 和 `kvserve/adapters/` 包含缓存状态、传输和调度适配。
- 许可证：[Apache-2.0](./sglang/LICENSE)。保留 HCU SGLang 原有的 [NOTICE](./sglang/NOTICE) 和 [第三方声明](./sglang/THIRD_PARTY_NOTICES.md)。该声明描述其自身来源；本次分发的版本以本节所列安装包为准。

| 组件与来源 | 分发版本及本地路径 | 许可证与使用说明 |
| --- | --- | --- |
| [FlashAttention](https://github.com/Dao-AILab/flash-attention) | [HCU SGLang 固定快照中的 CuTe 实现](https://github.com/HYGON-AI/sglang-das/tree/414c323ef3681a87dec34ee4427dca788458d2d3/python/sglang/kernels/ops/attention/flash_attn/cute)，位于 [flash_attn/cute](./sglang/python/sglang/kernels/ops/attention/flash_attn/cute/) | 随包保留 [BSD-3-Clause](./sglang/python/sglang/kernels/ops/attention/flash_attn/cute/LICENSE) 和 [AUTHORS](./sglang/python/sglang/kernels/ops/attention/flash_attn/cute/AUTHORS)。 |
| [nvidia-ml-py](https://pypi.org/project/nvidia-ml-py/12.570.86/) / [FastVideo](https://github.com/hao-ai-lab/FastVideo) | 版本 12.570.86，随上述 SGLang 快照分发，见 [pynvml.py](./sglang/python/sglang/multimodal_gen/third_party/pynvml.py) | 文件内保留 NVIDIA 再分发条款和 FastVideo 的 Apache-2.0 适配标记；本仓调整了注释中的带宽表述。 |
| [Flash Linear Attention](https://github.com/fla-org/flash-linear-attention) | [GDN 覆盖层](./sglang/overlays/pd/gdn-overlay/) 取自下述交付快照，文件头记录了原始模块 | 针对 GDN 分块计算适配。保留 Songlin Yang、Yu Zhang 的声明和 [MIT 许可](./sglang/overlays/pd/gdn-overlay/LICENSE.FLA)。许可文本取自 [v0.4.2](https://github.com/fla-org/flash-linear-attention/blob/ca910f88529565b28b6e16465258f2e239a02dc7/LICENSE)。 |
| [vLLM](https://github.com/vllm-project/vllm) | [parallel_state.py](./sglang/overlays/pd/hc-kernels/parallel_state.py) 标注来源为 [v0.6.4.post1](https://github.com/vllm-project/vllm/blob/v0.6.4.post1/vllm/distributed/parallel_state.py)；另见 `vllm-performance/store_base/vllm_compat/` 与 `kvserve/operators/team/store_base/vllm_compat/` | Apache-2.0。保留文件内 vLLM 和 NVIDIA 的原始声明；[评测集成](./vllm-performance/README.md) 使用 HCU vLLM 0.28.1。 |

## LC Framework

- 仓库：<https://github.com/Burtscher/LC-framework.git>，固定提交 [`714da88410190662a003204d495e6443886ff748`](https://github.com/Burtscher/LC-framework/tree/714da88410190662a003204d495e6443886ff748/HIPversion)，使用 `HIPversion/` 的组件、预处理器、验证器和公共头文件。
- 许可证：BSD-3-Clause。Store 和 P/D 两份源代码的许可分别见 [lc67/lc-source/LICENSE](./kvserve/operators/lc67/lc-source/LICENSE) 和 [packet127/source/lc-source/LICENSE](./kvserve/operators/pd/packet127/source/lc-source/LICENSE)。
- 两处 `lc-source/` 中的 `include/macros.h` 与原版仅有换行差异。相邻的 `include/` 目录包含用于编解码集成的生成头文件和融合实现，保留原声明。`kvserve/operators/team/operators/build_support/` 下的两个符号链接复用 Store 版本。

## 集成交付代码的来源

Liuzedooong 发布的 KVServe 历史交付快照（GitHub 提交 [`1b32824c0b031c1085bd039894075bd7a677f25e`](https://api.github.com/repositories/1480200277/commits/1b32824c0b031c1085bd039894075bd7a677f25e)）可用于追溯评测脚本、算子、缓存适配和覆盖层。原集成版本 `a5a42c367937cffc3838aa4a8e22e6dafc1abc69` 见 [源码映射](./docs/SOURCE_MAP.json) 及 [vLLM 评测说明](./vllm-performance/README.md)。本仓增加了 FP8 交付路径，并调整了启动参数、路径和平台文案。快照用于标识来源，各组件的许可按原文件和随附许可确定。

- [AITER](https://github.com/ROCm/aiter) 相关的融合 MoE 实现及 LightOp INT8 接口取自上述交付快照，位于 `sglang/overlays/pd/` 下的 `image-base/`、`hc-kernels/`、`moe-overlay/`、`profiling/` 及其 FP8 派生路径；相关文件保留 Apache-2.0 标识和海光原有声明。
- [query122.py](./kvserve/adapters/pd/fp8_128k/lc-overlay/query122.py) 随 [FP8 集成版本](https://github.com/HYGON-AI/KVServe-das/blob/d6446de0c62b42d043c6548c877cce0246493acd/kvserve/adapters/pd/fp8_128k/lc-overlay/query122.py) 引入，用于分页 MQA 解码；原文件标注 MIT。
