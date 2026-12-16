# 兼容性清单

[逐文件记录](COMPATIBILITY_ALLOWLIST.json)列出兼容项的行号和内容哈希。设备命名的调参文件通过路径哈希关联到 `MANIFEST.json` 的文件索引。

- AITER 读取设备别名的大小写形式来选择镜像内调参表。动态查表依赖这些值和对应的配置文件名精确匹配。
- 固定的上游接口常量以及通用代码中表示带宽、图像宽度等含义的变量沿用原有名称。
- 编译器内建函数、LLVM 指令、Triton 汇编键、驱动库和导出符号使用工具链要求的名称。固定输入中的数字、运行指标和哈希保留原值。
- 外部镜像、Rust 扩展和原始实测日志由固定镜像或原交付提供。仓库提供结果摘要和校验值。复核 64K 实测时，用 `--reference-root` 指定原始交付目录。

## HCU 接口和历史交付

- 从交付脚本启动时，脚本会将原生库目录传入 `KVSERVE_HCU_NATIVE_DIR`。单独部署覆盖层时，请同步更新启动配置和运行目录；Python 入口为 `kvserve_v1.compression.runtime.hcu`，固定内存检查的设备参数为 `--hcu`。
- vLLM 的 P/D 日志与 Store 事件使用 HCU 名称。v1 对端握手仍按原格式计算指纹；日志核对工具同时接受历史前缀，比较完整的编码类型、版本和指纹。
- P0 由[构建入口](NATIVE_BUILD.md)生成，Store 按 HCU 模块名加载。更新时请重新生成运行目录，避免混用旧路径和新文件。
- 可用 `KVSERVE_VLLM_IMAGE` 指定已有镜像引用，镜像 ID 见 [env.sh](../vllm-performance/env.sh)。启用可选的解码 MoE 调参时，可用 `QWEN_DECODE_MOE_CONFIG` 指定主机上的 `moe-selection.json`，默认读取运行目录下的 `hcu-tune/moe-selection.json`。
- 启用 SGLang 张量调试时，请在运行镜像中提供 `msprobe.pytorch`，对应安装包为 `mindstudio-probe`。
- [源码映射](SOURCE_MAP.json) 中的 `source_sha256` 标识原文件。迁移前的路径可根据 `original_source_ref` 在对应 Git 提交的映射表中查找，末尾是 JSON Pointer。
