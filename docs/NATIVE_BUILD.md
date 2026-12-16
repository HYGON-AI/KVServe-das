# 从源码准备原生库

Git 源码包把 96 个库路径改为本地生成，按文件内容去重后编译 79 份。其余 10 个路径继续使用原始、固定摘要的库。逐项来源和目标路径见 [原生库清单](../kvserve/operators/native_build.json)。

## 构建运行目录

在 [固定镜像](../images/README.md) 的 Linux x86_64 环境中使用干净的 Git 检出，保留 LF 和符号链接。完整构建需要 CPython 3.10 及开发头文件、对应的 HIP PyTorch、Ninja、DTK hipcc、C/C++ 编译器、Bash、nm 和 sha256sum。目标架构为 gfx936。请在容器内挂载源码和独立的可写输出目录；以下命令从仓库根目录执行，输出路径须尚不存在。

```bash
export PATH=/opt/dtk/bin:$PATH
python3 -B benchmarks/verify_package.py
python3 -B benchmarks/prepare_native.py /work/kvserve-runtime
cd /work/kvserve-runtime
python3 -B benchmarks/verify_package.py
```

构建工具先核对源包中每个文件和两个符号链接，再在外部临时目录编译。构建、导出符号与交付校验完成后才生成输出目录。将该目录复制到运行节点时须保留符号链接。后续命令从该目录运行，入口见 [评测说明](BENCHMARKS.md)。

只做质量评测时可单独生成一份包含 lc.so 的评测目录，无需构建 Store 或 P/D：

```bash
python3 -B benchmarks/prepare_native.py --quality-only /work/kvserve-quality
cd /work/kvserve-quality
bash run.sh --help
```

## 如何核对结果

- 构建前：根 MANIFEST.json 的 files 只记录随包文件。native_build 指向构建清单；清单的 reference_sha256 和 FP8 配方的 elf_sha256 指向历史二进制。源码包的 FILE_MAP 和 FP8 profile 保留原始目标和基准值。
- 构建时：[FP8 配方](../kvserve/operators/pd/fp8_128k/libraries.json) 同时记录源码摘要与原库动态导出符号的摘要（按名称去重、排序，逐行写入，包含末尾换行）。其余产物逐个检查所需接口。P0 按 HCU 模块名生成并加载。P/D 与 Store 的相同库只构建一次。
- 构建后：独立运行目录重新绑定 FP8 读端、运行配置和质量评测 SHA256SUMS。根 MANIFEST.json 的 local_build 保存源码清单摘要、生成库的实际摘要和 GPU 验证状态；独立质量包写入 NATIVE_BUILD.json。源码树和历史评测记录不被改写。
- 导出接口一致不能证明计算结果或性能一致。新构建需要另行做目标设备上的正确性和性能验证。原有 benchmarks/build_native.py 仅适用于已准备好的运行目录，用于单独重建 LC67 三个基础库。

## 暂时保留的库

以下 10 个路径对应 9 份不同的二进制文件。其中 7 个路径缺少匹配的源码，另 3 个路径已有源码，但缺少可确认的原始编译参数。构建工具会按原始 SHA-256 校验并复制这些库。路径相对于 `kvserve/native/`。

| 库路径 | 用途 | 重建障碍 | 需要补齐或确认的内容 |
| --- | --- | --- | --- |
| `pd/lc-build/liblc_runtime_opt.so` | LC 运行库 | 缺少源码 | 缺少 `lc_runtime_opt.hip`。需提供与原库匹配的融合内核源码和构建命令。 |
| `pd/libqwen-encode-current.so` | Qwen 编码 | 缺少源码 | 缺少 `qwen-encode-current.hip`。需提供导出 `qwen_lc_encode` 的当前版本。 |
| `pd/libqwen-restore-current.so` | Qwen 恢复 | 缺少源码 | 缺少 `qwen-restore-current.hip`。与基础写回库都导出 `qwen_lc_writeback`，但编译单元不同。 |
| `pd/libqwen-writeback-base.so` | Qwen 基础写回 | 缺少源码 | 缺少 `qwen-writeback.hip`。需提供基础版本的写回实现和构建命令。 |
| `pd/libqwen-fused-base.so` | Qwen 基础融合编解码 | 缺少源码 | 缺少基础版 `qwen-fused.hip`。需提供该版源码和编译选项。 |
| `pd/libqwen-fused.so` | Qwen 融合编解码 | 缺少源码 | 缺少对应的 `qwen-fused.hip`。与基础版的源文件名和导出接口相同，但二进制摘要不同，需分别核对版本。 |
| `store/libgdn130.so` | Store GDN 编解码 | 缺少源码 | 缺少 `gdn.hip`。Store 需要 `gdn_encode` 和 `gdn_decode`，现有 P/D 版导出的是 `pd_gdn130` 和 `pd_conv130`。 |
| `pd/packet127/libgroup127-restore.so` | P/D 分组恢复 | 编译参数待确认 | 已有 `group127_restore.hip`。需确认下列 7 个共用宏，另需 `FRAME_SCAN` 和 `RESTORE_ORDER`。 |
| `pd/packet127/libfp8-restore-value-precision-2.so` | P/D FP8 恢复 | 编译参数待确认 | 已有 `fp8_restore_value_precision.hip`。需确认下列 7 个共用宏的原始取值。 |
| `store/libfp8-restore-value-precision-2.so` | Store FP8 恢复 | 编译参数待确认 | 与 P/D 的同名库逐字节相同。确认同一份配方后可构建一次，分别部署到两处。 |

两份恢复源码位于 [packet127/source](../kvserve/operators/pd/packet127/source/)。7 个共用宏控制查表（`LUT_KEY`、`LUT_VALUE`）、寄存器使用（`REGISTER_KEY`、`REGISTER_VALUE`）、读入方式（`INGRESS_MODE`）、数据布局（`LC_LAYOUT`）和内核驻留配置（`RESTORE_OCC`）。请按各库的原始构建命令分别核对取值。

补齐源码或参数后，先核对导出接口，再在目标设备上对照原库检查编码帧和恢复结果。通过后更新[原生库清单](../kvserve/operators/native_build.json)和根清单，再移除对应预编译文件。
