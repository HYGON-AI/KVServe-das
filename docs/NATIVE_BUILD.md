# 从源码准备原生库

Git 源码包只分发源码和构建配方。完整运行目录包含 106 个库路径，其中 98 个路径由 80 份本地编译产物生成，另外 8 个路径由原构建方提供的 8 份外部库补齐。当前仓库提供独立质量评测的构建入口。完整运行包须取得经验证的替换件后组装。[原生库清单](../kvserve/operators/native_build.json)

## 构建运行目录

在 [固定镜像](../images/README.md) 的 Linux x86_64 环境中使用干净的 Git 检出，保留 LF 和符号链接。完整构建需要 CPython 3.10 及开发头文件、对应的 HIP PyTorch、Ninja、DTK hipcc、C/C++ 编译器、Bash、nm 和 sha256sum。目标架构为 gfx936。请在容器内挂载源码和独立的可写输出目录；以下命令从仓库根目录执行，输出路径须尚不存在。

```bash
export PATH=/opt/dtk/bin:$PATH
python3 -B benchmarks/verify_package.py
python3 -B benchmarks/prepare_native.py \
  --legacy-dtk \
  --external-libs /work/approved-libraries \
  --external-lock /work/approved-native.json \
  /work/kvserve-runtime
cd /work/kvserve-runtime
python3 -B benchmarks/verify_package.py
```

外部目录按库的文件名放置 8 份产物。由原构建方按可信渠道提供摘要文件，其中 `format` 为整数 `1`，`arch` 为 `gfx936`，`version` 为产物版本，`sha256` 为 8 个文件名到各自 64 位小写 SHA-256 的映射。历史摘要只用于识别已撤回产物，替换件使用独立确认的新摘要。

构建工具先核对源码包及符号链接，并汇总外部依赖缺失、摘要不符和产物内嵌地址命中。预检通过后才进入临时目录。导出符号、实际库和交付校验均通过后发布输出目录。复制运行目录时须保留符号链接。后续入口见[评测说明](BENCHMARKS.md)。

只做质量评测时可单独生成一份包含 lc.so 的评测目录，无需构建 Store 或 P/D：

```bash
python3 -B benchmarks/prepare_native.py --legacy-dtk --quality-only /work/kvserve-quality
cd /work/kvserve-quality
bash run.sh --help
```

## 如何核对结果

- 根清单的 `files` 只记录实物。`native_build` 指向构建清单，编译配方的参考摘要对应历史产物。源码包的 FP8 配置以 `null` 标记待补齐的外部库，实际运行时用安装后的摘要绑定。
- 构建时：[FP8 配方](../kvserve/operators/pd/fp8_128k/libraries.json) 同时记录源码摘要与原库动态导出符号的摘要（按名称去重、排序，逐行写入，包含末尾换行）。其余产物逐个检查所需接口。P0 按 HCU 模块名生成并加载。P/D 与 Store 的相同库只构建一次。
- 完成构建后重新绑定 FP8 读端、运行配置和质量评测校验值。运行目录的 `local_build` 记录源码清单摘要、外部库版本与摘要文件指纹、全部 106 个库路径的实际摘要和 GPU 验证状态。独立质量包写入 `NATIVE_BUILD.json`。
- 每个 ELF 按完整字节复扫，覆盖主机和嵌入的设备产物。发现已知旧地址或可识别的内网 URL 时终止构建。HIP 编译追加 `-fno-ident`。固定旧镜像的设备 bitcode 也携带编译器标识，需加 `--legacy-dtk`。该选项仅在临时目录重新生成含旧地址的设备 bitcode，移除 `llvm.ident`，保持镜像和原文件完整。工具链本身已清理时可省略此选项。
- 导出接口一致不能证明计算结果或性能一致。新构建需要另行做目标设备上的正确性和性能验证。原有 benchmarks/build_native.py 仅适用于已准备好的运行目录，用于单独重建 LC67 三个基础库。

## 待提供的外部库

以下 8 个部署路径各对应一份外部库。其中 7 个路径待确认匹配版本的源码，P/D 分组恢复库已有源码并待确认原始编译参数。路径相对于 `kvserve/native/`。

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

P/D 和 Store 共用的 `libfp8-restore-value-precision-2.so` 已登记原构建配方，源码和原产物均与交付基线摘要一致。该库编译一次，部署到两处。分组恢复的宏需依据它自己的构建命令核对。两份恢复源码见 [packet127/source](../kvserve/operators/pd/packet127/source/)。

取得源码配方或替换件后，应在目标设备上对照原库验证 P/D 的编码帧、恢复页和状态互通，以及 SSD 与 CPU 的实际缓存恢复。接口检查和静态扫描用于构建验收，实测结果另行登记。历史性能记录对应此前验收的运行包。
