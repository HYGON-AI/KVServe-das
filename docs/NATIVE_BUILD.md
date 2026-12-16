# 从源码准备原生库

Git 源码包提供全部原生库的源码和构建配方。完整运行目录包含 106 个库路径，由 88 份本地编译产物生成。质量评测可单独构建。[原生库清单](../kvserve/operators/native_build.json)

## 构建运行目录

在 [固定镜像](../images/README.md) 的 Linux x86_64 环境中使用干净的 Git 检出，保留 LF 和符号链接。完整构建需要 CPython 3.10 及开发头文件、对应的 HIP PyTorch、Ninja、DTK hipcc、C/C++ 编译器、Bash、nm 和 sha256sum。目标架构为 gfx936。请在容器内挂载源码和独立的可写输出目录；以下命令从仓库根目录执行，输出路径须尚不存在。

```bash
export PATH=/opt/dtk/bin:$PATH
python3 -B benchmarks/verify_package.py
python3 -B benchmarks/prepare_native.py --legacy-dtk /work/kvserve-runtime
cd /work/kvserve-runtime
python3 -B benchmarks/verify_package.py
```

构建工具先核对源码包及符号链接，再在临时目录编译。通过导出接口、ELF 复扫和运行包清单校验后才发布输出目录。复制运行目录时须保留符号链接。后续入口见[评测说明](BENCHMARKS.md)。

只做质量评测时可单独生成一份包含 lc.so 的评测目录，无需构建 Store 或 P/D：

```bash
python3 -B benchmarks/prepare_native.py --legacy-dtk --quality-only /work/kvserve-quality
cd /work/kvserve-quality
bash run.sh --help
```

## 如何核对结果

- 根清单的 `files` 只记录实物。`native_build` 指向构建清单，配方的参考摘要对应历史产物。组装运行目录时，使用新编译产物的实际摘要绑定 FP8 配置。
- 构建时：[FP8 配方](../kvserve/operators/pd/fp8_128k/libraries.json) 同时记录源码摘要与原库动态导出符号的摘要（按名称去重、排序，逐行写入，包含末尾换行）。其余产物逐个检查所需接口。P0 按 HCU 模块名生成并加载。P/D 与 Store 的相同库只构建一次。
- 完成构建后重新绑定 FP8 读端、运行配置和质量评测校验值。运行目录的 `local_build` 记录源码清单摘要、全部 106 个库路径的实际摘要和 GPU 验证状态。独立质量包写入 `NATIVE_BUILD.json`。
- 每个 ELF 按完整字节复扫，覆盖主机和嵌入的设备产物。发现已知旧地址或可识别的内网 URL 时终止构建。HIP 编译追加 `-fno-ident`。固定旧镜像的设备 bitcode 也携带编译器标识，需加 `--legacy-dtk`。该选项仅在临时目录重新生成含旧地址的设备 bitcode，移除 `llvm.ident`，保持镜像和原文件完整。工具链本身已清理时可省略此选项。
- 导出接口一致不能证明计算结果或性能一致。新构建需要另行做目标设备上的正确性和性能验证。原有 benchmarks/build_native.py 仅适用于已准备好的运行目录，用于单独重建 LC67 三个基础库。

## 补齐的原生库配方

- LC 运行库沿用原交付的直接编码和图计划分支。Qwen 编码、恢复、基础写回和两版融合算子按各自源码构建。[Qwen 算子源码](../kvserve/operators/pd/qwen/)
- P/D 分组恢复使用原配方中的宏。P/D 和 Store 共用的 FP8 恢复库编译一次，部署到两处。[分组和 FP8 恢复源码](../kvserve/operators/pd/packet127/source/)
- Store 的 `libgdn130.so` 由 Store 专用的 GDN 编解码源码生成。[Store GDN 源码](../kvserve/operators/store_r40/gdn.hip)
