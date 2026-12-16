# KVServe 算子与运行路径

以下原生库路径均相对于[构建后的运行目录](NATIVE_BUILD.md)。

当前交付公开组名为 KVServe，内部使用 selected153 的无Hadamard路径。旧Hadamard实现与P0／P1替代策略保留为源码参考，不代表当前入口同时调用全部算子。

## 64K 默认入口

| 环节 | 源码或绑定 | 实际用途 |
|---|---|---|
| P/D 两个本地 head 分片 | `kvserve/adapters/pd/fp8_tp2/` 的 `binding.json`、`qwen_packet127.py`、`prefill_flush_before_forward.py`、`prefill_delayer.py` | 两端各 TP2。两个发送 rank 都使用稠密格式，按 256 页组帧，保留 QSA 和完整状态 |
| P/D 恢复 | `kvserve/operators/pd/fp8_128k/src/r64m49h1.hip`、`kvserve/native/pd/fp8_tp2/r64m49h1.so` | 按每卡单 KV head 的步长恢复，核对每请求每 rank 1,024 页。双 head 接收器保留给另一种拓扑 |
| FP8 主 KV 的查表恢复 | `kvserve/operators/store_r40/`、`kvserve/native/store/libstore-r40.so` | 结合 R40 表和压缩帧元数据，短尾页保持同一表定义 |
| FP8 历史页读取 | `kvserve/operators/store_cache_read/cache_read.hip`、`kvserve/native/store/libcache-nd.so` | 等长批次读取设备页表，直接形成稠密的 NHD 输入 |
| SSD 索引与就绪通知 | `kvserve/operators/store_page_rows/idx_rows.hip`、`kvserve/native/store/libpage-rows.so`、`kvserve/adapters/store/ssd_state_first/` | 批量页索引和分阶段恢复 |
| HBM 16 并发组批 | `benchmarks/common/retained/lc_ingress_cap.py` | 空闲时有至少半批请求，可等到 12 请求，最长合计 220 ms。计入 TTFT |
| HBM 16 并发索引维护 | `kvserve/adapters/store/cpu_blocks/cpu_memory_reserve.py` 与 `grouped_memory16.py` | 无淘汰且索引计数检查通过时跳过全表扫描。发生淘汰或触发保护条件时走原有清理逻辑 |
| HBM 16 并发设备页回收 | `benchmarks/common/retained/lc_ingress_cap.py` 中的 `release_unique` | 仅 KVServe 当前缓存实例的完整页。按页号去重，排除已空闲和待释放的页，再按原顺序回收。其他分配器与不支持的输入沿用原方法 |
| CPU 缓存 | `kvserve/adapters/store/cpu_blocks/` | 8 并发按需锁页。16 并发通过 `cpu_memory_reserve.py` 在启动时先锁定 3 GiB，再按需锁页。逻辑上限均为 16 GiB |
| 运行时核验 | `benchmarks/common/pd_updates.py`、`benchmarks/common/store_updates.py` | 生成 `FP8_PD_CHECK.json` 或 `FP8_STORE_CHECK.json`，记录实际分支 |

`kvserve/operators/pd/fp8_128k/libraries.json` 列出 P/D 源码、构建选项和目标哈希，构建入口为同目录 `build.py`。存储侧为 `store_r40/build.sh`、`store_cache_read/cache_build.sh`、`store_page_rows/idx_build.sh`。完整的来源和挂载顺序见 `MANIFEST.json` 的 `validated_runtime_mappings`、`runtime_by_concurrency` 和 `kvserve/FILE_MAP.json`。在核验 SSD 父适配时，要区分应用 PLE 和收批逻辑前后的两个哈希。

## 旧入口及复用组件

下表保留旧版构建关系。新版会通过上表的映射替换部分文件。目录中仍有旧库并不代表它参与了本次运行。

| 环节 | 旧源码／入口 | 运行库 |
|---|---|---|
| 主KV K量化及LC | `kvserve/operators/selected153/keycompare.hip` | `libmain153-keycompare.so` |
| 主KV V量化及LC | `kvserve/operators/selected153/vcompare.hip` | `libmain153-vcompare.so` |
| 主KV融合恢复 | `kvserve/operators/selected153/compact140.hip`；由 `storage_selected153.py` 选择 | `libmain140-compact3.so` |
| QSA INT4打包／恢复 | `kvserve/operators/selected153/qpack133.hip`、`storage_selected153.py` | `libtransfer133-qpack.so` |
| GDN INT4 | Store：`storage_gdn130.py`；P/D：`qwen_gdn130.py`、`kvserve/operators/pd/packet127/pd_gdn130.hip` | Store `libgdn130.so`；P/D `libpd-gdn130.so` |
| Store分组提交 | `kvserve/operators/lc67/storage_group153.hip` | `libstorage-group153.so` |
| P/D批量提交及前缀帧复用 | `kvserve/adapters/pd/lc-overlay/pd_bulk_encoder.py`、`pd_prefix_reuse.py`；源码 `kvserve/operators/pd/packet127/e2e-bulk/` | `libpd-bulk-control.so`、`libpd-bulk-packet.so`、`libpd-packet-copy-bulk.so` |
| PLE精确尾部与就绪等待 | `benchmarks/common/retained/lc_ple_codec.py`、`ple_wait_only.py` | Python兼容层，复用现有提交与恢复事件 |
| KVServe专属收批 | `benchmarks/common/retained/lc_ingress100.py` | SSD／HBM8为100ms，HBM16为0 |

Store库位于 `kvserve/native/store/`，P/D库位于 `kvserve/native/pd/packet127/`。两套 `storage_selected153.py` 分别在 `kvserve/adapters/store/` 和 `kvserve/adapters/pd/lc-overlay/`。精确文件映射以 [FILE_MAP.json](../kvserve/FILE_MAP.json) 为准；物化后来源／哈希以运行目录的 `BUILD_RECEIPT.json` 为准。

主KV覆盖12层，QSA覆盖12层，GDN覆盖36层；主KV高档3级／低档2级是量化级数，不是3bit／2bit。当前路径不运行正逆Hadamard、DCT、Haar等替代变换。

## 构建边界

`kvserve/operators/selected153/` 保存选中K/V源码与环境记录；相关辅助源在 `kvserve/operators/lc67/`，P/D辅助构建脚本在 `kvserve/operators/pd/packet127/`。重编译应在固定旧镜像内输出到新的私有目录，再更新构建收据并做数值／路径验证；不能把未验证的新库覆盖为已测二进制。

`benchmarks/build_native.py` 是原Store基础库构建入口，不是“一键重现全部selected153”的保证。交付启动核对运行目录记录的实际库摘要。P1独立算子在 `kvserve/operators/team/`，微基准GB/s不等于端到端输出token/s。

核心K/V、恢复与QSA的独立构建入口：`bash kvserve/operators/selected153/build.sh /新的绝对输出目录`。补齐的精确来源及现役二进制对应关系见 `SOURCE_PROVENANCE.json`。此次已在固定旧镜像、无GPU设备的环境中临时编译四个核心库成功；未替换发布库，临时产物未做GPU数值或性能验收。
