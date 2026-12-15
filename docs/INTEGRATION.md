# KVServe 接入架构

三个公开入口均位于 `benchmarks/`，测试组是 `raw`、`kvserve`。`run.py` 生成匹配计划，`common/case.py` 将公开组 `kvserve` 映射到兼容的内部 `runtime_arm=lc`，再由 `engine.py` 和 `common/runtime.py` 物化独立工作目录。RAW 分派到独立启动器，不经过 KVServe 启动分支。

## 两条对照路径

- RAW：固定旧镜像的原生计算和传输，保留枚举的混合状态／SDK正确性桥、原生AITER后端选择和测量记录。详情见 [RAW基线](RAW_BASELINE.md)。
- KVServe：12层主KV FP8 E5M2 → 固定MixHQ高档3级／低档2级 → LC编码；QSA INT4，36层GDN INT4，PLE精确携带。当前 selected153 路径无Hadamard；级数不能写成bit数。

P/D 的 Mooncake Connector 适配位于 `kvserve/adapters/pd/`，使用 bulk256 提交和已验证的前缀帧复用，按协议恢复完整主KV、QSA、GDN及PLE。Prefill缓存命中与Decode缓存禁用分别验证，不能把前缀复用解释成省略向Decode传输。

SSD 和 CPU offload 适配位于 `kvserve/adapters/store/`。SSD 通过本节点 Mooncake 逻辑 L3 路径恢复；正式每波验证disk-only GET和容器块读取。CPU路径使用本rank有界页锁定内存池，正式保持自然LRU，报告HBM命中、CPU恢复和历史重算。

完整PLE兼容与消费前就绪等待由 `benchmarks/common/retained/apply_lc_ple.py` 物化到私有 overlay。收批辅助同处 `retained/`：SSD 和 8 并发 HBM 的收批等待上限为 100 ms。16 并发 HBM 原交付上限为 0，新版在空闲状态先等至多 100 ms，收到至少半批才允许延长到总计 220 ms，达到服务原有的 12 请求上限立即放行。活跃 Decode 和控制消息不启用额外收集。收批时间全部计入 TTFT。它们只作用于KVServe分支，不改变RAW。

`kvserve/FILE_MAP.json` 映射原始适配文件和库；新增正确性／收批辅助在准备阶段按显式代码应用。每次保存 `BUILD_RECEIPT.json`、`LC_PLE_COMPAT.json`、`LC_BURST_COMPAT.json`，检查实际加载来源。

镜像 ID 固定为 `sha256:461f8146292d3ca327f0b44350cbe2f29650783d2fa4b1d9179b21fc8a190ec5`。源代码快照在 `sglang/python/`，KVServe框架／模型／graph适配在 `sglang/overlays/`；RAW的P/D桥在 `sglang/raw_compat/`，Store桥在 `kvserve/adapters/raw_store/`。

端到端结果见 [results](results/README.md)，源码与现役库见 [ACTIVE_PATHS](ACTIVE_PATHS.md)。

## 64K 配置如何生效

`benchmarks/run.py` 按场景和组别选择配置。`benchmarks/common/case.py` 先生成独立工作目录，对 KVServe 应用 `pd_updates.py` 或 `store_updates.py` 的文件映射，检查源文件哈希，再运行对应脚本。实际映射留在各分路的 `PLAN.json`。三场景没有共用一个强制打开所有算子的开关。

1. P/D 使用真正被加载的 `prefill_flush_before_forward.py` 将连接准备队列长度传入收批逻辑。目标 20 个请求齐备时立即放行，空闲时不完整的一批受原有等待上限约束。首条请求仍有单独超时，多个请求的等待上限为 1,200 ms。这样保留旧交付的每波一次 Prefill 检查。P 端两张卡分别按本地 head 编码和复用压缩帧，传输后 D 端直接恢复到目标页。两张卡都需要本地 QSA 数据，不能照搬 TP8 下的副本省略规则。
2. SSD 先收齐 GDN 和 PLE，再唤醒依赖它们的前三层。需要主 KV 的注意力层仍等待对应页和状态都可用。分页索引由预编译 HIP 内核生成，减少按页数触发的现场编译。本轮每次 KV 读取提交 16 个对象，每个对象 4 页，共 64 页。状态对象单独读取。逐波检查本地磁盘副本和读回记录。
3. HBM 优先访问本卡缓存，未命中时才读本 rank 的 CPU 缓存。每卡 16 GiB 逻辑 CPU 池划分为 64 个 256 MiB 槽位。8 并发在启动时锁定首块，16 并发在启动时锁定前 12 块（3 GiB）。此时缓存为空，没有写入 KV，剩余块首次写入时再锁定并保留，跨块对象按实际偏移分段复制。分配失败时不发布对象，读取时不补空数据。保持原有 LRU、容量约束和租约。没有强制制造 CPU 读取。
4. KVServe 组还使用 QSA、HC、MoE 适配。历史页等长且布局符合要求时，直接用设备上的页表读取 FP8 K/V，减少主机索引回传与逐请求拼接。两种存储入口先装载新的恢复适配，再应用 PLE 等待与收批逻辑，防止后加载的文件覆盖前面的修复。

逐请求字节、性能统计和复查方法见 [12 月 14 日记录](results/FP8_20261214/README.md)。
 
## 16 并发 HBM＋CPU 缓存

当前 FP8 KVServe 配置按 `cpu_reserve16_1214` 装载索引维护代码。设备页回收只作用于该组的缓存实例。CPU 缓存容量、自然淘汰、收批窗口、模型与图配置保持原值。原有 RAW、8 并发 HBM、SSD 和 P/D 不启用这两个改动。

[首 token 延迟和吞吐对照](results/FP8_20261214/HBM16.md) 含分波启动时间。核验命令 `python3 -B docs/results/FP8_20261214/verify.py` 还会检查四个 rank 在第三波首批前都实际执行了优化后的页回收。
