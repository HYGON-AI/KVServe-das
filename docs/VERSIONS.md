# 采用版本与已有实测

| 部分 | 来源 | 已有有效记录 |
|---|---|---|
| head 维度 256 的独立编解码基准 | opt75-page-spec，67.29保留版 | 16MiB BF16固定快照，三进程九轮67.199–67.323GB/s；不是模型输出吞吐 |
| P/D | 20261116 GDN/QKL2长度基准 | 两节点各TP2、20并发、每请求输出8；4K/8K/20K为29.27/13.56/4.54token/s。后续候选未证明稳定更优 |
| SSD/L3 历史 BF16 | 20261125–26 TP4 LC双graph | 64K历史+500新增、输出16；8/16并发四轮请求窗口32.37/33.22token/s，含控制连续窗口28.07/30.11；压缩约4.083倍 |
| HBM+CPU offload 历史 BF16 | 20261126 TP4受限CPU池 | 128K 8/16并发完整计时13.13/24.26，256K为10.77/15.63token/s；仅一轮探索；历史Prefill graph关闭 |

各场景输入、输出、卡数和测量方法不同，不横向把数值大小当成版本优劣。67.29GB/s不包含Prefill/Decode、CPU/SSD或网络；历史 BF16 Store 与当前 FP8 Store 使用不同 KV 页格式和 CPU 池容量。当前验收见 [ACCEPTANCE.md](ACCEPTANCE.md)。

[历史实测报告](results/README.md)沿用原始数据和测量口径。公开报告统一使用 HCU 名称，并以归档目录或资料索引替代原机器的绝对路径。原始测量汇总见 [measured_RESULTS.json](results/measured_RESULTS.json)，当前代码入口见 [README](../README.md) 和 [源码映射](SOURCE_MAP.json)。默认 Decode Graph 开、Prefill Graph 关。回答准确率和 graph/eager 输出一致性仍未验收。
