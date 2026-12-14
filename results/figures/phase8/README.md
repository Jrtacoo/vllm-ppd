# Phase8 Figure2 单次干扰适配实验

[返回全部阶段](../README.md)

本阶段在单张 RTX 4090、Qwen2.5-7B 上比较无干扰、Append、Full 三种场景的背景 decode TPOT。以下三组均已完成，配置不同，结果分别保存。

| 实验 | 背景历史 / 新增 / 输出 | 干扰历史 / 新增 / 输出 | Batch / 重复 | 报告 |
|---|---|---|---|---|
| [16K 同上下文](context16k/README.md) | 128 / 4 / 128 | 16384 / 1024 / 1 | 0、10～200步长10，各5次，310 trial | [报告](../../../docs/TWO_NODE_PHASE8_CONTEXT16K.md) |
| [历史长度 × 预算诊断](history-budget-diagnostic/README.md) | 128 / 4 / 128 | 五组历史与调度配置，新增1024 | 10、100、200，各3次，135 trial | [报告](../../../docs/TWO_NODE_PHASE8_DIAGNOSTIC.md) |
| [小干扰](small-prefill/README.md) | 256 / 4 / 128 | 256 / 32 / 1 | 10、50、100、150、200、250，各3次，54 trial | [报告](../../../docs/TWO_NODE_PHASE8_SMALL_PREFILL.md) |

各背景请求独立持有历史 KV。同 batch、同重复下，三个场景复用相同逻辑输入。Full 与 Append 使用相同历史和新增输入，Full 冷缓存重算整段，Append 命中已保存历史。诊断组中的图注字面条件单独定义，见该组说明。历史由合成 token 序列构造。

## 主要结果与图表

16K 实验中，batch200 的背景全输出 TPOT 为无干扰34.09 ± 0.82、Append34.82 ± 0.55、Full49.38 ± 0.48 ms/token，均为五次均值 ± 样本标准差。Full 的大额重算造成明显局部停顿，全输出平均会摊薄这种影响。

历史与预算诊断显示，缩短历史降低 Full 的累计干扰，缩小预算主要降低单步峰值。小干扰组的全输出平均差距较小，需要结合窗口图观察局部影响。目前这些结果没有确立论文“小 batch 接近、大 batch 明显分离”的相同机制。

- 16K 组提供背景平均 TPOT、prefill 耗时、逐步事件时间线、窗口稀释、累计额外延迟和按128个输出 token 均摊的补充图。
- 诊断组提供背景平均 TPOT、Full 峰值与累计成本、事件窗口和配对额外 TPOT。
- 小干扰组提供全输出 TPOT、配对影响、1/4/8/16步窗口，以及另加的干扰后前五步 TPOT。

背景输出128个 token 时，标准全输出 TPOT 按127个到达间隔统计。干扰请求自己的 TTFT 单独报告。batch0没有背景请求，仅供独立 prefill 测量，不能赋予背景 TPOT。

## 证据与后续

原始证据分别位于 `artifacts/two-node-phase8-figure2-context16k-evidence/`、`artifacts/phase8-figure2-diagnostic-evidence/`、`artifacts/phase8-small-prefill-evidence/`。各子目录提供数据快照、图表和重画说明。早期作废版本已按用户要求清理，这里保留的是三组有效独立配置。

[Phase10](../phase10/README.md)继续研究多波干扰，[Phase11](../phase11/README.md)分析 GPU 资源时间线，[Phase12](../phase12/README.md)扩展至每波四并发。上述实验属于当前硬件上的适配研究，静态干扰结果不构成动态 PPD 策略收益验证。
