# Phase13 算力测量与性能机理分析

[返回全部阶段](../README.md)

截至2026-12-14，仅实验二完成，当前按用户要求暂停。实验一和实验三尚未开展。

| 实验 | 目标 | 状态与入口 |
|---|---|---|
| 一 | 解释Phase12中Append在budget384较差、1024与2048存在差异的原因 | 尚未开展，已有观测见[预算结果](../phase12/03-token-budget/README.md) |
| 二 | 测量BF16 Tensor算术吞吐，量化计算优化的乐观收益上界 | 已完成，[结果说明](experiment2-compute/README.md)、[完整报告](../../../docs/PHASE13_EXPERIMENT2_COMPUTE.md) |
| 三 | 分析算子内部波谷、等待及空闲的具体原因 | 尚未开展，前期时间线见[Phase11逐层分析](../phase11/nsight-layer-analysis/README.md) |

实验二使用dcn9单张RTX4090、Qwen2.5-7B BF16、eager，背景batch10/250，三场景各3次，共18个成功trial。NCU采集24个目标前向的BF16 Tensor算术计数，并与历史Phase11正常NSYS记录匹配，共7464个kernel。

## 已完成图表

| 图 | 内容 |
|---|---|
| [bf16-compute-efficiency.svg](experiment2-compute/bf16-compute-efficiency.svg) | Decode、Append及Full两个chunk的Tensor算力效率与吞吐 |
| [compute-time-upper-bound.svg](experiment2-compute/compute-time-upper-bound.svg) | 正常前向时间构成，以及将Tensor运算压到NCU参考峰值的乐观上界 |

当前只有SVG格式。小batch Decode计算效率约5.2%，batch250约41.9%。Full两块合计的乐观加速上界分别约1.80倍、2.01倍。具体口径和限制见实验二说明。

NCU指标按kernel记录平均算术吞吐，NSYS提供正常时间线。当前证据尚未给出kernel内部连续时间片的FLOP/s，也未隔离算子内部波谷的根因。算力上界保留其他kernel及间隙，实际可达收益仍需针对瓶颈验证。

证据位于 `artifacts/phase13-experiment2-compute/`，包含原始NCU报告、请求/SSE、失败先导、匹配表和验收。实验二完成后的资料已同步dcn9。
