# Phase13 算力测量与性能机理分析

[返回全部阶段](../README.md)

截至2026-12-16，实验二的NCU BF16 Tensor测量、六项Nsight Systems GPU时间线补充均已完成。实验一和实验三尚未开展。

| 实验 | 目标 | 状态与入口 |
|---|---|---|
| 一 | 解释Phase12中Append在budget384较差、1024与2048存在差异的原因 | 尚未开展，已有观测见[预算结果](../phase12/03-token-budget/README.md) |
| 二 | 测量BF16 Tensor算术吞吐、乐观计算上界及GPU硬件活动时间线 | 已完成，[结果说明](experiment2-compute/README.md)、[完整报告](../../../docs/PHASE13_EXPERIMENT2_COMPUTE.md) |
| 三 | 分析算子内部波谷、等待及空闲的具体原因 | 尚未开展，前期时间线见[Phase11逐层分析](../phase11/nsight-layer-analysis/README.md) |

实验二使用dcn9单张RTX4090、Qwen2.5-7B BF16、eager，背景batch10/250，三场景各3次，共18个成功trial。NCU采集24个目标前向的BF16 Tensor算术计数，并与历史Phase11正常NSYS记录匹配，共7464个kernel。

## 最新结果

[实验二结果入口](experiment2-compute/README.md)包含新版逐层图、六项GPU时间线及原版归档。

| 图 | 内容 |
|---|---|
| [NCU逐层图 batch10](experiment2-compute/ncu-layer-analysis/layer-aligned-b10.png) | NCU直接BF16 Tensor百分比，28层全貌及第14层放大 |
| [NCU逐层图 batch250](experiment2-compute/ncu-layer-analysis/layer-aligned-b250.png) | 相同布局与统计口径，提供PNG/SVG/PDF |
| [原版效率图](experiment2-compute/original-compute/bf16-compute-efficiency.svg) | NCU计数结合独立NSYS时长的估算值 |
| [原版上界图](experiment2-compute/original-compute/compute-time-upper-bound.svg) | 正常时间与理想计算假设下的乐观加速上界 |
| [GPU活动时间线 batch10](experiment2-compute/resource-timeseries/gpu-metrics-b10.png) | 六项Nsight Systems指标，四种前向捕获 |
| [GPU活动时间线 batch250](experiment2-compute/resource-timeseries/gpu-metrics-b250.png) | 相同配置，Full的两个chunk分开 |

[新版说明](experiment2-compute/ncu-layer-analysis/README.md)给出完整口径与重画方法。[原版说明](experiment2-compute/original-compute/README.md)保留最初结果。旧两张SVG已移至新版结果下的original-compute子目录，内容未改变。

新版仅使用NCU百分比与kernel时长，按执行顺序累加横轴，层和算子映射沿用Phase11核验结果。三次中位的Tensor-kernel利用率为batch10 Decode5.18%、Append40.74%，batch250 Decode40.76%、Append39.99%。图固定展示第3次重复，不能把它当作三次中位曲线。

NCU数据的粒度为单kernel平均值，当前没有kernel内部连续FLOP/s，也未确定波谷根因。灰条表示没有该BF16 Tensor路径的运算，不代表GPU空闲。横轴不含kernel之间的间隙，须按图注阅读。

[原绘图计划](../../../docs/PHASE13_EXPERIMENT2_NCU_PLOT_PLAN.md)已完成，本轮没有追加推理。

证据位于 `artifacts/phase13-experiment2-compute/`，包含原始NCU报告、请求/SSE、失败先导、匹配表和验收。实验二原始证据与本次六项时间线均已同步到dcn9。
