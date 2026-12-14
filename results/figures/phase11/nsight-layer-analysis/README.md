# Phase11：已有 Nsight 捕获的逐层离线分析

[返回 Phase11](../README.md) · [全部阶段](../../README.md)

复用已有90份正式捕获，不重跑推理。每次重复选一个与干扰输出位置匹配的普通decode前向、一个Append混合前向，以及Full的两个混合前向，共120次前向、3360个推断层区间。标量统计取五次重复；时间线固定展示第三次重复，不对错位波形平均。

| 图 | 用途 |
|---|---|
| [layer-aligned-b10.png](layer-aligned-b10.png) | batch10的四种前向；左列对齐28层，右列固定放大第14层并标出实际kernel区间 |
| [layer-aligned-b250.png](layer-aligned-b250.png) | batch250的相同分析，便于观察Attention变长及MLP阶段的带宽形态 |
| [kernel-time-breakdown.png](kernel-time-breakdown.png) | 五次重复的kernel耗时组成、Attention耗时以及前向范围内未记录到kernel的时间 |
| [launch-api-gap-b10.png](launch-api-gap-b10.png) | Append第一次重复的35.164毫秒间隙，与第三次重复对照；红色下条为CPU上的CUDA启动API |

所有图提供PNG/SVG/PDF。完整分析见[说明文档](../../../../docs/PHASE11_NSIGHT_LAYER_ANALYSIS.md)。

统计口径：

- 层边界根据Qwen2源码执行顺序及kernel序列推断，并逐层验证4次矩阵乘法、1次RoPE、1次KV写入、1次Attention主kernel和1次MLP激活。原始捕获没有逐层NVTX，不能把推断描述为直接采集的层标记。
- 每个Full chunk均经过全部28层。资源图中每一条曲线来自100微秒区间平均值，按采样区间绘制阶梯，无平滑；显存指标是GPU GDDR6X读写带宽百分比。
- 右图底部彩条为实际kernel区间。Attention包括相应combine kernel；MLP up表示融合gate/up投影。Other包含归一化、RoPE、KV写入、辅助归约、拷贝kernel及execute范围内的外层工作。
- 检查了选定前向没有并发kernel，因此kernel时间组成可直接相加。该组成是执行时长，不是FLOP或字节组成。
- 原始100微秒计数器不能孤立测量几微秒kernel的资源使用。某个采样值可能跨越多个kernel，不据此给短kernel计算精确FLOPS或访存带宽。
- “无kernel区间”与“GPU空闲”有区别，还检查了memcpy/memset。相邻前向之间有ArgMax等GPU操作；不能把两个前向之间的全部时间归为CPU调度。
- batch10的Append异常仍计入五次均值和样本标准差。35毫秒间隙与一次CUDA launch API重叠；没有CPU栈或驱动内部信息，不能进一步确定其根因。

复画：在项目根目录、安装NumPy和Matplotlib的Python环境中运行：

```bash
python scripts/benchmark/phase11_nsight_layers.py --plots-only
```

重新离线提取时去掉`--plots-only`，需本地已有Phase11 SQLite、提取JSON和NPZ。SQLite以只读方式打开。`plot-data.json`保存复画数据，原始kernel映射、逐前向CSV和验收记录在`artifacts/phase11-resource-timeline-evidence/nsight-layer-analysis/`。

## 对齐依据与后续计数器结果

前向NVTX范围和CUDA关联记录用于选定一次模型执行，再按Qwen2算子顺序与重复kernel序列划分28层。层起点使用相应层首个kernel的时间，逐层核验主要算子数量。层号属于由执行证据推断的区间，不能把全部资源下降都解释为层间等待。

层内Other包括归一化、RoPE、KV写入等辅助kernel，模型主体之外也存在外层kernel。没有彩色kernel条的白色区间表示该处未绘制相应kernel，结合memcpy/memset和采样边界后才能讨论设备是否空闲。

[Phase13实验二](../../phase13/experiment2-compute/README.md)已将其中batch10/250、每场景三次的目标前向与NCU算术计数匹配。计数覆盖BF16 Tensor路径，未进一步采集stall等根因指标。原资源图仍使用100微秒SM Active与带宽采样，解释口径保持一致。
