# Phase13 实验二 NCU 算力利用率

[返回 Phase13](../README.md) · [全部阶段](../../README.md)

2026-12-15完成已有数据的离线绘图。新版直接使用NCU报告的BF16 Tensor持续峰值百分比，展示逐层与逐算子的平均吞吐。请求配置、采集数据保持原实验二设置，没有重新运行推理或性能计数器采集。完成后暂停，实验一、三仍未开展。

| 新版结果 | 内容 |
|---|---|
| [Batch10](ncu-layer-analysis/layer-aligned-b10.png) | 四种前向的28层全貌和第14层算子放大 |
| [Batch250](ncu-layer-analysis/layer-aligned-b250.png) | 同样布局，便于与batch10比较 |
| [方法、数据与重画](ncu-layer-analysis/README.md) | NCU直接指标、横轴构造、三次汇总及验收 |

两张图均提供PNG、SVG、PDF。图固定使用第3次重复，每段水平线是单个kernel的平均值。横轴按NCU的kernel时长依次累加，不包含kernel之间的间隙。底部灰色条标记没有该BF16 Tensor路径运算的kernel，不能用它判断GPU空闲。

## 原版结果归档

用户要求将之前的实验二结果保留为新结果的子目录。

```text
experiment2-compute/
├── README.md
├── ncu-layer-analysis/       新版NCU直接百分比逐层图、快照、脚本与统计
└── original-compute/         原版NCU＋NSYS效率估算与理论时间上界
```

[原版说明](original-compute/README.md)、[原版效率图](original-compute/bf16-compute-efficiency.svg)、[原版时间上界图](original-compute/compute-time-upper-bound.svg)均已归档。两张原SVG内容保持不变。原版依赖独立NSYS时长估算，新版的利用率与横轴仅使用NCU数据，层号和算子标签沿用已核验的Phase11映射。

[完整采集报告](../../../../docs/PHASE13_EXPERIMENT2_COMPUTE.md)保留最初采集配置与原版数值，[绘图计划及完成记录](../../../../docs/PHASE13_EXPERIMENT2_NCU_PLOT_PLAN.md)记录本次补充。原始证据仍位于 `artifacts/phase13-experiment2-compute/`。


## GPU 活动时间线补充

2026-12-16 完成六项 Nsight Systems 时间线指标采集，覆盖 batch=10/250 的 Decode only、Append、Full。每种情况一次采集，Full 分成两个调度 chunk，共8个捕获前向。结果图、口径、快照和重画方式见[六项GPU时间线结果](resource-timeseries/README.md)。这组图采用100 μs硬件采样，衡量SM Issue、Tensor Active、Compute Warps、SM Active和DRAM读写活动。它补充了NCU的BF16 Tensor kernel平均值，但仍不代表GPU总算力利用率。
