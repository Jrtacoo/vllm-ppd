# Phase13 实验二补充：六项 GPU 时间线指标

[返回实验二](../README.md) · [返回 Phase13](../../README.md) · [全部阶段](../../../README.md)

本次为 Phase13 实验二补采 GPU 硬件活动时间线。沿用 dcn9 单张 RTX 4090、Qwen2.5-7B-Instruct BF16、vLLM `0.13.0+ppd.local`、eager、`max_num_batched_tokens=2048`、`max_num_seqs=251`、前缀缓存和原实验请求配置。batch=10、250 各运行 Decode only、Append prefill、Full prefill 三种情况，各一次，共6个成功 trial、8次被捕获的模型前向。Full 的两个调度 chunk 分开捕获。

## 图

| Batch | PNG | SVG | PDF |
|---:|---|---|---|
| 10 | [查看](gpu-metrics-b10.png) | [矢量版](gpu-metrics-b10.svg) | [PDF](gpu-metrics-b10.pdf) |
| 250 | [查看](gpu-metrics-b250.png) | [矢量版](gpu-metrics-b250.svg) | [PDF](gpu-metrics-b250.pdf) |

每张图的四列分别为 Decode only、Append prefill、Full chunk 1、Full chunk 2。六行依次为 SM Issue、Tensor Active、Compute Warps in Flight、SMs Active、DRAM Read Bandwidth、DRAM Write Bandwidth。数据来自 Nsight Systems AD10x GPU metric set，以 10 kHz 采样，采样中位间隔约 100 μs。横轴从各自捕获前向的第一个 GPU kernel 开始计算，每个前向使用自己的时间尺度。图上标注捕获 kernel 数和首末 kernel 的跨度。

所有曲线都是硬件活动或吞吐指标。前三项及 DRAM 两项分别反映对应硬件单元的活动或相对于峰值的吞吐，SMs Active 反映 SM 活跃时间。它们都不能直接合成为 GPU 总 FLOP 利用率，也不能说明某段波谷一定可以被另一个请求无代价地填满。六项中没有 L2 带宽和逐精度 FLOP/s，这两者未包含在本次选用的 AD10x 指标组内。

## 结果和复现

- [六项指标数据快照](plot-data.json)包含8个前向的原始采样时间段。
- [捕获验收摘要](capture-summary.csv)列出每次捕获的采样数、间隔、kernel 数、时长及覆盖率。
- [各捕获指标汇总](metric-summary.csv)列出六项指标在前向 kernel 区间内按采样时长加权的均值和最大值。
- [验收与限制](verification.json)记录采样检查、映射方式和测量边界。
- [绘图脚本](generate.py)可从快照重画图。完整项目中可用 `--refresh-snapshot` 从原始 NSYS SQLite 重建快照。

```bash
python -m pip install -r requirements.txt
python generate.py
```

本次只有一次重复，反映各试验捕获本身，不是重复平均。以采样时长加权后，batch=10 的 Decode only 中 Tensor Active 均值约2.5%，SMs Active约58.6%；batch=250 分别约34.5%和84.7%。这组数据展示不同活动指标会给出不同读数，不代表总FLOP利用率。六个 trial 的请求、SSE、响应、worker 记录、scheduler trace、NSYS 原始报告和 SQLite 均保存在 `artifacts/phase13-experiment2-resource-timeseries/`。文件清单见[证据目录说明](../../../../../artifacts/phase13-experiment2-resource-timeseries/README.md)。

有一个 `alltoallv_perf` 进程在服务器上保持运行，本次没有停止它。采集前后 `nvidia-smi dmon` 的 GPU、SM、显存活动采样均为 0%，但 Nsight Systems 的这些 per-GPU 指标无法将同时活动分解到具体进程，因此无法排除采集窗口里有少量其他上下文影响。

首次试跑的 NCU kernel replay 在处理 kernel 时终止了服务，请求失败日志和未完成报告留在证据目录。正式曲线改由 Nsight Systems 采集，六个场景均通过请求与缓存验收。没有增加镜像，采集完成后已停止本实验创建的容器，原有 `alltoallv_perf` 仍在运行。
