# Phase13 实验二补充绘图计划

2026-12-14记录，2026-12-15按用户授权完成已有数据的离线绘图。保留[实验二原图](../results/figures/phase13/experiment2-compute/README.md)，无需重新推理或采集。实验一、三仍暂停。

## 要回答的问题

比较 batch 10 和 250 下，BF16 Tensor 算力利用率是否随 28 层模型重复变化。对照 [Phase11 的逐层图](../results/figures/phase11/nsight-layer-analysis/README.md)，观察 SM Active 较低的算子是否也具有较低的 BF16 Tensor 吞吐。两次采集按层号和算子对照，不做逐微秒同步或波谷成因判断。

## 拟绘制两张图

参考 Phase11 的 `layer-aligned-b10` 和 `layer-aligned-b250`，每个 batch 一张。四行依次展示 Decode、Append、Full 第一块、Full 第二块。沿用 Phase11 的第 3 次重复，展示单次前向。

- 左列展示 28 层，标出推断的层边界。右列放大第 14 层，标出 QKV、Attention、输出投影、MLP Up、MLP Down 和其他 kernel。
- 纵轴直接取 NCU 的 BF16 Tensor 持续峰值百分比。每个 kernel 用一段水平线表示全程均值，保留原始值，不插值、不平滑。
- 横轴按执行顺序累加 NCU 的 kernel 时长，标注单位和“不含 kernel 间隙”。这条轴无法还原正常前向的墙钟时间。对没有该路径运算的 kernel 单独标识，避免把零计数解读为 GPU 空闲。
- 拟将两图、绘图快照和说明独立保存到 `results/figures/phase13/experiment2-compute/ncu-layer-analysis/`。

## 数据与核验

从 `artifacts/phase13-experiment2-compute/analysis/kernel-matched.csv` 读取 `batch`、`repeat`、`case`、`index`、`layer`、`stage`、`pct_peak_ncu`、`ncu_duration_us` 和 `bf16_tensor_ops`。用同一证据目录的 `runtime/ncu/kernels.csv` 核对百分比和时长。层号、算子标签沿用 Phase11 映射。计算利用率时只用 NCU 数据，不用 NSYS 时长修正，也无需反推峰值。

核对 24 个目标前向、7,464 个 kernel 及其中 3,360 个 BF16 Tensor 运算量为正的 kernel。下表供复核汇总口径，单次前向图无需与中位数完全一致。每次前向仅对该路径运算量为正的 kernel 按 NCU 时长加权平均峰值百分比，再取三次重复的中位数。

| 场景 | Batch 10 | Batch 250 |
|---|---:|---:|
| Decode | 5.18% | 40.76% |
| Append | 40.74% | 39.99% |
| Full 第一块 | 47.83% | 43.83% |
| Full 第二块 | 41.30% | 40.43% |

该指标只覆盖 BF16 Tensor 运算路径。单个 kernel 的均值无法揭示其内部各时刻的算力变化，也不能由此推算整张 GPU 的空闲比例。

## 完成记录

[两张NCU逐层图及重画数据](../results/figures/phase13/experiment2-compute/ncu-layer-analysis/README.md)已生成PNG/SVG/PDF并核验。旧两张图整理到实验二入口下的 [original-compute](../results/figures/phase13/experiment2-compute/original-compute/README.md)，SVG文件内容保持一致。没有重新推理或采集，实验一、三仍暂停。
