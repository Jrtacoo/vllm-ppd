# NCU直接算力利用率逐层结果

[返回实验二](../README.md) · [返回 Phase13](../../README.md) · [全部阶段](../../../README.md)

2026-12-15离线生成，沿用已保存的24次前向和7464个kernel。没有追加推理、采集或新的干扰实验。每个batch的图固定展示第3次重复，右列固定第14层，与Phase11选择规则一致。

## 图片

| Batch | PNG | SVG | PDF |
|---|---|---|---|
| 10 | [预览](layer-aligned-b10.png) | [矢量图](layer-aligned-b10.svg) | [导出](layer-aligned-b10.pdf) |
| 250 | [预览](layer-aligned-b250.png) | [矢量图](layer-aligned-b250.svg) | [导出](layer-aligned-b250.pdf) |

![Batch10逐层算力利用率](layer-aligned-b10.png)

![Batch250逐层算力利用率](layer-aligned-b250.png)

## 如何阅读

四行依次为Decode、Append、Full第一块、Full第二块，每行都是完整28层前向。左列上方数字表示推断层号，交替淡色和竖线标出层区间，淡金色选择第14层。右列放大同次前向的第14层。不同颜色表示QKV、Attention、Attention输出投影、MLP Up和MLP Down，底部条带显示kernel类别。

纵轴为 `sm__ops_path_tensor_src_bf16_dst_fp32.sum.pct_of_peak_sustained_elapsed` 的原值。每段水平线代表一次kernel执行期间的平均百分比，不平滑、不插值。短kernel的线段可能在28层概览中很窄，可放大SVG或查看右列。纵轴上限统一为60%，原始最大值约49.03%。

横轴为从前向首个kernel开始累加的NCU kernel时长，单位ms。右列从该层首个kernel起重新置零。它保留kernel顺序和测量时长，不含kernel间隙，也不代表正常前向的连续墙钟时间。各行横轴范围分别取自身累计时长。NCU采集条件仍可能影响kernel时长。

没有BF16 Tensor运算的kernel在底部显示灰色斜线条，避免在主曲线上将它们连成算力下降曲线。这些kernel仍可能执行CUDA Core算术、数据变换或访存，当前指标无法汇总GPU全部运算路径。

层号与算子分类沿用Phase11由kernel序列、源码顺序与计数核验得到的映射，原始捕获没有逐层NVTX。新版利用率和横轴均未使用NSYS时长修正。与Phase11的SM Active图可按层和算子对照，两次采集不做逐微秒同步对齐。

## 三次重复汇总

以下只对BF16 Tensor运算量为正的kernel，按NCU时长加权其原始百分比，得到每次前向均值，再取三次中位数。标题显示的是图中第3次重复的均值，可能与下表略有差异。这项汇总仅覆盖所选Tensor kernel，不覆盖完整前向的所有时间。

| 场景 | Batch10 | Batch250 |
|---|---:|---:|
| Decode | 5.18% | 40.76% |
| Append | 40.74% | 39.99% |
| Full第一块 | 47.83% | 43.83% |
| Full第二块 | 41.30% | 40.43% |

汇总表见 [utilization-summary.csv](utilization-summary.csv)，还包含五类算子的三次统计。它没有引入新的性能测量。小batch Decode的Tensor利用率较低，Append混合前向的矩阵算子利用率更高。大batch下Attention和MLP的Tensor利用率形态不同，当前图无法确定利用率差异的具体瓶颈。

## 数据、验收与重画

[plot-data.json](plot-data.json)保存全部24次前向的NCU计数、时长、层号、类别、kernel名称和输入CSV哈希。[verification.json](verification.json)记录验收，共核对7464个kernel，其中3360个具有正的BF16 Tensor运算量，所有原始百分比与时长均逐项匹配。每次前向的28层主算子序列也已核验。

从本目录运行下面命令只读取快照，不需要原始artifacts、模型或GPU。

```bash
python -m pip install -r requirements.txt
python generate.py
```

若需要重新审计源CSV，可在完整项目中运行 `python generate.py --refresh-snapshot`。该选项读取 `artifacts/phase13-experiment2-compute/runtime/ncu/kernels.csv` 与 `analysis/kernel-matched.csv` 后重建快照。绘图仅使用NCU数据字段，映射表内的NSYS时长不写入新版快照。

图片已完成视觉检查，SVG通过XML解析。当前只有kernel级平均值，没有kernel内部连续FLOP/s。利用率百分比本身不能说明未达到峰值的部分可以被其他请求直接利用。旧版跨运行估算与乐观收益上界见 [original-compute](../original-compute/README.md)。本轮完成后暂停。
