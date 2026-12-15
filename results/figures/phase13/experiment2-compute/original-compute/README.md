# Phase13 实验二 BF16 Tensor算力与理想时间上界

[返回实验二](../README.md) · [返回 Phase13](../../README.md) · [全部阶段](../../../README.md) · [完整报告](../../../../../docs/PHASE13_EXPERIMENT2_COMPUTE.md)

本目录保存2026-12-14生成的原版结果，2026-12-15整理为新版实验二结果的子目录。统计硬件实际执行的BF16 Tensor运算量，结合正常运行时间估算计算效率和理想优化空间。

## 实验配置与采集

| 项目 | 设置 |
|---|---|
| 硬件与模型 | dcn9单RTX4090，Qwen2.5-7B-Instruct BF16，vLLM0.13.0+ppd.local |
| 调度 | FCFS、chunked prefill、eager，budget2048、max_num_seqs251 |
| 缓存及容量配置 | prefix caching，block16、max_model_len18432、GPU显存比例0.94 |
| 背景 | batch10/250，各自独立256历史＋32新增，输出128 token |
| 干扰 | 2048历史＋128新增，输出1 token，所有背景至少输出32 token后插入一次 |
| Append / Full | 同完整逻辑输入，Append命中2048、计算128，Full冷标识重算2176 |
| 重复与样本 | 每场景3次，共18个成功trial，24个目标前向 |

每trial清前缀缓存并预热独立历史。Decode捕获一步完整背景前向，Append捕获一个混合前向，Full捕获两个chunk。Full prefill在batch10下拆为2038＋138，在batch250下拆为1798＋378，每块都经过28层模型。

NCU2025.2.1采集 `sm__ops_path_tensor_src_bf16_dst_fp32.sum` 及其 `per_second`、`pct_of_peak_sustained_elapsed`。正常时长沿用独立Phase11 NSYS记录，按kernel顺序、归一化名称、grid/block和调度token数匹配。共匹配7464个kernel，其中3360个有正的BF16 Tensor运算量。NCU replay时长不用于正常延迟结论。

## 图一 算力效率

![BF16 Tensor算力效率](bf16-compute-efficiency.svg)

左、右分别是batch10、250。横条为三次效率的中位数，圆点为全部三次匹配记录。标注吞吐使用有BF16 Tensor运算的kernel正常时长作为分母。

对每个相关kernel，以实际算术量除以NCU参考峰值得到理想时间。汇总效率等于这些理想时间之和除以对应正常kernel时长之和。参考峰值随时钟变化，本次中位数约290 TFLOP/s，范围约281～293 TFLOP/s。

| Batch | 前向 | Tensor kernel吞吐 TFLOP/s | 计算效率 | 正常execute_model ms | 乐观加速上界 |
|---:|---|---:|---:|---:|---:|
| 10 | Decode | 15.2 | 5.2% | 17.3 | 5.10× |
| 10 | Append | 125.5 | 43.4% | 24.8 | 2.00× |
| 10 | Full chunk1 | 155.8 | 53.4% | 189.5 | 1.78× |
| 10 | Full chunk2 | 124.6 | 43.0% | 25.1 | 2.02× |
| 250 | Decode | 121.2 | 41.9% | 34.7 | 2.05× |
| 250 | Append | 125.6 | 43.3% | 64.7 | 2.13× |
| 250 | Full chunk1 | 140.6 | 48.4% | 224.6 | 1.96× |
| 250 | Full chunk2 | 126.2 | 43.5% | 93.6 | 2.14× |

表中每列分别取三次中位数。小batch Decode效率低，与小矩阵及权重读取难以摊薄等限制相符，当前指标未进一步分解各项瓶颈。Full的计算效率较高，同时重算更多token，前向仍更长。

## 图二 时间构成与乐观上界

![计算优化的乐观时间上界](compute-time-upper-bound.svg)

每个条件选取正常execute_model耗时居中的那次完整记录，保证各部分相加等于总时长。它与上表逐列取中位数的方式有区别，例如batch10 Append图中加速标注约2.02倍，表中为2.00倍。

| 颜色 | 含义 |
|---|---|
| 绿色 | 相同BF16 Tensor运算按NCU参考峰值完成的理想时长 |
| 黄色 | 对应Tensor kernel正常时长减去理想时长，代表模型假设中的可节省部分 |
| 紫色 | 其他kernel时间 |
| 灰蓝色 | 模型主体内部kernel间隙，加execute_model范围内主体以外的时间 |

横轴单位为ms，整条柱为正常execute_model时长。固定紫色和灰蓝色，去掉黄色后得到理想优化时间，加速上界为正常时间除以理想优化时间。黄色涵盖Tensor kernel内尚未达到参考峰值的各种因素，不能直接当成可利用的GPU空闲。

batch10 Decode约17.31 ms，其中Tensor kernel约14.68 ms、理想Tensor时间约0.76 ms，得到约5.10倍极端上界。Full两个chunk按同次重复合并，batch10正常约214.7 ms、上界约1.80倍，batch250正常约318.2 ms、上界约2.01倍。两栏横轴范围不同，比较需参考刻度。

## 解释边界

- 指标覆盖BF16 Tensor硬件路径，可能包含矩阵填充运算，模型语义有效FLOPs和其他算术路径需另行统计。
- 当前统计粒度为单个kernel，未测到kernel内部连续时间片的精确FLOP/s。它提供计算效率上界估算，尚未对波谷逐段量化。
- 参考峰值是假设条件，显存访问、依赖、矩阵形状和启动条件都可能限制实际提升。5.10倍不能作为可实现优化承诺。
- 正常时长来自较早的Phase11匹配运行，与本次NCU计数分开采集。时间线采样间隔为100微秒。
- batch10 Append第1次正常记录含约36.65 ms的模型主体内无kernel间隙，三次execute_model为60.43、24.47、24.78 ms。全部保留，图采用上述中位规则。
- 算子内部波谷与等待的根因分析属于实验三，目前尚未开展。

## 数据与绘图入口

原始证据在 `artifacts/phase13-experiment2-compute/`。

| 文件 | 内容 |
|---|---|
| `runtime/ncu/phase13-e2-complete.ncu-rep` | 正式NCU报告 |
| `runtime/ncu/kernels.csv` | 导出的逐kernel算术计数 |
| `analysis/kernel-matched.csv` | NCU与正常NSYS逐kernel匹配表 |
| `analysis/forward-summary.csv` | 24次前向的时间、吞吐、效率及上界 |
| `analysis/condition-summary.csv` | 8种条件的均值、标准差、中位数及范围 |
| `analysis/verification.json` | 18个trial、24次前向、7464个kernel的验收 |
| `manifest.json` | 证据文件计数及哈希 |

[绘图脚本](../../../../../scripts/benchmark/phase13_compute_plot.py)读取上述analysis CSV，使用Python标准库生成两张SVG。[分析脚本](../../../../../scripts/benchmark/phase13_compute_analyze.py)需要NCU导出和Phase11 kernel-mapping.json。分析入口要求目标分析目录尚不存在。原版绘图入口默认输出到本目录，可用 `--output-dir` 指定另一目录。

当前图目录没有独立绘图快照或PNG/PDF，SVG可由Git跟踪并在GitHub预览。SVG已通过XML解析检查，本轮未重新渲染原图，文件内容经SHA256及Git原版本逐字节核对一致。

## 新版结果

[NCU直接利用率逐层图](../ncu-layer-analysis/README.md)为本次补充主结果。原图一使用NCU算术计数与独立NSYS正常时长估算效率，原图二进一步估算计算时间上界。当前目录保留原有数值，两种口径分别阅读。
