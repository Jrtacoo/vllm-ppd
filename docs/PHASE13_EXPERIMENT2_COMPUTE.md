# Phase 13 · 实验二：BF16 Tensor 算力与理想上界

## 目的和范围

测量 Phase11 的单次前向中实际执行的 BF16 Tensor 数学运算，结合正常运行时的前向时间，量化计算管线距离 NCU 持续峰值的差距，并估算“把 BF16 Tensor kernel 都压到该峰值”时的乐观时间上界。本阶段只完成 Phase13 实验二。这里的算力口径是硬件执行的 BF16 Tensor math ops，可能包含矩阵填充产生的运算；它不是模型语义层的有效 FLOPs，也不覆盖 CUDA Core 等其他算术路径。

## 配置

- 节点：dcn9，RTX 4090；镜像 `ppd-qwen25:source-cu129`；Qwen2.5-7B-Instruct，BF16，vLLM `0.13.0+ppd.local`。
- 与 Phase11 相同：`--enforce-eager`、`max_num_batched_tokens=2048`、`max_num_seqs=251`、`max_model_len=18432`、`gpu_memory_utilization=0.94`、`block_size=16`、前缀缓存开启。
- 背景：batch=10 或 250，每条独立历史 256 token + 新增 32 token，输出 128 token；在全部背景请求至少输出 32 token 后，注入一次干扰。
- 干扰：独立历史 2048 token + 新增 128 token，输出 1 token。Append 复用历史 KV；Full 使用不同 cache salt 使整段 2176 token 从头计算。Full 在两次调度中完成，捕获为 chunk 1/2。
- 每个 batch、场景重复 3 次，所有请求和 SSE 均保留。每个 trial 前重置前缀缓存；三场景分别进行。共 18 个成功 trial、24 个目标前向。

NCU 只在目标模型前向的 CUDA profiler 范围内采集。每个 Decode 基线 trial 仅捕获一个完整背景 batch 的 decode 前向；Append 捕获一个；Full 捕获两个 chunk。采集 `sm__ops_path_tensor_src_bf16_dst_fp32.sum`、该计数的 `per_second` 和 `pct_of_peak_sustained_elapsed`。由于 NCU replay 改变时长，延迟使用 Phase11 同 batch、同 repeat、同调度形状的 NSYS 正常运行记录。24 个前向的 7464 个 kernel 均按顺序、名称类别、grid 和 block 形状精确匹配；其中 3360 个有 BF16 Tensor 运算计数。

## 计算口径

对每个有 BF16 Tensor 运算的 kernel，NCU 给出实际执行运算量 `O`、replay 期间吞吐 `R` 和持续峰值比例 `p`。从 `R/p` 得到该 kernel 当时的 NCU 参考峰值，理想时长为 `O/(R/p)`。NSYS 给出对应 kernel 的正常时长。将这些时长相加，再加上其他 kernel、kernel 间空档和模型前向主体外的时间，得到实测前向时间。

计算效率 = 所有 BF16 Tensor kernel 理想时长之和 / 它们的正常时长之和。乐观可节省时间 = BF16 Tensor kernel 正常时长之和 − 理想时长之和。乐观加速上界 = 正常 `execute_model` 时间 /（正常时间 − 乐观可节省时间）。计算时固定所有其他部分。NCU 参考峰值在采集中的中位数约为 290 TFLOP/s，范围约 281–293 TFLOP/s，随 GPU 时钟变化。

## 结果

下表是 3 次重复的中位数。吞吐是有 BF16 Tensor 运算的 kernel 在 **NSYS 正常时长** 下的平均值；上界是对整个 `execute_model` 范围的乐观估算。

| Batch | 前向 | 实际 BF16 Tensor 吞吐 | 计算效率 | 正常前向 | 乐观加速上界 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 10 | Decode | 15.2 TFLOP/s | 5.2% | 17.3 ms | 5.10× |
| 10 | Append | 125.5 TFLOP/s | 43.4% | 24.8 ms | 2.00× |
| 10 | Full chunk 1 | 155.8 TFLOP/s | 53.4% | 189.5 ms | 1.78× |
| 10 | Full chunk 2 | 124.6 TFLOP/s | 43.0% | 25.1 ms | 2.02× |
| 250 | Decode | 121.2 TFLOP/s | 41.9% | 34.7 ms | 2.05× |
| 250 | Append | 125.6 TFLOP/s | 43.3% | 64.7 ms | 2.13× |
| 250 | Full chunk 1 | 140.6 TFLOP/s | 48.4% | 224.6 ms | 1.96× |
| 250 | Full chunk 2 | 126.2 TFLOP/s | 43.5% | 93.6 ms | 2.14× |

将 Full 两个 chunk 合在一起看，batch=10 的正常时间约 214.7 ms，上界约 1.80×；batch=250 的正常时间约 318.2 ms，上界约 2.01×。batch=10 Decode 的效率特别低，说明很少的 decode token 无法让矩阵 kernel 持续占满 Tensor Core。这个 5.10× 是极端数学上界，不应当解释为实际优化可达的速度：显存读取、数据依赖和 kernel 启动仍会存在。

batch=10 的 Append 在 Phase11 第 1 次正常运行记录有约 36.7 ms 的模型主体内无 kernel 空档；另外两次约 0.65–0.67 ms。因此该场景 `execute_model` 的三次值是 60.4、24.5、24.8 ms，展示图采用中位数，并在原始表中保留这个离群值。NCU 新采集的请求时延没有用于上述正常时间计算。

## 证据和图

- 原始 NCU 报告、每请求请求体/SSE/响应、worker 捕获记录及失败试运行：`artifacts/phase13-experiment2-compute/runtime/`。
- 逐 kernel 对齐表、每前向和每条件汇总、验收结果：`artifacts/phase13-experiment2-compute/analysis/`。
- 计算效率图：`results/figures/phase13/experiment2-compute/original-compute/bf16-compute-efficiency.svg`。
- 时间构成及上界图：`results/figures/phase13/experiment2-compute/original-compute/compute-time-upper-bound.svg`。

限制：这是 BF16 Tensor 运算路径的 kernel 级平均吞吐测量；没有测得连续时间片的真实 FLOP/s。理想峰值估算默认每个相关 kernel 都可按峰值完成运算，不能说明这些时间在真实服务中可被消除。模型层内部波谷与等待原因留给 Phase13 实验三分析。

## 2026-12-15 NCU直接利用率补充

已用相同原始数据生成 [batch10与250逐层图](../results/figures/phase13/experiment2-compute/ncu-layer-analysis/README.md)。新版直接使用NCU持续峰值百分比，横轴累计NCU kernel时长，不使用本报告原版的NSYS时长修正。第3次重复的28层与第14层细节同时展示，另保存三次统计。原版两张SVG已归档到结果入口下的 [original-compute](../results/figures/phase13/experiment2-compute/original-compute/README.md)，原图内容和本报告原统计值保留。


## 2026-12-16 GPU活动时间线补充

为观察一整个模型前向中的多类硬件活动，对 batch=10、250 的 Decode only、Append、Full 三场景各采集一次。每个 trial 开始前重置前缀缓存，背景仍为每条独立256历史+32新增、输出128；干扰仍为独立2048历史+128新增、输出1。Full Prefill跨两次调度，分成两个捕获区间。因此共6个成功trial、8个GPU前向捕获。vLLM、调度上限、模型和eager配置沿用实验二。

实验开始时曾尝试使用NCU PM Sampling section，但NCU进入kernel replay后终止了在线服务。试跑请求与报告完整保留在 `artifacts/phase13-experiment2-resource-timeseries/runtime/client/formal/` 与 `runtime/ncu/`，没有用于正式图。正式采集沿用Phase11的Nsight Systems GPU Metrics方式，在cudaProfiler API范围内捕获每个目标前向，采样频率10 kHz，周期约100 μs，未进行kernel replay。

本次指标为SM Issue、Tensor Active、Compute Warps in Flight Throughput、SMs Active、DRAM Read Bandwidth和DRAM Write Bandwidth。这些是独立硬件活动/吞吐计数，不能相加为GPU总算力利用率。当前AD10x metric set没有L2带宽或逐精度FLOP/s时间序列。详细定义、两张图、数据快照、验收摘要和重画脚本见[GPU时间线结果目录](../results/figures/phase13/experiment2-compute/resource-timeseries/README.md)。

每个条件只有一次捕获。报告按cudaProfiler API范围与worker记录对应，Full的两个chunk分别呈现。原有 `alltoallv_perf` 进程未被停止。采集前后的 `nvidia-smi dmon` GPU、SM和显存活动均为0%，但per-GPU指标无法按进程拆分，因此不能完全排除采集窗口的其他上下文影响。原始请求、SSE、NSYS报告、SQLite、worker捕获和失败试跑均保存在 `artifacts/phase13-experiment2-resource-timeseries/`。
