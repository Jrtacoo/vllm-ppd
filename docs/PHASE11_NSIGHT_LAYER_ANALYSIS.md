# Phase11：Nsight逐层分析

本次只分析已有正式捕获，没有启动模型服务或追加推理请求。原始模型配置、请求、缓存、调度与采样条件均沿用Phase11。新增脚本为`scripts/benchmark/phase11_nsight_layers.py`，图片在`results/figures/phase11/nsight-layer-analysis/`。

## 覆盖范围与验收

覆盖6个batch、3个场景、5次重复，共90份Nsight捕获。每个配对重复选定一个普通decode前向、一个Append混合前向、两个Full混合前向，共120次前向。普通decode按相应Append实际首次调度时的背景输出位置匹配，不按延迟选样。

对每次前向，先用既有NVTX与CUDA correlation确定模型主体和外层execute的GPU边界，再根据Qwen2源码顺序识别每层输入归一化、4次矩阵乘法、RoPE、KV写入、Attention与MLP激活。全部120次前向都通过28层独立序列检查，共3360层；每次主体均有112次矩阵乘法。原始捕获没有逐层NVTX，因此这里是有序kernel序列验证后的层边界推断。

选定范围的kernel数与原提取记录一致；不存在并发kernel重叠；各类别kernel时间加未覆盖区间等于execute跨度。原始计数器覆盖完整，保留100微秒采样，层内指标按采样区间与层区间交集做时长加权。验收文件为`artifacts/phase11-resource-timeline-evidence/nsight-layer-analysis/verification.json`。

## 1. 28次周期主要对应28层

![batch250逐层图](../results/figures/phase11/nsight-layer-analysis/layer-aligned-b250.png)

左列交替底色是28个推断层区间；右列固定放大第14层。四行是普通decode、Append、Full第一块和Full第二块。每行时间尺度不同；Full两块各执行全部28层。

右列下方彩条来自实际kernel起止时间，分别标出QKV、Attention、Attention输出投影、MLP gate/up投影、MLP down投影以及其他操作。由此可以将层级周期与层内算子切换区分开。

以batch250第三次重复的Full第一块为例，第14层约8.04毫秒，其中大段时间为MLP矩阵乘法；SM很活跃而DRAM读带宽较低的区间与这些kernel相对应。因此低显存带宽并不等于GPU没有工作。片上数据复用、计算与读写分阶段等均可能影响带宽形态，但现有计数器不足以测定单个kernel的FLOPS、缓存命中率或精确瓶颈。

Append第14层的部分低DRAM读带宽采样，发生在Attention kernel仍执行的区间，不能将其解释为kernel提交间隙。相反，SM和读写同时降到很低的位置，还需检查该时刻是否存在kernel、显存复制或其他工作。

## 2. batch变大时，Attention与矩阵实现都在变化

![kernel时间组成](../results/figures/phase11/nsight-layer-analysis/kernel-time-breakdown.png)

以下为五次重复均值，单位毫秒。Attention累计包括28层的主kernel和可能的combine；“MLP矩阵”仅为两类MLP投影GEMM之和。

| Batch | 前向类型 | Execute跨度 | Attention | MLP矩阵 | 范围内无kernel时间 |
|---:|---|---:|---:|---:|---:|
| 10 | Decode only | 17.30 | 0.42 | 12.45 | 0.90 |
| 10 | Append | 31.84 | 2.98 | 16.34 | 8.12 |
| 10 | Full第一块 | 190.44 | 9.61 | 147.74 | 0.66 |
| 10 | Full第二块 | 25.11 | 3.28 | 16.42 | 0.90 |
| 250 | Decode only | 34.76 | 5.49 | 21.72 | 0.94 |
| 250 | Append | 64.67 | 24.91 | 30.44 | 0.91 |
| 250 | Full第一块 | 225.07 | 43.36 | 148.59 | 0.69 |
| 250 | Full第二块 | 93.58 | 28.45 | 52.10 | 0.98 |

batch250的Append相对匹配普通decode，跨度增加约29.91毫秒，其中Attention时间增加约19.42毫秒，约占增量的65%；MLP两类投影另增加约8.73毫秒。这是时间组成的观测差异，不能作为只改变某一个算子的因果消融结果。

混合batch不仅增加token数量，还改变Attention kernel的模板参数和launch grid。例如第三次重复：

| Batch250前向 | Attention主kernel的grid | 每block线程维度 |
|---|---|---|
| Decode only | (1, 250, 4) | (128, 1, 1) |
| Append | (2, 251, 28) | (128, 1, 1) |

两者还具有不同的模板布尔参数，纯decode有额外combine kernel，而该Append前向没有。源码向FlashAttention传入实际query起始位置、最大query长度、KV长度与block table。因此“混入一个prefill后执行配置发生变化”有直接证据。不能将grid维度乘积直接解释为有效FLOP倍数，也不能仅凭这些信息确定具体优化失效的原因；那需要进一步核对FA2实现或定向Nsight Compute采集。

Full第一块中MLP矩阵时间很长；随背景batch增长，其Attention时间也显著增加。Full第一、第二块的prefill token数受剩余budget影响，不能把跨batch差异看作固定prefill块大小下的纯batch扩展。

## 3. 35毫秒异常定位到了启动API区间

![Append启动API异常](../results/figures/phase11/nsight-layer-analysis/launch-api-gap-b10.png)

batch10、Append第一次重复的execute跨度60.435毫秒，而kernel执行区间并集23.404毫秒。其中最大连续无kernel区间为35.164毫秒，位于第一层Attention输出投影之后、splitK归约kernel之前。该区间没有重叠的已记录memcpy/memset。

后一个kernel关联的CPU `cudaLaunchKernel_v7000`调用持续约35.179毫秒，与该区间重叠。API入口略早于间隙开始，因此不能描述为CPU直到35毫秒后才开始提交。现有记录将问题定位到启动API及其执行路径，但无法进一步区分运行时/驱动内部工作、线程被调度出去、分析工具影响等原因；未采集CPU调用栈与上下文切换。

第三次重复对应前向为24.775毫秒，kernel并集23.855毫秒，最大间隙仅0.245毫秒。两次实际kernel时间接近，说明第一次的大幅变慢主要来自该非kernel区间。异常保留在五次统计中，未移除或替换。

## 4. 全局波动包含前向之外的工作

对每个选定前向，还检查了它结束到下一次execute开始的区间。以下为五次重复均值：

| Batch | 前一前向 | 两次execute之间跨度ms | 其中已记录kernel时间ms | 未记录到kernel/复制/清零的时间ms |
|---:|---|---:|---:|---:|
| 10 | 普通decode | 0.742 | 0.016 | 0.719 |
| 250 | 普通decode | 5.093 | 0.412 | 4.613 |
| 250 | Full第一块 | 5.035 | 0.414 | 4.545 |

这些区间都检测到ArgMax kernel及其他辅助GPU操作，符合温度0时输出token选择的工作。部分区间还存在memcpy与CUDA Event等待。CUDA Event同步API的CPU持续时间可能覆盖此前GPU执行，不能把整段API长度计为GPU空闲。

这为全局资源图的周期性下降提供了更具体的解释：其中既有模型层内的资源变化，也有前向结束后的token选择、数据处理和下一轮提交；batch250的步间跨度本身比batch10更长。未记录到GPU活动的部分与主机处理或等待相容，但缺少CPU栈和上下文切换证据，不能把全部时间准确分摊给调度、Python或操作系统。

初始长平台也包含背景请求自身的32个新增输入token的处理。第三次重复中，batch250前6个execute仍含背景prefill，参与背景数逐渐增加到250；之后才进入普通decode。它不是从磁盘读取模型权重的阶段。

原resource-timeline用5毫秒加权分箱，而单次前向图保留100微秒采样。分箱可能混合前向和步间工作，改变峰谷的显示高度；不能从整段图的每个锯齿推断某一层或某个kernel。小于100微秒的kernel也无法独立获得精确计数器读数。

## 复现与证据

- 图与复画数据：`results/figures/phase11/nsight-layer-analysis/`，四张图各提供PNG/SVG/PDF。
- 逐kernel与层映射、API间隙、证据来源：`artifacts/phase11-resource-timeline-evidence/nsight-layer-analysis/kernel-mapping.json`。
- 120次前向标量：同目录`forward-summary.csv`；验收：`verification.json`。
- 复画：`python scripts/benchmark/phase11_nsight_layers.py --plots-only`；重新读取本地原始证据时去掉该参数。需要NumPy、Matplotlib。
- SQLite只读打开；未修改原始捕获、请求或既有Phase11图表，未追加模型实验。本次不使用Nsight Compute，也不宣称获得现有报告中没有的硬件指标。
