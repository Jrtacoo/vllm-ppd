# 各阶段实验结果图

截至 2026-12-15，Phase1～12 已有阶段验收记录，Phase13 仅实验二完成，实验一和实验三尚未开展。这里从 Phase7 开始保存结果图，包含实验变体、绘图数据快照及说明。各实验使用 RTX 4090 / Qwen2.5-7B-Instruct，属于论文的硬件适配实验。

## 阶段索引

| 阶段 | 研究内容 | 结果入口与报告 |
|---|---|---|
| Phase1～4 | 源码与模型准备、运行环境、Socket 真实 KV 推理、静态路由及缓存 | [Phase1](../../docs/TWO_NODE_PHASE1.md)、[Phase2](../../docs/TWO_NODE_PHASE2.md)、[Phase3](../../docs/TWO_NODE_PHASE3.md)、[Phase4](../../docs/TWO_NODE_PHASE4.md) |
| Phase5～6 | Socket 性能基线、RoCE 网络与 NCCL 验证 | [Phase5](../../docs/TWO_NODE_PHASE5.md)、[Phase6](../../docs/TWO_NODE_PHASE6.md)，Socket 历史对照见 Phase7 |
| [Phase7](phase7/README.md) | 双机真实 KV 经 RoCE 传输，PD / 静态 PPD 的 TTFT、TPOT | [报告](../../docs/TWO_NODE_PHASE7.md)，三组结果图 |
| [Phase8](phase8/README.md) | Figure2 的单次 prefill 干扰适配与诊断 | 16K 历史、历史长度 × 预算诊断、小干扰三组独立配置 |
| [Phase9](phase9/README.md) | 纯 PD 下 Socket / RoCE 的 KV 传输与请求时延 | 六档输入、24K、hot32K 三组独立配置 |
| [Phase10](phase10/README.md) | 随背景工作量增加干扰次数 | 原六点、10～250 全整数密集扫描、每波一条的新配置补充 |
| [Phase11](phase11/README.md) | SM 活跃率、显存带宽时间线及逐层 kernel 分析 | 整段采样、前向放大、28 层对齐及启动间隙分析 |
| [Phase12](phase12/README.md) | 链路吞吐、每波四并发干扰、token budget 拆分 | 三个主实验，以及六档视图、256/512 新增 token 补充 |
| [Phase13](phase13/README.md) | BF16 Tensor算力效率、计算优化上界与GPU资源时间线 | 仅[实验二](phase13/experiment2-compute/README.md)完成，含NCU逐层图、六项Nsight Systems时间线与原版两张SVG |

Phase1～6 未在这里另设结果图目录，原始结果及验收见相应阶段报告。

## 补充实验入口

| 阶段 | 独立结果目录 |
|---|---|
| Phase8 | [16K 同上下文](phase8/context16k/README.md) · [历史与预算诊断](phase8/history-budget-diagnostic/README.md) · [小干扰与前五步窗口](phase8/small-prefill/README.md) |
| Phase9 | [24K 输入](phase9/extension-24k/README.md) · [hot32K 热 P / 冷 D](phase9/extension-hot32k/README.md) |
| Phase10 | [密集扫描](phase10/dense-workload/README.md) · [背景输出64、每波一条、干扰新增512](phase10/single-prefill-new512/README.md) |
| Phase11 | [Nsight 逐层离线分析](phase11/nsight-layer-analysis/README.md) |
| Phase12 | [链路吞吐](phase12/01-network/README.md) · [四并发原版25档](phase12/02-four-prefill-waves/README.md) · [原版六档视图](phase12/02-four-prefill-waves-six-batches/README.md) · [新增256改进版](phase12/02-four-prefill-waves-improved/README.md) · [新增512改进版](phase12/02-four-prefill-waves-improved-new512/README.md) · [预算比较](phase12/03-token-budget/README.md) |

## 阅读与比较口径

- TTFT 是客户端发起请求至首个非空输出的延迟。TPOT 的具体端点见各阶段说明，Phase7 使用 SSE EOF，后续背景干扰实验按首末 token 到达时间及输出间隔统计。
- 全输出背景 TPOT、干扰后窗口 TPOT、干扰请求自己的 TTFT 分别回答不同问题。背景输出128/64 token 时通常有127/63个输出间隔，均摊到128个 token 的补充指标另行标注。
- 重复数和误差定义随实验变化。Phase7 展示逐请求分布或中位数，Phase9 多用中位数及最小/最大值，Phase10～12多用重复间均值 ± 样本标准差，Phase13按各图说明选用中位数或完整代表记录。
- Append 复用已预热的历史 KV 并计算新增输入。Full 使用冷缓存标识，重新计算历史与新增输入。各组历史长度和缓存生命周期需按各自 README 比较。
- SM Active、显存带宽百分比、BF16 Tensor 算力效率采用不同计量口径。Phase11及Phase13补充时间线使用100微秒GPU活动采样，Phase13的BF16算术计数以kernel为单位。
- Socket / RoCE 使用100 Gb/s链路。当前 GPU KV 传输的 RoCE 路径经过主机内存中转。传输跨度与逐层同步调用累计都包含软件开销或等待，独立链路吞吐见 Phase12 实验一。
- 静态 PPD 路径已经验证，动态策略收益仍未验证。干扰次数随 batch 改变的实验应结合波次规则解释曲线斜率。

## 数据保存与重画

大多数阶段提供 PNG、SVG、PDF，以及 `plot-data.json` 和相应绘图入口。Phase13 实验二的NCU逐层图提供PNG/SVG/PDF、绘图快照与脚本，原版两张SVG保存在其 `original-compute/` 子目录，原版计算表在 `artifacts/phase13-experiment2-compute/analysis/`。各阶段 README 给出实际依赖和入口，不应对所有目录套用同一个重画命令。

原始请求、SSE、服务日志、失败记录、调度轨迹和 profiler 报告保存在项目 `artifacts/`，按现有 Git 规则忽略。结果图、README、允许公开的数据快照和绘图代码由 Git 跟踪。部分旧绘图入口会生成 README，重画时需核对其文档输出，避免丢失后续补充说明。
