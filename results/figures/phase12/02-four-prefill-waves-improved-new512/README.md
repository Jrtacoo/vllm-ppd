# Phase12 / 四并发干扰改进实验（背景输出64、干扰新增512）

[返回 Phase12](../README.md) · [全部阶段](../../README.md)

background-tpot：全部63个输出间隔的背景TPOT，以及相对同batch/repeat基线的差值。event-windows：以每波首个干扰实际调度为锚点，逐背景请求取后续1/5/16个输出间隔或全部prefill块影响区间，与基线相同输出序号配对；重叠样本去重。只统计有事件的重复，n保存在数据中。

interferer-latency：干扰TTFT、实际拆分块数，以及在全部背景结束后才结束的干扰比例。decode-step-trajectories：六个代表batch的全部五次原始逐步曲线，不平滑。

事件规则沿用Phase10密集版：8～56输出区间，每2400背景decode token推进量一波，五次均匀相位，平均B/50波；每波4条独立干扰。B10五次合计一波，B250每次五波。GPU显存比例0.95、budget2048、max_seqs254、FCFS/chunked/eager；已完成干扰缓存优先回收，Full不用的预热副本在冷请求到达时回收。该生命周期是本轮显式适配，不是原生默认LRU。

这是4090/Qwen负载扩展实验；事件次数随batch变化，不能直接视为原论文固定四prefill条件的复现。阴影为五次或有事件重复间样本标准差，不是置信区间。

## 本组配置与结果

背景128历史＋32新增→64输出；干扰2048历史＋512新增→1输出。Append复用2048历史、计算512；Full冷标识重算2560。六档batch、每场景5重复，共90组正式trial。其余配置与[256-token改进版](../02-four-prefill-waves-improved/README.md)一致，原结果保留。逐项输入与配置对照已确认：背景、历史、事件和调度器不变。

背景TPOT（ms/token，五次均值±样本标准差）：

| Batch | 无干扰 | Append | Full |
|---:|---:|---:|---:|
| 10 | 18.03 ± 0.42 | 18.69 ± 1.25 | 20.54 ± 6.20 |
| 50 | 20.96 ± 0.36 | 23.87 ± 0.05 | 34.95 ± 0.05 |
| 100 | 23.97 ± 0.03 | 30.53 ± 0.19 | 53.99 ± 0.14 |
| 150 | 28.81 ± 0.14 | 38.80 ± 0.15 | 75.26 ± 0.30 |
| 200 | 35.83 ± 0.19 | 49.56 ± 0.13 | 99.32 ± 0.92 |
| 250 | 39.94 ± 0.21 | 57.70 ± 0.16 | 121.83 ± 1.05 |

[完整报告](../../../../docs/PHASE12_FOUR_PREFILL_IMPROVED_NEW512.md)。

## 完成情况与图表入口

90组正式trial及9组预检已通过，正式阶段请求共24368条，包含历史预热。实际KV池124736槽，无抢占，全部正式干扰均在背景结束前完成。batch10五次中仅一次有事件，其窗口无法估计重复间标准差。

| 图 | 说明 |
|---|---|
| [background-tpot.png](background-tpot.png) | 全部63个背景输出间隔及相对本轮基线的增量 |
| [event-windows.png](event-windows.png) | 实际干扰调度后的1/5/16间隔与全部prefill块覆盖窗口 |
| [interferer-latency.png](interferer-latency.png) | 干扰TTFT、实际拆分及背景结束后完成比例 |
| [decode-step-trajectories.png](decode-step-trajectories.png) | 全部五次重复的逐步原始间隔 |

每图提供SVG/PDF，逐重复快照在 [plot-data.json](plot-data.json)，完整说明见 [报告](../../../../docs/PHASE12_FOUR_PREFILL_IMPROVED_NEW512.md)。原始请求、SSE、调度、失败和验收保存在 `artifacts/phase12-four-prefill-improved-new512-evidence/`。冻结绘图入口为该证据目录的 `source-code/phase12_plot.py main`，需要NumPy、Matplotlib，重画会生成默认README。

[原版六档](../02-four-prefill-waves-six-batches/README.md)采用更长背景输出和不同干扰长度，新旧结果需结合各自基线和窗口解释。

[Phase10单请求配对组](../../phase10/single-prefill-new512/README.md)使用相同背景及干扰长度，每波只提交第1条请求，用于观察每波1条与4条的差异。
