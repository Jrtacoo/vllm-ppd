# Phase12 / 四并发干扰改进实验（背景输出64）

[返回 Phase12](../README.md) · [全部阶段](../../README.md)

background-tpot：全部63个输出间隔的背景TPOT，以及相对同batch/repeat基线的差值。event-windows：以每波首个干扰实际调度为锚点，逐背景请求取后续1/5/16个输出间隔或全部prefill块影响区间，与基线相同输出序号配对；重叠样本去重。只统计有事件的重复，n保存在数据中。

interferer-latency：干扰TTFT、实际拆分块数，以及在全部背景结束后才结束的干扰比例。decode-step-trajectories：六个代表batch的全部五次原始逐步曲线，不平滑。

事件规则沿用Phase10密集版：8～56输出区间，每2400背景decode token推进量一波，五次均匀相位，平均B/50波；每波4条独立干扰。B10五次合计一波，B250每次五波。GPU显存比例0.95、budget2048、max_seqs254、FCFS/chunked/eager；已完成干扰缓存优先回收，Full不用的预热副本在冷请求到达时回收。该生命周期是本轮显式适配，不是原生默认LRU。

这是4090/Qwen负载扩展实验；事件次数随batch变化，不能直接视为原论文固定四prefill条件的复现。阴影为五次或有事件重复间样本标准差，不是置信区间。

本轮配置：背景128历史＋32新增→64输出；干扰2048历史＋256新增→1输出。仅测试batch10/50/100/150/200/250，各场景5次，共90组正式trial。

完整配置、均值表和统计限制见[实验报告](../../../../docs/PHASE12_FOUR_PREFILL_IMPROVED.md)。原实验结果保留。

## 完成情况与图表入口

90组正式trial及9组预检已通过，正式阶段请求共24368条，包含历史预热。实际KV池124736槽，无抢占，全部正式干扰均在背景结束前完成。batch10五次中仅一次有事件，其窗口无法估计重复间标准差。

背景全输出TPOT，单位ms/token，五次均值±样本标准差。

| Batch | 无干扰 | Append | Full |
|---:|---:|---:|---:|
| 10 | 17.98 ± 0.20 | 18.19 ± 0.66 | 20.25 ± 5.50 |
| 50 | 20.79 ± 0.13 | 22.36 ± 0.11 | 33.61 ± 0.24 |
| 100 | 23.91 ± 0.05 | 27.65 ± 0.27 | 50.90 ± 0.20 |
| 150 | 29.08 ± 0.47 | 34.29 ± 0.62 | 70.77 ± 0.56 |
| 200 | 36.10 ± 0.11 | 43.74 ± 0.49 | 92.69 ± 0.39 |
| 250 | 40.40 ± 0.18 | 49.88 ± 0.73 | 114.45 ± 1.62 |

| 图 | 说明 |
|---|---|
| [background-tpot.png](background-tpot.png) | 全部63个背景输出间隔及相对本轮基线的增量 |
| [event-windows.png](event-windows.png) | 实际干扰调度后的1/5/16间隔与全部prefill块覆盖窗口 |
| [interferer-latency.png](interferer-latency.png) | 干扰TTFT、实际拆分及背景结束后完成比例 |
| [decode-step-trajectories.png](decode-step-trajectories.png) | 全部五次重复的逐步原始间隔 |

每图提供SVG/PDF，逐重复快照在 [plot-data.json](plot-data.json)，完整说明见 [报告](../../../../docs/PHASE12_FOUR_PREFILL_IMPROVED.md)。原始请求、SSE、调度、失败和验收保存在 `artifacts/phase12-four-prefill-improved-evidence/`。冻结绘图入口为该证据目录的 `source-code/phase12_plot.py main`，需要NumPy、Matplotlib，重画会生成默认README。

[原版六档](../02-four-prefill-waves-six-batches/README.md)采用更长背景输出和不同干扰长度，新旧结果需结合各自基线和窗口解释。
