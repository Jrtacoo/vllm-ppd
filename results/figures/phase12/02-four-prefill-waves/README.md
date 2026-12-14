# Phase12 / 每事件四并发干扰

[返回 Phase12](../README.md) · [全部阶段](../../README.md)

background-tpot：全部127个输出间隔的背景TPOT，以及相对同batch/repeat基线的差值。event-windows：以每波首个干扰实际调度为锚点，逐背景请求取后续1/5/16个输出间隔或全部prefill块影响区间，与基线相同输出序号配对；重叠样本去重。只统计有事件的重复，n保存在数据中。

interferer-latency：干扰TTFT、实际拆分块数，以及在全部背景结束后才结束的干扰比例。decode-step-trajectories：六个代表batch的全部五次原始逐步曲线，不平滑。

事件规则沿用Phase10密集版：8～104输出区间，每4800背景decode token推进量一波，五次均匀相位，平均B/50波；每波4条独立干扰。B10五次合计一波，B250每次五波。GPU显存比例0.95、budget2048、max_seqs254、FCFS/chunked/eager；已完成干扰缓存优先回收，Full不用的预热副本在冷请求到达时回收。该生命周期是本轮显式适配，不是原生默认LRU。

这是4090/Qwen负载扩展实验；事件次数随batch变化，不能直接视为原论文固定四prefill条件的复现。阴影为五次或有事件重复间样本标准差，不是置信区间。

## 完成配置与主要结果

背景256历史＋32新增→128输出，干扰2048历史＋128新增→1输出。Append命中2048历史，Full使用冷标识重算2176。batch10～250、步长10，共25档，三场景各5次，375组正式trial。每trial清缓存，等量预热独立历史，三个场景复用相同逻辑输入。

batch250的全输出背景TPOT均值为无干扰41.55、Append44.40、Full77.10 ms/token。Full重算成本更高，且本组每次五波、每波四条，累计20条干扰。低batch的平均曲线还受零事件重复的影响。

| 图 | 文件 |
|---|---|
| 全输出背景TPOT及配对超额 | [background-tpot.png](background-tpot.png) |
| 1/5/16步与全部prefill块的窗口超额 | [event-windows.png](event-windows.png) |
| 干扰TTFT、拆分及延后完成 | [interferer-latency.png](interferer-latency.png) |
| 六个代表batch的逐步轨迹 | [decode-step-trajectories.png](decode-step-trajectories.png) |

同名SVG/PDF及 [plot-data.json](plot-data.json)保存完整绘图数据。[原版六档视图](../02-four-prefill-waves-six-batches/README.md)从本组筛选，不增加实验次数。[256新增改进版](../02-four-prefill-waves-improved/README.md)和 [512新增改进版](../02-four-prefill-waves-improved-new512/README.md)另行采集。

原始证据在 `artifacts/phase12-evidence/02-four-prefill-waves/`，[阶段报告](../../../../docs/TWO_NODE_PHASE12.md)记录配置、回收机制和验收。从项目根目录运行 `python scripts/benchmark/phase12_plot.py main` 可重画，需要NumPy、Matplotlib，入口会生成默认README。
