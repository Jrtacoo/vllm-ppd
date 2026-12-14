# Phase10 / 单请求干扰补充（背景输出64，干扰新增512）

[返回 Phase10](../README.md) · [全部阶段](../../README.md)

background-tpot：全部63个输出间隔的背景TPOT，以及相对同batch/repeat基线的差值。event-windows：以每波首个干扰实际调度为锚点，逐背景请求取后续1/5/16个输出间隔或全部prefill块影响区间，与基线相同输出序号配对；重叠样本去重。只统计有事件的重复，n保存在数据中。

interferer-latency：干扰TTFT、实际拆分块数，以及在全部背景结束后才结束的干扰比例。decode-step-trajectories：六个代表batch的全部五次原始逐步曲线，不平滑。

事件规则沿用Phase10密集版：8～56输出区间，每2400背景decode token推进量一波，五次均匀相位，平均B/50波；每波1条独立干扰。B10五次合计一波，B250每次五波。GPU显存比例0.95、budget2048、max_seqs254、FCFS/chunked/eager；已完成干扰缓存优先回收，Full不用的预热副本在冷请求到达时回收。该生命周期是本轮显式适配，不是原生默认LRU。

这是4090/Qwen的Phase10适配补充；事件次数随batch变化，不能视为原论文硬件条件下的等值复现。阴影为五次或有事件重复间样本标准差，不是置信区间。

## 本组配置与结果

背景128历史＋32新增→64输出；干扰2048历史＋512新增→1输出，每波只发1条。对应四并发组同一波的第1条输入，其他三条不提交、不预热。六档batch、各场景5次，90组正式trial。

| Batch | 无干扰 | Append | Full |
|---:|---:|---:|---:|
| 10 | 18.28 ± 0.44 | 18.48 ± 0.74 | 18.93 ± 1.76 |
| 50 | 21.31 ± 0.68 | 21.79 ± 0.43 | 24.65 ± 0.27 |
| 100 | 24.23 ± 0.36 | 25.69 ± 0.07 | 31.64 ± 0.11 |
| 150 | 28.73 ± 0.07 | 31.52 ± 0.09 | 40.92 ± 0.35 |
| 200 | 36.24 ± 1.12 | 39.91 ± 0.13 | 52.71 ± 0.80 |
| 250 | 40.23 ± 0.52 | 45.82 ± 1.60 | 61.36 ± 0.40 |

单位ms/token，五次均值±样本标准差。与四并发组的各自配对基线增量见 `single-vs-four-comparison.json`。

[完整报告](../../../../docs/PHASE10_SINGLE_PREFILL_NEW512.md)；[对应四并发组](../../phase12/02-four-prefill-waves-improved-new512/README.md)。

## 图表入口与比较范围

- [背景全输出TPOT](background-tpot.png)与[事件窗口](event-windows.png)分别反映全部63个间隔和实际干扰调度后的局部影响。
- [干扰请求延迟](interferer-latency.png)记录TTFT、拆分和完成时机，[逐步轨迹](decode-step-trajectories.png)保留五次重复的峰值。
- [四并发配对组](../../phase12/02-four-prefill-waves-improved-new512/README.md)使用每波4条独立输入，本组只提交其中第1条。各轮测量时间和基线存在差异，配对增量保存在 [single-vs-four-comparison.json](single-vs-four-comparison.json)。

全部四图均提供同名SVG/PDF，逐重复快照见 [plot-data.json](plot-data.json)，原始证据在 `artifacts/phase10-single-prefill-new512-evidence/`。绘图使用该轮冻结的 `source-code/phase12_plot.py main`，具体位置见完整报告，重画只需数据与绘图依赖。
