# Phase12 / 每事件四并发干扰

[返回 Phase12](../README.md) · [全部阶段](../../README.md)

background-tpot：全部127个输出间隔的背景TPOT，以及相对同batch/repeat基线的差值。event-windows：以每波首个干扰实际调度为锚点，逐背景请求取后续1/5/16个输出间隔或全部prefill块影响区间，与基线相同输出序号配对；重叠样本去重。只统计有事件的重复，n保存在数据中。

interferer-latency：干扰TTFT、实际拆分块数，以及在全部背景结束后才结束的干扰比例。decode-step-trajectories：六个代表batch的全部五次原始逐步曲线，不平滑。

事件规则沿用Phase10密集版：8～104输出区间，每4800背景decode token推进量一波，五次均匀相位，平均B/50波；每波4条独立干扰。B10五次合计一波，B250每次五波。GPU显存比例0.95、budget2048、max_seqs254、FCFS/chunked/eager；已完成干扰缓存优先回收，Full不用的预热副本在冷请求到达时回收。该生命周期是本轮显式适配，不是原生默认LRU。

这是4090/Qwen负载扩展实验；事件次数随batch变化，不能直接视为原论文固定四prefill条件的复现。阴影为五次或有事件重复间样本标准差，不是置信区间。

## 原版六档配对视图

仅筛选原版正式实验中batch=10, 50, 100, 150, 200, 250的数据，每种场景仍保留全部五次重复。没有重新运行推理、插值或修改任何测量值；窗口定义和均值±样本标准差的统计方式与原版一致。

与[改进版](../02-four-prefill-waves-improved/README.md)按相同文件名配对：

| 结果图 | 原版六档 | 改进版 |
|---|---|---|
| 背景全输出TPOT | [图](background-tpot.png) | [图](../02-four-prefill-waves-improved/background-tpot.png) |
| 事件窗口 | [图](event-windows.png) | [图](../02-four-prefill-waves-improved/event-windows.png) |
| 干扰延迟与拆分 | [图](interferer-latency.png) | [图](../02-four-prefill-waves-improved/interferer-latency.png) |
| 五次逐步轨迹 | [图](decode-step-trajectories.png) | [图](../02-four-prefill-waves-improved/decode-step-trajectories.png) |

原版背景256历史＋32新增→128输出，干扰2048历史＋128新增→1输出；改进版背景128历史＋32新增→64输出，干扰2048历史＋256新增→1输出。原版/改进版的触发区间分别为8～104/8～56，每波工作量间隔分别为4800/2400。配对视图使用相同batch和图表结构，各图纵轴按各自数据取值，不强制统一范围。

复画：`/workspace/ppd-paper-tools/bin/python scripts/benchmark/phase12_plot.py six`。

## 样本归属

本目录包含6档×3场景×5次＝90个既有trial，属于原版375组的子集。[原版完整25档](../02-four-prefill-waves/README.md)提供主要结论和证据入口，汇总实验总量时不重复计算本目录。

本目录仍是原版256历史＋32新增→128输出背景配置。[512新增改进版](../02-four-prefill-waves-improved-new512/README.md)背景输出缩短为64，逐图比较需同时核对输出间隔数和波次触发区间。
