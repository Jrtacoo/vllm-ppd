# Phase12 / 每事件四并发干扰

background-tpot：全部127个输出间隔的背景TPOT，以及相对同batch/repeat基线的差值。event-windows：以每波首个干扰实际调度为锚点，逐背景请求取后续1/5/16个输出间隔或全部prefill块影响区间，与基线相同输出序号配对；重叠样本去重。只统计有事件的重复，n保存在数据中。

interferer-latency：干扰TTFT、实际拆分块数，以及在全部背景结束后才结束的干扰比例。decode-step-trajectories：六个代表batch的全部五次原始逐步曲线，不平滑。

事件规则沿用Phase10密集版：8～104输出区间，每4800背景decode token推进量一波，五次均匀相位，平均B/50波；每波4条独立干扰。B10五次合计一波，B250每次五波。GPU显存比例0.95、budget2048、max_seqs254、FCFS/chunked/eager；已完成干扰缓存优先回收，Full不用的预热副本在冷请求到达时回收。该生命周期是本轮显式适配，不是原生默认LRU。

这是4090/Qwen负载扩展实验；事件次数随batch变化，不能直接视为原论文固定四prefill条件的复现。阴影为五次或有事件重复间样本标准差，不是置信区间。
