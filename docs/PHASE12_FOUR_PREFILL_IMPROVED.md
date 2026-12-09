# Phase12：四并发干扰改进实验

本轮为 `02-four-prefill-waves` 的独立补充，不覆盖原实验。2026-12-09 获准启动，当前进度以证据目录中的 `status.json` 为准；容量预检和正式实验结果不预先假定通过。

## 工作负载

| 项目 | 原实验 | 本轮改进 |
|---|---|---|
| 背景历史 / 新增 / 输出 | 256 / 32 / 128 tokens | 128 / 32 / 64 tokens |
| 干扰历史 / 新增 / 输出 | 2048 / 128 / 1 tokens | 2048 / 256 / 1 tokens |
| 干扰输出触发区间 | 第8～104个背景输出token | 第8～56个背景输出token |
| 每波工作量间隔 | 4800个背景decode token | 2400个背景decode token |
| 背景TPOT分母 | 127个输出间隔 | 63个输出间隔 |

背景batch为10、50、100、150、200、250六档；无干扰、Append、Full三种场景，各重复5次，合计90组正式trial。另有batch250及batch10有事件/无事件的9组预检trial，不纳入正式均值。用户在正式请求发出前将原计划25档缩减为六档；前一次仅启动准备的记录单独保留。

每波并发提交4条独立干扰。五次重复使用均匀相位，平均波数保持batch/50：batch10五次合计1波；batch50/100/150/200/250每次分别1/2/3/4/5波。到达并发不保证同一调度步计算。Append提交完整2304-token输入，命中2048、计算256；Full以独立冷缓存标识提交相同逻辑输入，命中0、重算2304。

请求由固定token池和包含请求编号的确定性种子构造，同batch/repeat的三场景复用相同逻辑输入。每个trial清前缀缓存并预热所有独立历史，预热不纳入正式请求延迟。

## 服务和显存条件

DCN9单张RTX4090，Qwen2.5-7B-Instruct BF16，既有 `ppd-qwen25:source-cu129` 镜像。FCFS连续批处理、chunked prefill、eager；token budget2048、max_num_seqs254、max_model_len18432、block16、GPU显存比例0.95。使用独立服务，不停止其他GPU任务，不覆盖镜像中 `/opt/ppd/vllm-source` 的编译产物。

沿用Phase12显式选择性缓存回收：Full冷请求到达时回收其不使用的预热历史；完成的干扰KV优先供后续分配。仅触碰引用计数为0、缓存哈希匹配的块，保护活跃请求和待用Append历史。该机制不等同于原生默认LRU。

batch250的保守工作负载KV量为102400槽（背景56000＋20条干扰46400），约5.47GiB；该估算依赖上述预热副本回收条件。启动日志中的实际KV池必须达到122000槽，并通过逐请求缓存命中、调度限额和无抢占审核后才继续正式实验。

## 指标与证据

- 全输出TPOT：每条背景请求 `(末token到达时间−首token到达时间)/63`，再对请求及五次重复求均值；零干扰重复保留。
- 窗口：以每波首个实际干扰prefill调度为锚点，统计后续1/5/16个输出间隔及全部prefill块覆盖区间，与基线按请求编号和输出序号配对；重叠去重，无法区分单步的合并SSE单独记录排除量，仅有事件的重复贡献窗口。
- 同时记录干扰TTFT、真实prefill拆分、实际背景参与数、背景结束后完成比例、缓存回收与观察器开销。背景输出缩短后，晚到干扰和截断窗口需结合样本数解释。
- 原始请求、SSE、响应、调度轨迹和失败全部保留；不重试失败推理。归档逐文件校验SHA256并同步DCN9后，才移除本轮重复scratch。

入口：[phase12_four_prefill_improved.py](../scripts/benchmark/phase12_four_prefill_improved.py)。入口以显式、计数检查的替换生成本轮独立源码快照，保留原始及快照SHA256，原Phase12脚本不修改。

证据：`artifacts/phase12-four-prefill-improved-evidence/`。本轮计划结果目录：`results/figures/phase12/02-four-prefill-waves-improved/`，输出PNG/SVG/PDF及可复画的 `plot-data.json`。

## 本轮结果

90组正式trial及9组预检全部通过，正式请求共24368条（包含预热）；缓存命中符合预期，无抢占。实际KV池124736槽；本轮专用服务已停止并删除。所有正式干扰均在全部背景结束前完成。

下表为五次重复的背景全输出TPOT均值±样本标准差，单位ms/token。

| Batch | 无干扰 | Append | Full |
|---:|---:|---:|---:|
| 10 | 17.98 ± 0.20 | 18.19 ± 0.66 | 20.25 ± 5.50 |
| 50 | 20.79 ± 0.13 | 22.36 ± 0.11 | 33.61 ± 0.24 |
| 100 | 23.91 ± 0.05 | 27.65 ± 0.27 | 50.90 ± 0.20 |
| 150 | 29.08 ± 0.47 | 34.29 ± 0.62 | 70.77 ± 0.56 |
| 200 | 36.10 ± 0.11 | 43.74 ± 0.49 | 92.69 ± 0.39 |
| 250 | 40.40 ± 0.18 | 49.88 ± 0.73 | 114.45 ± 1.62 |

batch10的五次重复中仅一次有干扰，因此全输出均值和标准差混合了零事件重复；事件窗口只由有干扰的那次重复贡献，不能将全输出曲线接近基线解读为单次干扰几乎没有影响。客户端时延包含HTTP/SSE、调度观察器和缓存回收开销，不是纯GPU计时。该实验同时改变背景长度、干扰新增长度和触发间隔，不能仅据新旧结果差异归因于某一个参数。

结果图：
- [全输出TPOT](../results/figures/phase12/02-four-prefill-waves-improved/background-tpot.png)
- [事件窗口](../results/figures/phase12/02-four-prefill-waves-improved/event-windows.png)
- [干扰延迟与拆分](../results/figures/phase12/02-four-prefill-waves-improved/interferer-latency.png)
- [五次逐步轨迹](../results/figures/phase12/02-four-prefill-waves-improved/decode-step-trajectories.png)

每张图提供PNG/SVG/PDF。逐重复数据和窗口样本数保存在同目录 `plot-data.json`，失败与原始证据不随图目录上传。
