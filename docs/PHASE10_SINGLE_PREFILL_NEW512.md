# Phase10：背景64输出、单请求干扰新增512 tokens

2026-12-10获准执行。本组是Phase10的独立补充，使用最新四并发改进版的长度和事件规则，每波仅提交一条干扰。旧Phase10和Phase12结果保留；进度以 `artifacts/phase10-single-prefill-new512-evidence/status.json` 为准。

## 配置

| 项目 | 设置 |
|---|---|
| 环境 | DCN9单RTX4090，Qwen2.5-7B-Instruct BF16；既有 `ppd-qwen25:source-cu129` 镜像 |
| 背景 | 各自独立128历史＋32新增，固定输出64 tokens |
| 干扰 | 各自独立2048历史＋512新增，固定输出1 token |
| Append / Full | 均提交2560-token逻辑输入；Append命中2048、计算512，Full冷缓存标识、重算2560 |
| 每波请求数 | 1，选取四并发组对应波的第1条输入，原始种子编号为 `4×wave_index` |
| Batch / 重复 | 10、50、100、150、200、250；无干扰、Append、Full各5次，90组正式trial |
| 独立预检 | batch250，以及batch10有事件/无事件，共9组，不纳入正式均值 |
| 触发规则 | 背景最低输出进度8～56区间，每2400个背景decode token推进量一波，五次均匀相位；沿用四并发组具体位置 |
| 波数 | B10五次合计1波，其余四次0波；B50/100/150/200/250每次1/2/3/4/5波 |
| 调度 | FCFS、chunked prefill、eager；token budget2048、max_num_seqs254 |
| 容量参数 | max_model_len18432、block16、GPU显存比例0.95；启动KV池要求至少122000槽 |

背景输入、所选干扰的全部历史与新增输入、触发位置通过30个batch/repeat单元的离线配对校验。三场景使用相同逻辑输入；每trial清前缀缓存，再等量预热背景与候选单请求历史，不预热其他三个波成员。事件按背景输出进度触发，不额外等待上一条干扰完成。

沿用Phase12选择性回收：Full到达时回收不用的预热历史，完成的干扰KV优先回收；只操作引用计数为0、哈希仍匹配的空闲块，保护活跃KV和未来Append历史。这不是原生默认LRU，也没有覆盖镜像中 `/opt/ppd/vllm-source` 的编译产物。

B250保守工作KV为250×224＋5×2576＝68880槽，约3.68 GiB，依赖上述副本回收。实际池从本次启动日志重新核验；逐请求核对背景命中128、Append命中2048、Full命中0，并验证无抢占。

## 统计与保存

- 全输出背景TPOT：每条背景请求 `(末token到达时间−首token到达时间)/63`，先平均请求，再汇总5次重复的均值±样本标准差；保留零事件重复。
- 事件窗口：以每波首个实际干扰prefill调度为锚点，统计后续1/5/16个背景输出间隔和全部prefill块覆盖区间；按请求编号及输出序号配对本轮基线，重叠去重。合并SSE导致不可辨识的单步单独记录排除量。
- 同时保留干扰TTFT、实际拆分、背景参与数、晚完成比例、选择性回收和观察器开销；不按延迟筛选或平滑，不重试失败推理。
- B10只有一次有事件重复，窗口没有可估计的重复间标准差；全输出均值保留其余零事件重复。
- 本轮重新测量无干扰基线；与四并发组比较时结合各自配对基线的增量，不能将跨轮环境波动当作干扰收益。

证据：`artifacts/phase10-single-prefill-new512-evidence/`，包含原始请求、SSE、响应、调度轨迹、失败、归档SHA256、源码快照与配置。每组先验证归档和DCN9副本，再移除重复scratch。

图表：`results/figures/phase10/single-prefill-new512/`，提供全输出TPOT、事件窗口、干扰延迟与拆分、五次逐步轨迹四类PNG/SVG/PDF，以及 `plot-data.json`。图片统计的是背景decode的输出间隔，干扰TTFT单独展示。

入口：[phase10_single_prefill_new512.py](../scripts/benchmark/phase10_single_prefill_new512.py)，依次执行 `prepare`、`run`。控制器在DCN10既有 `codex-xwd` 容器中持久运行，推理服务在DCN9；复用冻结的Phase12采集/审计模块并明确记录替换和SHA256，不修改原实验脚本。

## 本轮结果

90组正式trial及9组预检全部通过，正式阶段23192条请求（含预热），其中干扰152条。无请求失败或抢占；全部背景结束后才完成的干扰0条。实际KV池124736槽，最大观察活跃KV为58560槽，最大实际调度序列数251。本轮专用服务已停止并删除。

背景全输出TPOT，单位ms/token，五次重复均值±样本标准差：

| Batch | 无干扰 | Append | Full |
|---:|---:|---:|---:|
| 10 | 18.28 ± 0.44 | 18.48 ± 0.74 | 18.93 ± 1.76 |
| 50 | 21.31 ± 0.68 | 21.79 ± 0.43 | 24.65 ± 0.27 |
| 100 | 24.23 ± 0.36 | 25.69 ± 0.07 | 31.64 ± 0.11 |
| 150 | 28.73 ± 0.07 | 31.52 ± 0.09 | 40.92 ± 0.35 |
| 200 | 36.24 ± 1.12 | 39.91 ± 0.13 | 52.71 ± 0.80 |
| 250 | 40.23 ± 0.52 | 45.82 ± 1.60 | 61.36 ± 0.40 |

实际每请求prefill拆分块数：Append=[1]，Full=[2]。以调度轨迹为准，不将一次客户端提交等同于一次GPU前向。

四并发组与本组使用各自本轮基线比较，逐batch数据在 `single-vs-four-comparison.json`。本组不预热另外三条未提交请求，缓存驻留量相应减少。客户端TPOT包含HTTP/SSE、调度观察和缓存回收开销，不是纯GPU计时。B10仅一次有事件重复，其窗口没有可估计的重复间标准差。

结果图：[全输出TPOT](../results/figures/phase10/single-prefill-new512/background-tpot.png)、[事件窗口](../results/figures/phase10/single-prefill-new512/event-windows.png)、[干扰延迟与拆分](../results/figures/phase10/single-prefill-new512/interferer-latency.png)、[逐步轨迹](../results/figures/phase10/single-prefill-new512/decode-step-trajectories.png)。
