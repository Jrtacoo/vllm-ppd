# Phase12：四并发干扰改进版，新增512 tokens

本组由用户授权，作为 `02-four-prefill-waves-improved` 的独立补充，仅将干扰新增输入从256改为512 tokens。原256-token实验及原版结果保留。实际进度以证据目录 `status.json` 为准。

## 配置

| 项目 | 本组设置 |
|---|---|
| 节点 / 模型 | DCN9，单RTX4090，Qwen2.5-7B-Instruct BF16 |
| 背景请求 | 每条独立128历史＋32新增，输出64 tokens |
| 干扰请求 | 每条独立2048历史＋512新增，输出1 token |
| Append / Full | 提交相同2560-token逻辑输入；Append命中2048、计算512；Full使用冷缓存标识，重算2560 |
| 每波干扰 | 同时提交4条独立请求，不保证同一步调度 |
| Batch / 重复 | 10、50、100、150、200、250；每场景5次 |
| 场景 / 正式trial | 无干扰、Append、Full；共90组 |
| 预检 | batch250，以及batch10有事件/无事件，共9组，不纳入正式统计 |
| 事件规则 | 背景输出第8～56区间，每2400个背景decode token推进量一波，五次均匀相位 |
| 波数 | B10五次合计1波；B50/100/150/200/250每次1/2/3/4/5波 |
| 调度 | FCFS、chunked prefill、eager；budget2048、max_num_seqs254 |
| 服务 | max_model_len18432、block16、GPU显存比例0.95，使用既有镜像 |

沿用原改进版的种子、独立历史、请求编号、缓存标识、trial前清缓存和历史预热流程，以及Phase12选择性回收：Full到达时回收不用的预热副本，干扰结束后优先回收其空闲KV块，保护活跃块与未来Append历史。这不是原生默认LRU。

B250保守工作KV估算：背景250×224槽＋干扰20×2576槽＝107520槽，约5.74 GiB。该估算依赖上述回收机制；实际池容量需从本次启动日志重新核验，最低122000槽，并通过逐请求命中及无抢占审核。

## 统计和保存

- 背景全输出TPOT：每请求63个输出间隔平均，再按请求及5次重复求均值；保留零事件重复。
- 事件窗口：以每波首个实际prefill调度为锚点，统计后续1/5/16个背景输出间隔及全部prefill块覆盖区间；按请求编号和输出序号匹配基线，重叠去重，合并SSE导致不可分辨的单步另计排除数。
- 保留干扰TTFT、真实拆分、背景参与数、晚完成比例、KV回收及观察器开销；不重试失败推理。
- 原始请求、SSE、响应、调度轨迹、失败、快照及SHA256保存在 `artifacts/phase12-four-prefill-improved-new512-evidence/`。
- 结果目录为 `results/figures/phase12/02-four-prefill-waves-improved-new512/`，沿用4类图，提供PNG/SVG/PDF和逐重复数据。阴影为重复间样本标准差；B10有事件重复仅1次，无可估计标准差。

入口：[phase12_four_prefill_improved.py](../scripts/benchmark/phase12_four_prefill_improved.py)，依次执行 `prepare --interferer-new 512`、`run --interferer-new 512`。不带参数仍使用256-token设置。控制器在DCN10既有 `codex-xwd` 容器中持久运行；推理服务在DCN9。

## 本轮结果

90组正式trial和9组预检全部通过。正式阶段共24368条请求（包含预热），无请求失败或抢占。实际KV池为124736槽，正式调度观察到的最大活跃KV为66000槽。在全部背景结束后才完成的干扰共0条；本轮独立推理服务已停止并删除。

以下是背景全输出TPOT，单位ms/token；数值为五次重复均值±样本标准差。

| Batch | 无干扰 | Append | Full |
|---:|---:|---:|---:|
| 10 | 18.03 ± 0.42 | 18.69 ± 1.25 | 20.54 ± 6.20 |
| 50 | 20.96 ± 0.36 | 23.87 ± 0.05 | 34.95 ± 0.05 |
| 100 | 23.97 ± 0.03 | 30.53 ± 0.19 | 53.99 ± 0.14 |
| 150 | 28.81 ± 0.14 | 38.80 ± 0.15 | 75.26 ± 0.30 |
| 200 | 35.83 ± 0.19 | 49.56 ± 0.13 | 99.32 ± 0.92 |
| 250 | 39.94 ± 0.21 | 57.70 ± 0.16 | 121.83 ± 1.05 |

B10五次重复只有一次有干扰；全输出均值保留四次零事件重复，事件窗口仅有一次有事件重复，不能估计重复间标准差。事件窗口使用客户端SSE输出间隔，包含调度、HTTP及观察器开销，不是纯GPU计时。

结果图：[背景全输出TPOT](../results/figures/phase12/02-four-prefill-waves-improved-new512/background-tpot.png)、[事件窗口](../results/figures/phase12/02-four-prefill-waves-improved-new512/event-windows.png)、[干扰延迟与拆分](../results/figures/phase12/02-four-prefill-waves-improved-new512/interferer-latency.png)、[五次逐步轨迹](../results/figures/phase12/02-four-prefill-waves-improved-new512/decode-step-trajectories.png)。
