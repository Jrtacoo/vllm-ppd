# Phase12 链路吞吐、四并发干扰与 prefill 拆分

[返回全部阶段](../README.md) · [主实验报告](../../../docs/TWO_NODE_PHASE12.md)

三个主实验已按顺序完成，后续增加了短背景和512-token新增输入补充。以下目录分别保存各轮数据。

| 结果目录 | 配置与样本 | 图表 |
|---|---|---|
| [01-network](01-network/README.md) | 单流 TCP / 单 QP RoCE，16/64/256 MiB，depth1/16，双方向，各5次，共120组 | 有效载荷吞吐、两端 CPU 成本 |
| [02-four-prefill-waves](02-four-prefill-waves/README.md) | batch10～250步长10，背景256＋32→128，干扰2048＋128→1，每波4条，5次，共375 trial | 全输出 TPOT、事件窗口、干扰延迟与拆分、逐步轨迹 |
| [02-four-prefill-waves-six-batches](02-four-prefill-waves-six-batches/README.md) | 原版六档数据视图，90 trial，来自上述375组，无新增推理 | 与改进版配对的同名四类图 |
| [02-four-prefill-waves-improved](02-four-prefill-waves-improved/README.md) | 六档，背景128＋32→64，干扰2048＋256→1，每波4条，5次，共90 trial | 同上四类图 |
| [02-four-prefill-waves-improved-new512](02-four-prefill-waves-improved-new512/README.md) | 六档，背景128＋32→64，干扰2048＋512→1，每波4条，5次，共90 trial | 同上四类图 |
| [03-token-budget](03-token-budget/README.md) | 原版负载，budget2048/1024/512/384，六档、5次，共360 trial | 背景及五步窗口 TPOT、时延与拆分权衡 |

输入写法为“历史＋新增→输出”，单位为 token。六档为10、50、100、150、200、250。原版六档视图与完整25档来自同一批实验，汇总时不能重复计数。

## 波次与统计

原版在背景输出8～104区间，每4800个背景 decode token 推进量安排一波。短背景版在8～56区间，每2400个背景 decode token 安排一波。五次重复使用均匀相位，平均波数为 batch/50。batch10五次合计一波，batch50/100/150/200/250每次分别1/2/3/4/5波，每波同时提交4条独立干扰。四并发到达不保证同一步计算。

全输出 TPOT 保留零事件重复，窗口仅使用有事件且可配对的输出间隔。阴影采用重复间样本标准差，只有一次有事件重复时无法估计标准差。各目录保存 `plot-data.json`，提供 PNG/SVG/PDF。

## 主要观测

- 链路实验的 TCP 单流吞吐约22.9～27.0 Gb/s，RoCE约80.9～97.2 Gb/s，属于本组单核、窗口和主机内存条件。
- 原版 batch250 全输出 TPOT 为无干扰41.55、Append44.40、Full77.10 ms/token，Full重算对背景延迟影响更大。
- 新增256改进版的 batch250 为40.40、49.88、114.45 ms/token，新增512版为39.94、57.70、121.83 ms/token。跨轮基线有差异，配置变化应结合各自配对基线解释。
- budget变小同时改变干扰拆分和背景初始接纳。Full背景TPOT下降可能伴随干扰延后完成，需结合TTFT和完成比例判断。Append在384档变差的原因留待 Phase13 实验一验证。

四并发实验采用显式选择性缓存回收，保护活跃块与未来Append历史，完成的干扰KV优先回收。384档GPU显存比例为0.96，其他预算为0.95，这些条件都影响跨组解释。

## 证据与关联实验

主实验原始证据在 `artifacts/phase12-evidence/`，改进版分别在 `artifacts/phase12-four-prefill-improved-evidence/` 和 `artifacts/phase12-four-prefill-improved-new512-evidence/`。请求、SSE、失败、调度及缓存审计均保留，原始目录按现有Git规则忽略。

[Phase10 每波一条512新增补充](../phase10/single-prefill-new512/README.md)与本阶段每波四条512组配对。[Phase13](../phase13/README.md)当前仅完成算力测量实验二，尚未完成预算异常或算子波谷根因分析。

主图入口为 `scripts/benchmark/phase12_plot.py`，接受 `network`、`main`、`six`、`all`。改进版使用各轮冻结的绘图源码，具体位置见子目录说明。绘图入口可能同时生成README，重画后应核对说明是否保留。
