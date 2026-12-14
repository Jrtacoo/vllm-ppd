# Phase12 实验三 Token Budget 拆分

[返回 Phase12](../README.md) · [全部阶段](../../README.md) · [完整报告](../../../../docs/TWO_NODE_PHASE12.md)

四个budget分别启用新服务，测试2048、1024、512、384。每档背景batch为10、50、100、150、200、250，三场景各5次，共360组正式trial。沿用原版背景256历史＋32新增→128输出，干扰2048历史＋128新增→1输出，每波同时提交4条独立请求，五次平均波数为batch/50。输入、相位与事件规则一致。

## 结果图

| 图 | 阅读方式 |
|---|---|
| [token-budget-background.png](token-budget-background.png) | 上排为背景全部127个输出间隔的TPOT，下排为实际干扰调度后五步的配对超额TPOT，按Append/Full分列 |
| [token-budget-tradeoff.png](token-budget-tradeoff.png) | batch250，左图为背景TPOT与干扰TTFT，中图为实际拆分块数，右图为背景结束后才完成的干扰比例 |

两图均有SVG/PDF。左图颜色表示budget，空心圆为Append，实心方块为Full，各4点。误差棒位于节点下方，Append局部放大保留真实坐标，以便分辨接近的节点。主统计为五次或有事件重复间的均值±样本标准差。

## 观测与限制

下表为batch250的重复均值，TPOT单位ms/token，TTFT单位ms。

| Budget | Append背景TPOT | Full背景TPOT | Full干扰TTFT | Full在背景结束后完成 |
|---:|---:|---:|---:|---:|
| 2048 | 44.02 | 76.53 | 821.99 | 0/100 |
| 1024 | 43.86 | 81.24 | 993.05 | 0/100 |
| 512 | 44.54 | 73.87 | 3220.43 | 31/100 |
| 384 | 45.82 | 62.53 | 4245.30 | 59/100 |

384理论上在250条背景decode之外留下134 tokens/step，实际分配服从FCFS，不保证四条prefill均分。预算128小于max_num_seqs254，不满足该服务配置约束，未作为正式档位。

小预算同时改变背景初始prefill接纳和实际背景参与数，后续工作可能排队到背景结束后。应同时看背景时延、干扰TTFT及延后比例。Append1024相对2048的均值差异很小，当前结果未建立显著性结论。

384首次先导出现Append历史淘汰，已保留并排除正式统计。仅384将GPU显存比例从0.95提高至0.96，最终KV池129344槽，其余档为0.95。跨budget比较包含容量和初始接纳的差异。384较差及1024变化的根因分析属于 [Phase13实验一](../../phase13/README.md)，目前尚未开展。

## 数据与重画

逐重复数据在 [plot-data.json](plot-data.json)，原始请求、SSE、调度、失败先导及各档capacity.json在 `artifacts/phase12-evidence/03-token-budget/`。

入口为 `scripts/benchmark/phase12_plot.py` 中的 `budget_plots()`，现有命令行通过 `python scripts/benchmark/phase12_plot.py all` 同时重画主实验图，需要NumPy、Matplotlib。该命令会生成默认README，后续说明需核对保留。
