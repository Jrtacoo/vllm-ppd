# Phase8 小干扰与局部窗口

[返回 Phase8](../README.md) · [全部阶段](../../README.md) · [完整报告](../../../../docs/TWO_NODE_PHASE8_SMALL_PREFILL.md)

六档背景 batch 为10、50、100、150、200、250，三种场景各重复3次，共54个正式 trial、13770条请求。背景每条独立256历史＋4新增，输出128 token。干扰为256历史＋32新增，输出1 token，在所有背景至少输出8 token 后提交一次。Append复用256历史、计算32，Full冷缓存重算全部288 token。

固定 token budget2048、max_num_seqs251、GPU显存比例0.90。正式请求、缓存命中、计算量、完整 batch 及无抢占审核均通过。

| 图 | 统计内容 |
|---|---|
| [background-tpot.png](background-tpot.png) | 背景全部127个输出间隔的 TPOT，先平均请求，再汇总三次重复 |
| [paired-impact.png](paired-impact.png) | 相对同 batch、同重复基线的配对影响 |
| [event-windows.png](event-windows.png) | 实际干扰混合步骤起的1、4、8、16步窗口 |
| [background-tpot-first5.png](background-tpot-first5.png) | offset0～4，即首个完整混合步骤及随后四步的平均 TPOT |

每图提供同名 SVG/PDF。误差线采用重复间样本标准差，event-windows为便于阅读省略误差线，快照保留标准差。五步图按相同背景请求和输出位置匹配基线，各 batch、两类干扰均有三次完整重复。其他窗口排除76个局部不完整步骤并记录，不影响全输出统计。

本组32-token干扰的全输出平均影响较小，小 batch 下局部仍可出现可见停顿。单次干扰的全程平均不足以确定算子资源争用的根因。

`plot-data.json` 为绘图快照，`generate.py` 可离线重画。安装上级目录依赖后，从项目根目录显式指定快照和输出路径。

```bash
python -m pip install -r results/figures/phase8/requirements.txt
python results/figures/phase8/small-prefill/generate.py --snapshot results/figures/phase8/small-prefill/plot-data.json --out results/figures/phase8/small-prefill
```

原始证据在 `artifacts/phase8-small-prefill-evidence/`，原始派生分析在 `artifacts/phase8-small-prefill-analysis/`，增加前五步统计后的分析在 `artifacts/phase8-small-prefill-analysis-event5/`。本目录快照已包含前五步数据，重画无需原始证据。
