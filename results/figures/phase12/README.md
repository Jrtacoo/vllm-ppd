# Phase12结果图

三个实验按顺序完成，报告见[阶段报告](../../../docs/TWO_NODE_PHASE12.md)。

1. [TCP与RoCE实际吞吐](01-network/README.md)
2. [每波四并发prefill干扰](02-four-prefill-waves/README.md)
3. [token budget拆分补充](03-token-budget/README.md)

四并发干扰的六档配对结果（batch=10、50、100、150、200、250）：[原版六档](02-four-prefill-waves-six-batches/README.md) / [改进版](02-four-prefill-waves-improved/README.md)。原版完整25档结果保留。

每张图提供PNG/SVG/PDF；plot-data.json保留正式逐重复数据及样本数。阴影或误差线为样本标准差。原始请求和失败记录放在artifacts/phase12-evidence/，不随Git图目录上传。

新增512-token干扰补充：[四并发改进版（512新增）](02-four-prefill-waves-improved-new512/README.md)，与原256-token改进版独立保存。
