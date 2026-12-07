# Phase12 / token budget补充

2048/1024/512/384分别用新服务运行，背景和干扰输入、四并发事件及相位相同。token-budget-background比较全部输出TPOT与五步窗口配对超额；token-budget-tradeoff在batch250比较背景TPOT、干扰TTFT、拆分块数和延后完成比例。

预算128小于max_num_seqs254，不满足当前vLLM配置约束；384可给250条背景decode之外留下134 tokens/step，但不会保证FCFS对四条prefill均分这134 tokens。延后到背景结束之后的工作没有删除。图中低背景TPOT不自动代表整体吞吐或所有请求时延提升。

容量适配：2048/1024/512服务GPU显存比例0.95；384首次先导出现Append历史淘汰，原始证据保留并排除正式统计，仅384改为0.96后重新先导。各档实际KV池见证据capacity.json。预算也改变背景初始接纳，不能将差异完全归因于干扰拆分，或声称所有条件仅预算不同。

tradeoff左图：颜色表示budget，空心圆表示Append，实心方块表示Full；误差棒单独绘制在节点下方。Append局部放大图保留真实坐标，标出全部四档budget；不移动数据点。
