# Phase12 实验一 TCP / RoCE 链路吞吐

[返回 Phase12](../README.md) · [全部阶段](../../README.md) · [完整报告](../../../../docs/TWO_NODE_PHASE12.md)

两端使用同一100 Gb/s链路、ens7f0np0，Ethernet MTU9000、RoCE MTU4096。HCA为rocep202s0f0、端口1、IPv4 GID3，沿用既有设置。每端固定单个CPU核，全部缓冲区位于主机内存。

| 项目 | 配置 |
|---|---|
| 传输单元 | 16、64、256 MiB，RDMA单个WR载荷 / TCP应用层数据块 |
| 窗口深度 | depth1、16，每窗口发送相应数量的数据块后等待接收端确认 |
| 连接与方向 | 单条TCP流 / 单个QP，dcn9→dcn10及反方向 |
| 重复与时长 | 每条件5次，预热2秒、正式20秒，共120组 |
| 计时边界 | 接收端确认完成的有效载荷，不计内存初始化、注册和最终验证 |

MiB描述应用块或WR载荷，线上报文会分包。depth16保持单流/单QP配置。该测试独立于模型服务，不包含GPU主机中转或vLLM逐层调度。

| 图 | 纵轴与统计 |
|---|---|
| [network-throughput.png](network-throughput.png) | 接收端确认的有效载荷吞吐，Gb/s，五次均值±样本标准差 |
| [network-cpu-cost.png](network-cpu-cost.png) | 发送与接收进程CPU秒数之和 / 有效载荷GiB |

每图提供SVG/PDF。吞吐图虚线100 Gb/s表示链路线速。以dcn9→dcn10、depth1、256 MiB为例，TCP为25.83±0.59 Gb/s，RoCE为97.15±0.20 Gb/s。完整条件下TCP均值约22.9～27.0 Gb/s，RoCE约80.9～97.2 Gb/s，单流结果的适用范围由本组CPU、窗口和内存配置决定。

数据在 [measurements.csv](measurements.csv) 和 [plot-data.json](plot-data.json)，证据在 `artifacts/phase12-evidence/01-network/`。从项目根目录运行 `python scripts/benchmark/phase12_plot.py network` 可离线重画，需要NumPy、Matplotlib。入口可能生成默认README，重画后需保留补充说明。

模型KV端到端对照见 [Phase9 hot32K](../../phase9/extension-hot32k/README.md)，两类实验的计时边界不同。
