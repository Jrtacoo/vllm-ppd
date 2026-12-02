# Phase12 / 通信吞吐

network-throughput为接收端确认完成后的有效载荷吞吐；network-cpu-cost为收发两端CPU秒数之和除以有效载荷GiB。

16/64/256为MiB，RDMA每WR承载该大小，TCP为每个应用层数据块大小，不是线上包或TCP segment大小。depth=16每窗口连续发送16块后确认，不是16条TCP流。两种方式均为一条连接/QP、主机内存。该测试不含GPU staging或vLLM层间调度。

曲线为五次均值±样本标准差，虚线100 Gb/s为链路线速，非有效载荷保证值。单核TCP结果不能视为该链路所有并行配置的极限。
