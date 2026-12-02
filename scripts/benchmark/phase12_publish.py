#!/usr/bin/env python3
"""Create the final Phase12 report and synchronize without Git mutations."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

import phase12_operate as op

ROOT=Path('/workspace/vllm-ppd');E=ROOT/'artifacts/phase12-evidence';F=ROOT/'results/figures/phase12'


def copy(path):
    relative=path.relative_to(ROOT);remote=op.HOST/relative
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    # The only pre-existing edited file has a known, exact pre-change version.
    old_digest=hashlib.sha256(path.read_bytes().replace(b'!/results/figures/phase12/**/*.csv\n',b'')).hexdigest() if relative==Path('.gitignore') else None
    code=f'''import pathlib,hashlib,shutil,sys
p=pathlib.Path({str(remote)!r});p.parent.mkdir(parents=True,exist_ok=True)
current=hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
if current=={digest!r}:
 for b in iter(lambda:sys.stdin.buffer.read(1048576),b''):pass
else:
 assert current is None or ({old_digest!r} is not None and current=={old_digest!r}),'Existing remote file differs'
 t=p.with_name(p.name+'.phase12-sync-tmp')
 with t.open('wb') as f:shutil.copyfileobj(sys.stdin.buffer,f,1048576)
 assert hashlib.sha256(t.read_bytes()).hexdigest()=={digest!r}
 t.replace(p)
print({digest!r})'''
    with path.open('rb') as f:r=subprocess.run([op.PY,op.HOST_EXEC,'dcn9','python3 -c '+shlex.quote(code)],stdin=f,capture_output=True,text=True)
    if r.returncode or r.stdout.strip()!=digest:raise RuntimeError(str(relative)+': '+r.stderr[-1000:])
    return dict(path=str(relative),sha256=digest,bytes=path.stat().st_size)


def main():
    verification=json.loads((E/'verification.json').read_text());assert verification['passed']
    network=json.loads((F/'01-network/plot-data.json').read_text())['groups']
    main_data=json.loads((F/'02-four-prefill-waves/plot-data.json').read_text())['groups']
    budgets=json.loads((F/'03-token-budget/plot-data.json').read_text())['groups']
    lines=['# Phase12：链路吞吐、四并发干扰与prefill拆分', '',
        '三个实验依次完成，均使用现有运行镜像；本轮为4090/Qwen2.5-7B的适配实验，不宣称与论文H100/Llama-8B的绝对数值等价。', '',
        '通信正式120组，四并发干扰正式375组，预算补充正式360组；另有独立预检/先导，不混入正式均值。全部请求、SSE、失败记录、调度证据和归档校验保存在artifacts/phase12-evidence/。', '',
        '## 1. TCP / RoCE有效载荷吞吐', '',
        '两端同一ens7f0np0、100 Gb/s链路；实际Ethernet MTU9000、RoCE MTU4096，保持原状。HCA rocep202s0f0/端口1/IPv4 GID3。16/64/256 MiB分别作为单RDMA WR载荷和TCP应用块；depth1/16均为单QP/单TCP流，接收端确认窗口后计完成。双方向、五次、预热2秒＋正式20秒。', '',
        '主机内存，无GPU计算或GDR。depth16最大注册/分配4 GiB，每端单个固定CPU核；仅测试子进程以sudo/prlimit获得无限memlock，不修改全局限制。内存初始化/注册和最终验证不计入吞吐；CPU成本为收发进程CPU秒数/GiB。TCP使用系统现有自动调节缓冲区，未改全局参数，RDMA每个WR signaled，窗口末尾WRITE_WITH_IMM＋接收端确认。', '',
        '| 方向 | 窗口深度 | 载荷MiB | TCP Gb/s | RoCE Gb/s |', '|---|---:|---:|---:|---:|']
    for a in ('dcn9','dcn10'):
        for q in (1,16):
            for s in (16,64,256):
                v={r['protocol']:r['goodput_gbps'] for r in network if r['source']==a and r['depth']==q and r['payload_mib']==s}
                lines.append(f'| {a}→{"dcn10" if a=="dcn9" else "dcn9"} | {q} | {s} | {v["tcp"]["mean"]:.2f}±{v["tcp"]["sd"]:.2f} | {v["rdma"]["mean"]:.2f}±{v["rdma"]["sd"]:.2f} |')
    lines+=['','此处为该单流/单核/窗口协议下的实际有效载荷吞吐，不是所有并行配置下的链路上限，也不是Phase9 GPU KV端到端带宽。与旧实验MTU或进程环境不同，不将差异完全归因于传输协议。','',
        '![链路吞吐](../results/figures/phase12/01-network/network-throughput.png)', '',
        '## 2. 每个Phase10事件扩展为四并发', '',
        'batch10～250，步长10，三场景、五次重复。沿用Phase10密集版：输出8～104区间内每4800个背景decode token推进量安排一波，五个均匀相位决定触发位置，平均B/50波；每波并发4条独立干扰，batch250为每次5波共20条。batch10五次共一波，保留零事件重复。', '',
        '背景各256历史＋32新增，输出128；干扰各2048历史＋128新增，输出1。Append提交完整2176-token输入但命中2048；Full以独立冷盐提交相同历史和新增，命中0并重算2176。每trial先清缓存、等量预热各条件所有独立历史；种子包含请求编号，各场景同batch/repeat复用相同逻辑输入。', '',
        'FCFS连续批处理、chunked prefill、eager；budget2048、max_num_seqs254、max_model_len18432、block16。主实验及2048/1024/512补充服务GPU比例0.95，启动容量要求至少122000槽，随后逐请求检查缓存并验证无抢占。384档的容量修正见下一节；实际容量见各budget的capacity.json。', '',
        '实验专用scheduler继承原生调度决策，只改变前缀保留生命周期：结束的干扰块优先回收；Full不用的预热副本在对应冷请求到达时回收。只处理引用计数为0、哈希仍匹配的块，保护活跃KV和未来Append历史；不覆盖编译源码。真实vLLM块池单元验证及B250/低batch先导通过后才开始正式组。该处理不是原生默认LRU，比较结论受此实验条件限制。', '',
        '| Batch | Decode-only ms/token | Append | Full |', '|---:|---:|---:|---:|']
    for b in (10,50,100,150,200,250):
        v={r['scenario']:r['tpot_ms'] for r in main_data if r['batch']==b}
        fmt=lambda x:f'{x["mean"]:.2f}±{x["sd"]:.2f}'
        lines.append(f'| {b} | {fmt(v["decode_only"])} | {fmt(v["append_prefill"])} | {fmt(v["full_prefill"])} |')
    lines+=['','![背景TPOT](../results/figures/phase12/02-four-prefill-waves/background-tpot.png)', '',
        '全输出：每背景请求(末token−首token)/127，再对请求和五次重复平均。窗口：以每波首个实际prefill调度为锚点，每背景取之后1/5/16个输出间隔或prefill块覆盖的间隔，按请求编号和输出序号配对基线；重叠样本去重，合并SSE导致不可辨识的单步单独排除并记录数量。仅有事件重复贡献窗口，样本数保留；不按延迟筛选或平滑。窗口规则支持部分batch及排队到背景结束后的prefill。客户端时延包含调度观察器与缓存回收CPU开销，二者耗时保存在trace中，不等于纯GPU kernel计时。', '',
        '这是在Phase10工作量规则上增加四并发的扩展，随batch变化的事件次数与论文固定四prefill设置有区别。四并发到达也不保证四个prefill进入同一个调度batch。', '',
        '## 3. 调度token budget补充', '',
        '新服务分别测试2048/1024/512/384；六个代表batch、三场景、五次重复，输入/相位/事件相同。小预算同时影响背景初始prefill接纳，不保证各步始终有B条背景decode；实际参与数和部分batch保留，不能将跨预算差异完全归因于干扰prefill拆分。128小于max_num_seqs254，不符合当前vLLM配置约束；384在250条背景decode之外理论剩134tokens/step，实际分配服从FCFS，不保证四个prefill均分。', '',
        '384档首次B250先导无OOM或请求失败，但Append历史未能完整命中，因此整组无效，不纳入正式均值。初始接纳错位使第一波背景输出为26～59 tokens，按独立块取整后背景和待用历史约需126112槽，超过该次实际124944槽；已保存原始失败记录及归档。仅384档将GPU比例提高到0.96、要求至少128000槽后重新先导，工作负载和事件不变。此容量适配与初始接纳差异都是跨预算比较的限制，不能宣称所有运行条件只改变了token budget。冻结的初始源码和恢复源码分别保留SHA256。', '',
        '| Budget | B250 Append TPOT | B250 Full TPOT | Full干扰TTFT ms | Full在背景结束后完成 |', '|---:|---:|---:|---:|---:|']
    for budget in (2048,1024,512,384):
        v={r['scenario']:r for r in budgets if r['batch']==250 and r['budget']==budget}
        a=v['append_prefill'];f=v['full_prefill']
        lines.append(f'| {budget} | {a["tpot_ms"]["mean"]:.2f} | {f["tpot_ms"]["mean"]:.2f} | {f["mean_interferer_ttft_ms"]["mean"]:.2f} | {f["late_interferers"]}/{f["interferers"]} |')
    lines+=['','![预算权衡](../results/figures/phase12/03-token-budget/token-budget-background.png)', '',
        '必须同时评估背景TPOT、干扰TTFT、实际拆分块数和延后完成比例；不能把推迟到背景结束后的干扰自动解释为整体优化。所有计划波次均发送，等待队列不人为清空，干扰输出和失败都保留。', '',
        '## 证据与复画', '',
        '- 通信：01-network/逐条件日志、计数器、完成窗口耗时、results.json和verification.json。',
        '- 推理：02-four-prefill-waves/和03-token-budget/各budget的archives/保存每组原始请求/SSE/响应/trace；archive-manifests/逐文件SHA256；summaries/逐组审计。先核验归档和dcn9副本再删除重复scratch。',
        '- preparation-attempt-*保留通信准备失败、短TCP预检，以及384档缓存淘汰导致的无效先导；正式结果不含这些记录。',
        '- results/figures/phase12/含PNG/SVG/PDF、数据JSON/CSV及说明；scripts/benchmark/phase12_plot.py可复画。source-sha256.json固定实际运行源码。',
        '- 未修改驱动/网络/固件或JITServe，未增加镜像；仅停止并删除本轮有明确名称的模型容器；不提交或推送Git。', '']
    report=ROOT/'docs/TWO_NODE_PHASE12.md';report.write_text('\n'.join(lines))
    (F/'README.md').write_text('# Phase12结果图\n\n三个实验按顺序完成，报告见[阶段报告](../../../docs/TWO_NODE_PHASE12.md)。\n\n1. [TCP与RoCE实际吞吐](01-network/README.md)\n2. [每波四并发prefill干扰](02-four-prefill-waves/README.md)\n3. [token budget拆分补充](03-token-budget/README.md)\n\n每张图提供PNG/SVG/PDF；plot-data.json保留正式逐重复数据及样本数。阴影或误差线为样本标准差。原始请求和失败记录放在artifacts/phase12-evidence/，不随Git图目录上传。\n')
    files=[report,ROOT/'.gitignore',*sorted(F.rglob('*')),*sorted((ROOT/'scripts/benchmark').glob('phase12_*'))]
    receipts=[copy(p) for p in files if p.is_file()]
    (E/'published-sync-verification.json').write_text(json.dumps(dict(passed=True,files=receipts),indent=2)+'\n')
    for p in (E/'sync-verification.json',E/'published-sync-verification.json'):
        copy(p)
    completed=E/'completed.json'
    completed.write_text(json.dumps(dict(passed=True,network_formal_cases=120,main_formal_trials=375,
        supplement_formal_trials=360,report='docs/TWO_NODE_PHASE12.md',figures='results/figures/phase12',
        evidence_sync='sync-verification.json',published_sync='published-sync-verification.json'),indent=2)+'\n')
    copy(completed)
    print('Report and figures synchronized:',len(receipts),'files; no Git commit/push')


if __name__=='__main__':main()
