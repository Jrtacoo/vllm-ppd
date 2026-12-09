#!/usr/bin/env python3
"""Portable, unsmoothed Phase12 plots from audited measured data only."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics as st

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
# Frozen copies live one directory deeper, so resolve the project explicitly.
if not (ROOT/'scripts').exists():ROOT=Path('/workspace/vllm-ppd')
E=ROOT/'artifacts/phase12-evidence';OUT=ROOT/'results/figures/phase12'
COLORS={'decode_only':'#436A9E','append_prefill':'#169C88','full_prefill':'#E38B33'}
LABELS={'decode_only':'Decode only','append_prefill':'Append (reuse 2K)','full_prefill':'Full (recompute 2K + 128)'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,
    'axes.labelsize':10,'axes.spines.top':False,'axes.spines.right':False,
    'axes.grid':True,'grid.alpha':.18,'grid.linewidth':.6,'figure.dpi':140,
    'savefig.dpi':200,'legend.frameon':False,'svg.fonttype':'none','pdf.fonttype':42})


def savejson(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
def stats(values):return dict(mean=st.mean(values),sd=st.stdev(values) if len(values)>1 else 0,n=len(values))
def finish(fig,d,name,foot):
    fig.text(.01,.015,foot,ha='left',va='bottom',fontsize=8,color='#55616C')
    fig.tight_layout(rect=(0,.075,1,.96))
    for ext in ('png','svg','pdf'):fig.savefig(d/(name+'.'+ext),bbox_inches='tight')
    plt.close(fig)


def network():
    d=OUT/'01-network';d.mkdir(parents=True,exist_ok=True)
    post=E/'01-network/post-measurement-host-facts.json'
    if not post.exists() and (E/'01-network/results.json').exists():
        import phase12_operate as op
        code='''import json,pathlib,platform,subprocess,time
keys=['net/core/rmem_max','net/core/wmem_max','net/ipv4/tcp_rmem','net/ipv4/tcp_wmem','net/ipv4/tcp_moderate_rcvbuf','net/ipv4/tcp_congestion_control']
def run(args):
 p=subprocess.run(args,capture_output=True,text=True,timeout=30);return dict(rc=p.returncode,out=p.stdout,err=p.stderr)
print(json.dumps(dict(wall_ns=time.time_ns(),kernel=platform.uname()._asdict(),sysctls={k:pathlib.Path('/proc/sys',k).read_text().strip() for k in keys},compiler=run(['gcc','--version']),cpu=run(['lscpu']),nic_driver=run(['ethtool','-i','ens7f0np0']),ethernet_mtu=pathlib.Path('/sys/class/net/ens7f0np0/mtu').read_text(),rdma_port=run(['ibv_devinfo','-d','rocep202s0f0','-i','1']),nic_numa_node=pathlib.Path('/sys/class/net/ens7f0np0/device/numa_node').read_text(),cpu0_numa_nodes=[p.name for p in pathlib.Path('/sys/devices/system/cpu/cpu0').glob('node*')],sampling='After all 120 formal transfers; read-only, before model experiments')))'''
        savejson(post,{n:json.loads(op.host(n,code)) for n in ('dcn9','dcn10')})
    if (E/'01-network/results.json').exists():
        raw=json.loads((E/'01-network/results.json').read_text())
        verification=json.loads((E/'01-network/verification.json').read_text())
        assert verification['passed'] and len(raw)==120 and all(r['passed'] for r in raw)
        flat=[];groups=defaultdict(list)
        for r in raw:
            tx=r['sender'];rx=r['receiver'];gib=tx['payload_bytes']/2**30
            row=dict(protocol=r['protocol'],payload_mib=r['bytes']//2**20,depth=r['depth'],
                source=r['source'],target=r['target'],goodput_gbps=tx['goodput_gbps'],goodput_GBps=tx['goodput_gbps']/8,
                cpu_sender_s_per_GiB=tx['cpu_seconds']/gib,cpu_receiver_s_per_GiB=rx['cpu_seconds']/gib,
                cpu_total_s_per_GiB=(tx['cpu_seconds']+rx['cpu_seconds'])/gib,tcp_retrans=tx['tcp_total_retrans'],
                duration_seconds=tx['seconds'],windows=tx['windows'],label=r['label'])
            flat.append(row);groups[r['protocol'],row['payload_mib'],r['depth'],r['source']].append(row)
        summary=[]
        for (p,s,q,a),rr in sorted(groups.items()):
            summary.append(dict(protocol=p,payload_mib=s,depth=q,source=a,target='dcn10' if a=='dcn9' else 'dcn9',
                goodput_gbps=stats([r['goodput_gbps'] for r in rr]),cpu_total_s_per_GiB=stats([r['cpu_total_s_per_GiB'] for r in rr])))
    else:
        published=json.loads((d/'plot-data.json').read_text())
        flat=published['trials'];summary=published['groups'];verification=published['verification']
        assert verification['passed'] and len(flat)==120
    savejson(d/'plot-data.json',dict(source='artifacts/phase12-evidence/01-network',trials=flat,groups=summary,verification=verification))
    with (d/'measurements.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    for metric,title,ylabel,name in [('goodput_gbps','Completed payload throughput','Effective payload throughput (Gb/s)','network-throughput'),
            ('cpu_total_s_per_GiB','CPU cost of completed transfers','Sender + receiver CPU time (s / GiB)','network-cpu-cost')]:
        fig,axes=plt.subplots(2,2,figsize=(11,7),sharex=True,sharey=True)
        for row,a in enumerate(('dcn9','dcn10')):
            for col,q in enumerate((1,16)):
                ax=axes[row,col]
                for p,color,label in [('tcp','#436A9E','TCP single flow'),('rdma','#169C88','RoCE WRITE, one QP')]:
                    rr=sorted([r for r in summary if r['source']==a and r['depth']==q and r['protocol']==p],key=lambda r:r['payload_mib'])
                    x=np.arange(3);y=[r[metric]['mean'] for r in rr];sd=[r[metric]['sd'] for r in rr]
                    ax.errorbar(x,y,yerr=sd,color=color,marker='o',linewidth=2,capsize=4,label=label)
                    if metric=='goodput_gbps':
                        for xx,yy in zip(x,y):ax.annotate(f'{yy:.1f}',(xx,yy),xytext=(0,7),textcoords='offset points',ha='center',fontsize=8,color=color)
                ax.set_xticks(range(3),['16','64','256']);ax.set_ylim(bottom=0)
                if metric=='goodput_gbps':ax.axhline(100,color='#84919C',ls='--',lw=.9);ax.set_ylim(0,109)
                ax.set_title(f'{a} → {"dcn10" if a=="dcn9" else "dcn9"}  |  window depth {q}')
                if col==0:ax.set_ylabel(ylabel)
                if row==1:ax.set_xlabel('Payload per WR / TCP application block (MiB)')
        axes[0,0].legend(loc='lower right' if metric=='goodput_gbps' else 'best')
        fig.suptitle('Phase12 · '+title,fontsize=15,fontweight='bold')
        finish(fig,d,name,'Host memory · same 100 Gb/s link · Ethernet MTU 9000 / RoCE MTU 4096 · 5 repeats, mean ± sample SD\nReceiver-confirmed windows; setup, memory registration and final validation excluded. One pinned CPU per endpoint; no GPU compute.')
    (d/'README.md').write_text('# Phase12 / 通信吞吐\n\nnetwork-throughput为接收端确认完成后的有效载荷吞吐；network-cpu-cost为收发两端CPU秒数之和除以有效载荷GiB。\n\n16/64/256为MiB，RDMA每WR承载该大小，TCP为每个应用层数据块大小，不是线上包或TCP segment大小。depth=16每窗口连续发送16块后确认，不是16条TCP流。两种方式均为一条连接/QP、主机内存。该测试不含GPU staging或vLLM层间调度。\n\n曲线为五次均值±样本标准差，虚线100 Gb/s为链路线速，非有效载荷保证值。单核TCP结果不能视为该链路所有并行配置的极限。\n')
    return summary


def load(section):
    trials=[];trajectories=[]
    for p in sorted((E/section).glob('budget-*/summaries/formal-*.json')):
        v=json.loads(p.read_text());assert v['verification']['passed']
        trials.extend(v['trials']);trajectories.extend(dict(batch=v['group']['batch'],repeat=v['group']['repeat'],budget=v['trials'][0]['budget'],**t) for t in v['trajectories'])
    if not trials and (OUT/section/'plot-data.json').exists():
        published=json.loads((OUT/section/'plot-data.json').read_text())
        trials=published['trials'];trajectories=published.get('trajectories',[])
    return trials,trajectories


def aggregate(trials):
    groups=defaultdict(list)
    for t in trials:groups[t['budget'],t['batch'],t['scenario']].append(t)
    out=[]
    for (budget,b,scenario),rr in sorted(groups.items()):
        assert len(rr)==5
        row=dict(budget=budget,batch=b,scenario=scenario,
            tpot_ms=stats([r['tpot_ms'] for r in rr]),excess_ms=stats([r['excess_ms'] for r in rr]),waves=stats([r['waves'] for r in rr]),
            mean_interferer_ttft_ms=stats([st.mean(r['interferer_ttft_ms']) for r in rr if r['interferer_ttft_ms']]) if any(r['interferer_ttft_ms'] for r in rr) else None,
            interferers=sum(r['interferers'] for r in rr),late_interferers=sum(r['finished_after_background'] for r in rr),
            mean_chunks_per_request=stats([st.mean(len(e['chunks']) for w in r['events'] for e in w['requests']) for r in rr if r['events']]) if any(r['events'] for r in rr) else None,
            windows={})
        for w in ('1','5','16','chunks'):
            values=[r['windows'][w] for r in rr if r['windows'][w]['tpot_ms'] is not None]
            row['windows'][w]={k:stats([v[k] for v in values]) for k in ('tpot_ms','baseline_ms','excess_ms')} if values else {}
        out.append(row)
    return out


def curve(ax,rr,fn,color,label,marker='o'):
    rr=sorted(rr,key=lambda r:r['batch']);xx=[r['batch'] for r in rr]
    yy=[fn(r)['mean'] for r in rr];sd=np.array([fn(r)['sd'] for r in rr]);y=np.array(yy)
    ax.plot(xx,y,color=color,lw=1.9,marker=marker,ms=3,label=label)
    ax.fill_between(xx,y-sd,y+sd,color=color,alpha=.12,lw=0)
    ax.set_xlabel('Background decode batch size');ax.set_xlim(5,255)


def main_plots(*, batches=None, output_directory=None):
    d=OUT/'02-four-prefill-waves';d.mkdir(parents=True,exist_ok=True)
    if output_directory is not None:
        d=Path(output_directory);d.mkdir(parents=True,exist_ok=True)
    trials,traj=load('02-four-prefill-waves');assert len(trials)==375
    if batches is not None:
        selected=set(batches)
        assert len(selected)==len(batches) and selected <= {r['batch'] for r in trials}
        trials=[r for r in trials if r['batch'] in selected]
        traj=[r for r in traj if r['batch'] in selected]
        assert len(trials)==len(selected)*3*5
    groups=aggregate(trials);savejson(d/'plot-data.json',dict(trials=trials,groups=groups,trajectories=traj))
    fig,axes=plt.subplots(1,2,figsize=(11,4.6))
    for scenario in COLORS:
        rr=[r for r in groups if r['scenario']==scenario]
        for ax,key in zip(axes,('tpot_ms','excess_ms')):curve(ax,rr,lambda r:r[key],COLORS[scenario],LABELS[scenario])
    axes[0].set_ylabel('Background TPOT (ms/token)');axes[0].set_title('All 127 output gaps');axes[0].legend(fontsize=8)
    axes[1].set_ylabel('Excess background TPOT (ms/token)');axes[1].set_title('Difference from paired decode-only baseline');axes[1].axhline(0,color='#89949D',lw=.8)
    fig.suptitle('Phase12 · Four concurrent prefills at each Phase10 event',fontsize=15,fontweight='bold')
    finish(fig,d,'background-tpot','RTX 4090 · Qwen2.5-7B BF16 · budget 2048 · 4 independent requests per wave · 5 repeats, mean ± sample SD\nBackground 256 history + 32 new → 128 output; interferer 2K history + 128 new → 1 output. Whole-output mean retains zero-wave repeats.')
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    for ax,w in zip(axes.flat,('1','5','16','chunks')):
        for scenario in ('append_prefill','full_prefill'):
            rr=[r for r in groups if r['scenario']==scenario and r['windows'][w]]
            curve(ax,rr,lambda r:r['windows'][w]['excess_ms'],COLORS[scenario],LABELS[scenario])
        ax.axhline(0,color='#89949D',lw=.8);ax.set_ylabel('Excess background TPOT\n(ms/token; paired baseline)')
        ax.set_title('All prefill chunks' if w=='chunks' else f'First {w} background output gap(s) per wave')
    axes[0,0].legend(fontsize=8);fig.suptitle('Phase12 · Interference event windows',fontsize=15,fontweight='bold')
    finish(fig,d,'event-windows','Anchor: first actual prefill schedule in each four-request wave; match request ID/index and output ordinal to baseline.\nMerge overlapping request-gap samples; only event-bearing repeats contribute. n is stored in plot-data.json; n=1 gives no SD estimate.')
    fig,axes=plt.subplots(1,3,figsize=(14,4.8))
    for scenario in ('append_prefill','full_prefill'):
        rr=[r for r in groups if r['scenario']==scenario and r['mean_interferer_ttft_ms']]
        curve(axes[0],rr,lambda r:r['mean_interferer_ttft_ms'],COLORS[scenario],LABELS[scenario])
        curve(axes[1],rr,lambda r:r['mean_chunks_per_request'],COLORS[scenario],LABELS[scenario])
        axes[2].plot([r['batch'] for r in rr],[100*r['late_interferers']/r['interferers'] for r in rr],color=COLORS[scenario],label=LABELS[scenario])
    axes[0].set_ylabel('Mean interferer TTFT (ms)');axes[0].set_title('Interferer latency');axes[0].legend(fontsize=8)
    axes[1].set_ylabel('Scheduled prefill chunks / request');axes[1].set_title('Actual scheduler chunking')
    axes[2].set_ylabel('Interferers finishing after background (%)');axes[2].set_xlabel('Background decode batch size');axes[2].set_title('Completion overlap');axes[2].set_ylim(-2,102)
    fig.suptitle('Phase12 · Interferer latency and scheduling',fontsize=15,fontweight='bold')
    finish(fig,d,'interferer-latency','TTFT and chunk count: per-trial request mean, then mean ± sample SD across event-bearing repeats.\nFour concurrent arrivals do not guarantee four prefills in the same scheduled batch; all actual chunks and overlap are retained.')
    fig,axes=plt.subplots(2,3,figsize=(14,7),sharex=True)
    for ax,b in zip(axes.flat,(10,50,100,150,200,250)):
        for scenario in COLORS:
            for rep in range(1,6):
                rr=[r for r in traj if r['batch']==b and r['repeat']==rep and r['scenario']==scenario]
                ax.plot([r['output_ordinal'] for r in rr],[r['tpot_ms'] for r in rr],color=COLORS[scenario],alpha=.4,lw=.7,label=LABELS[scenario] if rep==1 else None)
        ax.set_title(f'Batch {b}');ax.set_xlabel('Mean background output ordinal');ax.set_ylabel('Observed output gap (ms)')
    axes[0,0].legend(fontsize=7);fig.suptitle('Phase12 · Background decode trajectories (all five repeats)',fontsize=15,fontweight='bold')
    finish(fig,d,'decode-step-trajectories','Unsmoothed observations. Each point averages the background requests that decode in that scheduled step.\nWhole-output and event-window statistics use per-request gaps; this overview retains partial-batch steps and individual repeat peaks.')
    (d/'README.md').write_text('# Phase12 / 每事件四并发干扰\n\nbackground-tpot：全部127个输出间隔的背景TPOT，以及相对同batch/repeat基线的差值。event-windows：以每波首个干扰实际调度为锚点，逐背景请求取后续1/5/16个输出间隔或全部prefill块影响区间，与基线相同输出序号配对；重叠样本去重。只统计有事件的重复，n保存在数据中。\n\ninterferer-latency：干扰TTFT、实际拆分块数，以及在全部背景结束后才结束的干扰比例。decode-step-trajectories：六个代表batch的全部五次原始逐步曲线，不平滑。\n\n事件规则沿用Phase10密集版：8～104输出区间，每4800背景decode token推进量一波，五次均匀相位，平均B/50波；每波4条独立干扰。B10五次合计一波，B250每次五波。GPU显存比例0.95、budget2048、max_seqs254、FCFS/chunked/eager；已完成干扰缓存优先回收，Full不用的预热副本在冷请求到达时回收。该生命周期是本轮显式适配，不是原生默认LRU。\n\n这是4090/Qwen负载扩展实验；事件次数随batch变化，不能直接视为原论文固定四prefill条件的复现。阴影为五次或有事件重复间样本标准差，不是置信区间。\n')
    if batches is not None:
        with (d/'README.md').open('a') as f:
            f.write('\n## 原版六档配对视图\n\n'
                '仅筛选原版正式实验中batch='+', '.join(map(str,sorted(batches)))+'的数据，每种场景仍保留全部五次重复。'
                '没有重新运行推理、插值或修改任何测量值；窗口定义和均值±样本标准差的统计方式与原版一致。\n\n'
                '与[改进版](../02-four-prefill-waves-improved/README.md)按相同文件名配对：\n\n'
                '| 结果图 | 原版六档 | 改进版 |\n|---|---|---|\n'
                '| 背景全输出TPOT | [图](background-tpot.png) | [图](../02-four-prefill-waves-improved/background-tpot.png) |\n'
                '| 事件窗口 | [图](event-windows.png) | [图](../02-four-prefill-waves-improved/event-windows.png) |\n'
                '| 干扰延迟与拆分 | [图](interferer-latency.png) | [图](../02-four-prefill-waves-improved/interferer-latency.png) |\n'
                '| 五次逐步轨迹 | [图](decode-step-trajectories.png) | [图](../02-four-prefill-waves-improved/decode-step-trajectories.png) |\n\n'
                '原版背景256历史＋32新增→128输出，干扰2048历史＋128新增→1输出；'
                '改进版背景128历史＋32新增→64输出，干扰2048历史＋256新增→1输出。'
                '原版/改进版的触发区间分别为8～104/8～56，每波工作量间隔分别为4800/2400。'
                '配对视图使用相同batch和图表结构，各图纵轴按各自数据取值，不强制统一范围。\n\n'
                '复画：`/workspace/ppd-paper-tools/bin/python scripts/benchmark/phase12_plot.py six`。\n')
    return groups


def budget_plots():
    d=OUT/'03-token-budget';d.mkdir(parents=True,exist_ok=True)
    trials,traj=load('03-token-budget');assert len(trials)==360
    groups=aggregate(trials);savejson(d/'plot-data.json',dict(trials=trials,groups=groups))
    palette={2048:'#436A9E',1024:'#169C88',512:'#E38B33',384:'#996BA7'}
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    for col,scenario in enumerate(('append_prefill','full_prefill')):
        for budget,color in palette.items():
            rr=[r for r in groups if r['scenario']==scenario and r['budget']==budget]
            curve(axes[0,col],rr,lambda r:r['tpot_ms'],color,f'Budget {budget}')
            rr=[r for r in rr if r['windows']['5']]
            curve(axes[1,col],rr,lambda r:r['windows']['5']['excess_ms'],color,f'Budget {budget}')
        axes[0,col].set_title(LABELS[scenario]);axes[0,col].set_ylabel('Background TPOT\n(ms/token; all output gaps)')
        axes[1,col].set_ylabel('First-five excess TPOT\n(ms/token; paired baseline)');axes[1,col].axhline(0,color='#89949D',lw=.8)
    axes[0,0].legend(fontsize=8);fig.suptitle('Phase12 · Token-budget trade-offs',fontsize=15,fontweight='bold')
    finish(fig,d,'token-budget-background','Fresh service; 5 repeats; identical inputs/events. GPU memory fraction: 0.95, except 384 uses 0.96 after invalid cache-eviction pilot.\nBudget also changes initial admission; no guarantee of full/equal participation. Zero-wave repeats remain in whole-output mean.')
    budget_tradeoff_plot(d,groups)
    (d/'README.md').write_text('# Phase12 / token budget补充\n\n2048/1024/512/384分别用新服务运行，背景和干扰输入、四并发事件及相位相同。token-budget-background比较全部输出TPOT与五步窗口配对超额；token-budget-tradeoff在batch250比较背景TPOT、干扰TTFT、拆分块数和延后完成比例。\n\n预算128小于max_num_seqs254，不满足当前vLLM配置约束；384可给250条背景decode之外留下134 tokens/step，但不会保证FCFS对四条prefill均分这134 tokens。延后到背景结束之后的工作没有删除。图中低背景TPOT不自动代表整体吞吐或所有请求时延提升。\n\n容量适配：2048/1024/512服务GPU显存比例0.95；384首次先导出现Append历史淘汰，原始证据保留并排除正式统计，仅384改为0.96后重新先导。各档实际KV池见证据capacity.json。预算也改变背景初始接纳，不能将差异完全归因于干扰拆分，或声称所有条件仅预算不同。\n\ntradeoff左图：颜色表示budget，空心圆表示Append，实心方块表示Full；误差棒单独绘制在节点下方。Append局部放大图保留真实坐标，标出全部四档budget；不移动数据点。\n')
    return groups


def budget_tradeoff_plot(d,groups):
    palette={2048:'#436A9E',1024:'#169C88',512:'#E38B33',384:'#996BA7'}
    fig,axes=plt.subplots(1,3,figsize=(15,5.6))
    zoom=axes[0].inset_axes([.08,.43,.47,.36])
    zoom.set_title('Append detail (same coordinates)',fontsize=8)
    zoom.set_xlim(43.4,46.5);zoom.set_ylim(125,265)
    zoom.set_xticks([44,45,46]);zoom.set_yticks([150,200,250])
    zoom.tick_params(labelsize=7)
    zoom.set_facecolor('#F8FAFC')
    for spine in zoom.spines.values():spine.set_visible(True);spine.set_edgecolor('#AAB4BF')
    offsets={2048:(8,0),1024:(0,-13),512:(7,7),384:(-8,9)}
    def point(ax,r,marker,color):
        x=r['tpot_ms'];y=r['mean_interferer_ttft_ms']
        ax.errorbar(x['mean'],y['mean'],xerr=x['sd'],yerr=y['sd'],fmt='none',
            ecolor=color,elinewidth=1,capsize=2,alpha=.7,zorder=2)
        ax.plot(x['mean'],y['mean'],linestyle='none',marker=marker,markersize=7,
            markerfacecolor='white' if marker=='o' else color,markeredgecolor=color,
            markeredgewidth=1.6,zorder=4)
    for scenario,marker in [('append_prefill','o'),('full_prefill','s')]:
        for budget,color in palette.items():
            r=next(r for r in groups if r['batch']==250 and r['budget']==budget and r['scenario']==scenario)
            point(axes[0],r,marker,color)
            if scenario=='append_prefill':
                point(zoom,r,marker,color)
                zoom.annotate(str(budget),(r['tpot_ms']['mean'],r['mean_interferer_ttft_ms']['mean']),
                    xytext=offsets[budget],textcoords='offset points',fontsize=7,color=color,zorder=5)
            else:
                axes[0].annotate(str(budget),(r['tpot_ms']['mean'],r['mean_interferer_ttft_ms']['mean']),
                    xytext=(7,7) if budget!=1024 else (-27,10),textcoords='offset points',fontsize=8,color=color)
        rr=sorted([r for r in groups if r['batch']==250 and r['scenario']==scenario],key=lambda r:r['budget'])
        xx=[r['budget'] for r in rr]
        axes[1].plot(xx,[r['mean_chunks_per_request']['mean'] for r in rr],marker=marker,label=LABELS[scenario])
        axes[2].plot(xx,[100*r['late_interferers']/r['interferers'] for r in rr],marker=marker,label=LABELS[scenario])
    axes[0].set_xlabel('Whole-output background TPOT (ms/token)');axes[0].set_ylabel('Mean interferer TTFT (ms)');axes[0].set_title('Batch 250: background / interferer trade-off')
    axes[0].set_xlim(42,85);axes[0].set_ylim(0,4700)
    axes[1].set_xlabel('Token budget');axes[1].set_ylabel('Scheduled chunks / interferer');axes[1].set_title('Prefill splitting');axes[1].legend(fontsize=8)
    axes[2].set_xlabel('Token budget');axes[2].set_ylabel('Interferers finishing after background (%)');axes[2].set_title('Delayed interference');axes[2].set_ylim(-2,102)
    for ax in axes[1:]:ax.set_xticks([384,512,1024,2048]);ax.tick_params(axis='x',labelrotation=35)
    handles=[Line2D([],[],color=color,lw=3,label=f'Budget {budget}') for budget,color in palette.items()]
    handles.extend([Line2D([],[],linestyle='none',marker='o',markersize=7,markerfacecolor='white',
        markeredgecolor='#354454',markeredgewidth=1.6,label='Append (open circle)'),
        Line2D([],[],linestyle='none',marker='s',markersize=7,color='#354454',label='Full (filled square)')])
    fig.suptitle('Phase12 · Smaller chunks must also be assessed for queueing',fontsize=15,fontweight='bold',y=.98)
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.92),ncol=6,fontsize=9,
        title='Left panel: budget colors and scenario shapes',title_fontsize=9)
    fig.text(.01,.015,'Points: 5-repeat means; bars: sample SD. Left inset enlarges Append without shifting any observations.\n'
        'Lower background TPOT alone is not an overall improvement: small budgets can defer interference beyond background completion.\n'
        'max_num_seqs=254 excludes budget128 here; 384 uses GPU memory fraction 0.96 (others 0.95). All requested waves are preserved.',
        ha='left',va='bottom',fontsize=8,color='#55616C')
    fig.tight_layout(rect=(0,.11,1,.88))
    for ext in ('png','svg','pdf'):
        path=d/('token-budget-tradeoff.'+ext)
        fig.savefig(path,bbox_inches='tight')
        if ext=='svg':path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['network','main','all','six']);a=p.parse_args()
    if a.mode in ('network','all'):network()
    if a.mode in ('main','all'):main_plots()
    if a.mode=='six':main_plots(batches=[10,50,100,150,200,250],output_directory=OUT/'02-four-prefill-waves-six-batches')
    if a.mode=='all':budget_plots()
