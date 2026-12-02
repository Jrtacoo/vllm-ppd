#!/usr/bin/env python3
"""Run all three authorized Phase12 experiments sequentially, without pauses."""
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shlex
import shutil
import subprocess
import time
import urllib.request

import phase12_operate as op
from phase10_dense_run import archive_group, copy_remote
from phase12_interference import triggers

ROOT=Path(__file__).resolve().parents[2]
E=ROOT/'artifacts/phase12-evidence'
CLIENT_PY='/workspace/ppd-validation-env/bin/python'
PLOT_PY='/workspace/ppd-paper-tools/bin/python'
SOURCE_NAMES=['phase12_run.py','phase12_operate.py','phase12_interference.py','phase12_scheduler.py',
    'phase12_validate.py','phase12_analyze.py','phase12_plot.py','phase10_dense_scheduler.py','figure2_interference.py',
    'phase12_network.py','phase12_net.c','phase12_publish.py',
    'phase10_dense_run.py','phase10_dense_operate.py','phase10_dense_interference.py']


def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n');tmp.replace(p)


def command(args,log):
    with log.open('x') as f:p=subprocess.run(args,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    if p.returncode:raise RuntimeError(f'Command rc={p.returncode}: see {log}')


def export(node,tag,dest,allow_empty=False):
    token=str(time.time_ns());op.signal(node,tag,'export-request',token)
    remote=op.paths(node,tag)[2]/'runtime'
    for _ in range(60):
        data=json.loads(op.host(node,f"from pathlib import Path;import json;p=Path({str(remote/'exports'/(token+'.json'))!r});e=Path({str(remote/'export-error.json')!r});print(json.dumps(dict(receipt=json.loads(p.read_text()) if p.exists() else None,error=json.loads(e.read_text()) if e.exists() else None)))"))
        if data['error'] and data['error']['token']==token:raise RuntimeError(str(data['error']))
        if data['receipt']:
            if not allow_empty and not data['receipt']['records']:raise RuntimeError('Empty scheduler export')
            op.fetch(node,tag,dest,token);(dest/'runtime-export.tar.gz').unlink();return
        time.sleep(.5)
    raise RuntimeError('Scheduler export timed out')


def wait_ready(server,node,tag,d,minimum_capacity=122000):
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    ready=False
    for _ in range(240):
        try:
            with opener.open(server+'/health',timeout=2) as r:ready=r.status==200
        except Exception:pass
        if ready:break
        time.sleep(2)
    state=op.state(node,tag);save(d/'ready-state.json',state)
    logs=state['logs']['out']+'\n'+state['logs']['err'];(d/'ready-server.log').write_text(logs)
    if not ready:raise RuntimeError('Readiness timeout')
    tokens=re.findall(r'GPU KV cache size: ([\d,]+) tokens',logs)
    if not tokens:raise RuntimeError('Actual KV pool absent from startup log')
    capacity=int(tokens[-1].replace(',',''))
    save(d/'capacity.json',dict(actual_tokens=capacity,minimum_for_first_b250_wave=minimum_capacity,
        policy='Selective idle-only prefix recycling; each request cache hit and no preemption audited'))
    if capacity<minimum_capacity:raise RuntimeError('Actual KV pool below required bound; no workload reduction')


def run_inference(section,budget,batches,*,tag_suffix='',source_dir=None,
                  gpu_memory_utilization=0.95,minimum_capacity=122000):
    node='dcn9';d=E/section/f'budget-{budget}';d.mkdir(parents=True,exist_ok=False)
    tag=f'{section}-b{budget}{tag_suffix}'
    source_dir=Path(source_dir) if source_dir is not None else E/'source-code'
    ip,name,remote=op.paths(node,tag);server=f'http://{ip}:8300'
    (d/'stage.log').write_text(op.stage(node,tag,source_dir))
    if section.startswith('02'):
        # Exercise the real class/free-list API in the unchanged runtime image.
        test=['docker','run','--rm','--network','none','--mount',f'type=bind,source={remote}/source-code,target=/opt/figure2-tools,readonly',
            '--env','PYTHONPATH=/opt/figure2-tools:/opt/ppd:/opt/ppd/vllm-source','--entrypoint','python',op.IMAGE,'/opt/figure2-tools/phase12_validate.py']
        out=op.host(node,f"import subprocess;p=subprocess.run({test!r},capture_output=True,text=True);print(p.stdout+p.stderr);assert p.returncode==0")
        (d/'cache-lifecycle-validation.log').write_text(out)
    save(d/'container-command.json',op.launch(node,tag,budget,gpu_memory_utilization))
    schedule=[]
    event_repeat=next(r for r in range(1,6) if triggers(10,'scaled',r))
    zero_repeat=next(r for r in range(1,6) if not triggers(10,'scaled',r))
    pilot=[dict(kind='pilot',batch=250,repeat=2),dict(kind='pilot',batch=10,repeat=event_repeat),dict(kind='pilot',batch=10,repeat=zero_repeat)]
    schedule.extend(pilot)
    for repeat in range(1,6):
        order=list(batches);random.Random(f'phase12/batch-order/42/{repeat}').shuffle(order)
        schedule.extend(dict(kind='formal',batch=b,repeat=repeat) for b in order)
    save(d/'schedule.json',schedule)
    completed=[];started=time.monotonic()
    for sub in ('scratch','archives','archive-manifests','summaries'):(d/sub).mkdir()
    failure=None
    try:
        wait_ready(server,node,tag,d,minimum_capacity)
        for seq,item in enumerate(schedule):
            b=item['batch'];r=item['repeat'];kind=item['kind'];gid=f'{kind}-b{b:03d}-r{r}'
            save(E/'status.json',dict(state='running',section=section,budget=budget,current=gid,
                completed_groups=len(completed),total_groups=len(schedule),wall_ns=time.time_ns()))
            work=d/'scratch'/gid;work.mkdir()
            cmd=[CLIENT_PY,str(source_dir/'phase12_interference.py'),'--server',server,'--output',str(work/'run'),
                '--namespace',f'p12-bud{budget}-{kind}','--repeats','1','--repeat-start',str(r),'--batches',str(b),'--budget',str(budget),'--pilot']
            save(work/'client-command.json',cmd)
            print('START',section,budget,seq+1,len(schedule),gid,flush=True)
            error=None
            try:command(cmd,work/'client.log')
            except Exception as exc:error=exc
            export(node,tag,work)
            if error:raise error
            command([CLIENT_PY,str(source_dir/'phase12_analyze.py'),str(work)],work/'audit.log')
            summary=json.loads((work/'summary.json').read_text());summary['group']=item
            save(d/'summaries'/(gid+'.json'),summary)
            archive=d/'archives'/(gid+'.tar.gz');manifest=archive_group(work,archive)
            save(d/'archive-manifests'/(gid+'.json'),manifest)
            # A verified archive is copied before its duplicate scratch is removed.
            for q in [archive,d/'summaries'/(gid+'.json'),d/'archive-manifests'/(gid+'.json')]:
                copy_remote(node,q,q.relative_to(E),E)
            shutil.rmtree(work)
            completed.append(dict(**item,verification=summary['verification'],archive_sha256=manifest['archive_sha256']))
            save(d/'completed-groups.json',completed)
            save(d/'status.json',dict(state='running',completed_groups=len(completed),total_groups=len(schedule),
                formal_trials=3*sum(x['kind']=='formal' for x in completed),elapsed_seconds=time.monotonic()-started,
                estimated_remaining_seconds=(time.monotonic()-started)/len(completed)*(len(schedule)-len(completed)),wall_ns=time.time_ns()))
            print('PASS',section,budget,gid,summary['verification'],flush=True)
            if seq==len(pilot)-1:save(d/'pilot-verification.json',dict(passed=True,groups=completed.copy()))
        save(d/'verification.json',dict(passed=True,pilot_trials=9,formal_trials=15*len(batches),
            completed_groups=len(completed),batches=batches,repeats=5))
        save(d/'status.json',dict(state='complete',formal_trials=15*len(batches),wall_ns=time.time_ns()))
    except BaseException as exc:
        failure=exc;save(d/'failure.json',dict(error=repr(exc),wall_ns=time.time_ns()))
        save(d/'status.json',dict(state='failed',completed_groups=len(completed),error=repr(exc),wall_ns=time.time_ns()))
        raise
    finally:
        try:
            final=d/'final-runtime';final.mkdir(exist_ok=True)
            try:export(node,tag,final,allow_empty=True)
            except Exception as exc:save(final/'export-failure.json',dict(error=repr(exc)))
            save(d/'before-cleanup-state.json',op.state(node,tag))
        finally:
            (d/'cleanup.log').write_text(op.cleanup(node,tag))
    return d


def main():
    if (E/'runner-start.json').exists():raise RuntimeError('Existing run retained; no automatic request retries')
    save(E/'runner-start.json',dict(pid=os.getpid(),wall_ns=time.time_ns(),node='dcn9',order=['network','four-prefill-waves','token-budget']))
    try:
        save(E/'status.json',dict(state='waiting-network',wall_ns=time.time_ns()))
        while True:
            path=E/'01-network/status.json'
            try:data=json.loads(path.read_text()) if path.exists() else {}
            except json.JSONDecodeError:
                time.sleep(.2);continue
            if data.get('state')=='complete':break
            if data.get('state')=='failed':raise RuntimeError('Network experiment failed; later experiments not started')
            time.sleep(5)
        verification=json.loads((E/'01-network/verification.json').read_text())
        assert verification['passed'] and verification['formal']==120
        for name in SOURCE_NAMES:
            src=ROOT/'scripts/benchmark'/name;target=E/'source-code'/name
            if target.exists():assert target.read_bytes()==src.read_bytes(),'Frozen source differs'
            else:shutil.copy2(src,target)
        save(E/'source-sha256.json',{n:hashlib.sha256((E/'source-code'/n).read_bytes()).hexdigest() for n in SOURCE_NAMES})
        command([PLOT_PY,str(E/'source-code/phase12_plot.py'),'network'],E/'01-network/plot.log')
        main_dir=run_inference('02-four-prefill-waves',2048,list(range(10,251,10)))
        command([PLOT_PY,str(E/'source-code/phase12_plot.py'),'main'],main_dir.parent/'plot.log')
        for budget in (2048,1024,512,384):run_inference('03-token-budget',budget,[10,50,100,150,200,250])
        command([PLOT_PY,str(E/'source-code/phase12_plot.py'),'all'],E/'analysis.log')
        save(E/'verification.json',dict(passed=True,network_formal_cases=120,main_formal_trials=375,
            supplement_formal_trials=360,all_failures_preserved=True,wall_ns=time.time_ns()))
        save(E/'inventory-after.json',op.inventory())
        # Sync all evidence, sources, and published artifacts without overwrites.
        entries=[]
        for q in sorted(E.rglob('*')):
            if not q.is_file() or q.name=='phase12-net' or '/scratch/' in str(q) or q.name in ('controller.log','status.json','sync-verification.json'):continue
            entries.append(copy_remote('dcn9',q,q.relative_to(E),E))
        save(E/'sync-verification.json',dict(passed=True,files=entries))
        command([CLIENT_PY,str(ROOT/'scripts/benchmark/phase12_publish.py')],E/'publish.log')
        save(E/'status.json',dict(state='complete',wall_ns=time.time_ns()))
        print('PHASE12 COMPLETE',flush=True)
    except BaseException as exc:
        save(E/'failure.json',dict(error=repr(exc),wall_ns=time.time_ns()))
        save(E/'status.json',dict(state='failed',error=repr(exc),wall_ns=time.time_ns()))
        raise


if __name__=='__main__':main()
