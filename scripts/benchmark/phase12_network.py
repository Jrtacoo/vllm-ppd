#!/usr/bin/env python3
"""Sequential, bounded Phase12 network experiments, preserving all failures."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import shlex
import subprocess
import time

import phase10_dense_operate as ops

ROOT=Path('/workspace/vllm-ppd')
E=ROOT/'artifacts/phase12-evidence/01-network'
REMOTE=ops.HOST/'artifacts/phase12-evidence/01-network'
IP={'dcn9':'192.168.1.9','dcn10':'192.168.1.11'}

def save(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
def host(node,code):return ops.host(node,code)

def prepare():
    source=ROOT/'scripts/benchmark/phase12_net.c'
    frozen=E.parent/'source-code'/source.name
    if frozen.exists():assert frozen.read_bytes()==source.read_bytes()
    else:frozen.write_bytes(source.read_bytes())
    blob=base64.b64encode(source.read_bytes()).decode()
    for node in IP:
        result=host(node,f'''import base64,pathlib,subprocess,json,os
p=pathlib.Path({str(REMOTE)!r});p.mkdir(parents=True,exist_ok=True)
data=base64.b64decode({blob!r});src=p/'phase12_net.c'
assert not src.exists() or src.read_bytes()==data
src.write_bytes(data)
compile=subprocess.run(['gcc','-O2','-Wall','-Wextra',str(src),'-libverbs','-o',str(p/'phase12-net')],capture_output=True,text=True)
assert compile.returncode==0,compile.stderr
def run(a):
 r=subprocess.run(a,capture_output=True,text=True,timeout=30);return dict(rc=r.returncode,out=r.stdout,err=r.stderr)
facts=dict(compile=compile.stderr,cpu_affinity=sorted(os.sched_getaffinity(0)),memlock=run(['bash','-c','ulimit -l']),
 route=run(['ip','route','get',{IP['dcn10' if node=='dcn9' else 'dcn9']!r}]),
 link=run(['ethtool','ens7f0np0']),rdma=run(['ibv_devinfo','-d','rocep202s0f0','-i','1']),
 mtu=pathlib.Path('/sys/class/net/ens7f0np0/mtu').read_text(),
 local_cpus=pathlib.Path('/sys/class/net/ens7f0np0/device/local_cpulist').read_text(),
 gids=run(['show_gids']))
print(json.dumps(facts))''')
        save(E/(node+'-preflight.json'),json.loads(result))

def counters(node):
    return json.loads(host(node,'''import pathlib,json,subprocess,time
p=pathlib.Path('/sys/class/net/ens7f0np0/statistics');q=pathlib.Path('/sys/class/infiniband/rocep202s0f0/ports/1/counters')
def reads(d):
 out={}
 for f in d.iterdir():
  try:out[f.name]=int(f.read_text())
  except (OSError,ValueError):pass
 return out
print(json.dumps(dict(wall_ns=time.time_ns(),net=reads(p),rdma=reads(q))))'''))

def pull(node,name,dest):
    command='cat '+shlex.quote(str(REMOTE/name))
    p=subprocess.run([ops.PY,ops.HOST_EXEC,node,command],capture_output=True)
    if p.returncode:raise RuntimeError(p.stderr.decode())
    dest.write_bytes(p.stdout)
    return p.stdout.decode()

def case(label,protocol,size,depth,source,target,warm,seconds):
    d=E/label;d.mkdir(exist_ok=False)
    save(d/'before-counters.json',{n:counters(n) for n in IP})
    cpu={n:json.loads((E/(n+'-preflight.json')).read_text())['cpu_affinity'][0] for n in IP}
    common=[protocol,IP[target],'19123',str(size),str(depth),str(warm),str(seconds)]
    # Only the benchmark child gets unlimited memlock, never a host-wide change.
    commands={n:['sudo','-n','prlimit','--memlock=unlimited:unlimited','--','taskset','-c',str(cpu[n]),str(REMOTE/'phase12-net'),'client' if n==source else 'server',*common] for n in IP}
    save(d/'commands.json',dict(source=source,target=target,commands=commands,bytes=size,depth=depth,warm=warm,seconds=seconds))
    remote_names={n:label+'-'+n+'.log' for n in IP}
    def start(n,wait):
        return host(n,f'''import pathlib,subprocess,json
p=pathlib.Path({str(REMOTE/remote_names[n])!r})
with p.open('x') as f:
 child=subprocess.Popen({['timeout','100s',*commands[n]]!r},stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
 {'rc=child.wait();print(json.dumps(dict(pid=child.pid,rc=rc)))' if wait else 'print(json.dumps(dict(pid=child.pid)))'}''')
    receiver=json.loads(start(target,False));save(d/'receiver-process.json',receiver)
    deadline=time.monotonic()+15
    while True:
        ready=host(target,f'''import pathlib
p=pathlib.Path({str(REMOTE/remote_names[target])!r});print('READY' if p.exists() and 'LISTENING' in p.read_text() else 'WAIT')''').strip()
        if ready=='READY':break
        if time.monotonic()>deadline:raise RuntimeError('Receiver not ready: '+label)
        time.sleep(.2)
    client=json.loads(start(source,True));save(d/'sender-process.json',client)
    # Receiver verifies up to 4 GiB after timing; wait for its flushed result.
    deadline=time.monotonic()+90
    while client['rc']==0:
        ready=host(target,f"from pathlib import Path;p=Path({str(REMOTE/remote_names[target])!r});print('DONE' if 'RESULT ' in p.read_text() else 'WAIT')").strip()
        if ready=='DONE' or time.monotonic()>deadline:break
        time.sleep(.25)
    logs={n:pull(n,remote_names[n],d/(n+'.log')) for n in IP}
    save(d/'after-counters.json',{n:counters(n) for n in IP})
    parsed={n:[json.loads(x[7:]) for x in logs[n].splitlines() if x.startswith('RESULT ')] for n in IP}
    assert client['rc']==0 and all(len(v)==1 for v in parsed.values()),(label,client,logs)
    tx=parsed[source][0];rx=parsed[target][0]
    assert tx['validated'] and rx['validated'] and tx['windows']==rx['windows']
    assert tx['bytes']==rx['bytes']==size and tx['depth']==rx['depth']==depth
    assert tx['seconds']>=seconds and tx['payload_bytes']==tx['windows']*size*depth
    before=json.loads((d/'before-counters.json').read_text());after=json.loads((d/'after-counters.json').read_text())
    error_names=('port_rcv_errors','port_xmit_discards','local_link_integrity_errors','excessive_buffer_overrun_errors')
    assert all(after[n]['rdma'].get(k,0)==before[n]['rdma'].get(k,0) for n in IP for k in error_names),'RDMA counter error'
    result=dict(label=label,protocol=protocol,bytes=size,depth=depth,source=source,target=target,sender=tx,receiver=rx,passed=True)
    save(d/'result.json',result)
    print(json.dumps({k:result[k] for k in ['label','protocol','bytes','depth','source']}|dict(goodput_gbps=tx['goodput_gbps'])),flush=True)
    return result

def run():
    assert not (E/'status.json').exists(),'Existing attempt retained; explicit resume needed'
    save(E/'status.json',dict(state='preparing',wall_ns=time.time_ns()))
    try:
        prepare()
        for protocol in ['tcp','rdma']:
            for source,target in [('dcn9','dcn10'),('dcn10','dcn9')]:
                case(f'pilot-{protocol}-{source}',protocol,256*2**20,16,source,target,1,2)
        save(E/'pilot-verification.json',dict(passed=True,cases=4))
        tasks=[]
        for repeat in range(1,6):
            block=[(p,s,d,a,b,repeat) for p in ['tcp','rdma'] for s in [16*2**20,64*2**20,256*2**20] for d in [1,16] for a,b in [('dcn9','dcn10'),('dcn10','dcn9')]]
            random.Random(f'phase12-net/42/{repeat}').shuffle(block);tasks+=block
        save(E/'schedule.json',tasks)
        results=[]
        for p,s,d,a,b,r in tasks:
            label=f'formal-{p}-{s//2**20}MiB-q{d}-{a}-r{r}'
            save(E/'status.json',dict(state='running',completed=len(results),total=len(tasks),current=label,wall_ns=time.time_ns()))
            results.append(case(label,p,s,d,a,b,2,20))
            save(E/'results.json',results)
        save(E/'verification.json',dict(passed=True,formal=len(results),pilot=4,source_sha256=hashlib.sha256((E.parent/'source-code/phase12_net.c').read_bytes()).hexdigest()))
        save(E/'status.json',dict(state='complete',completed=120,wall_ns=time.time_ns()))
    except BaseException as ex:
        save(E/'failure.json',dict(type=type(ex).__name__,error=str(ex),wall_ns=time.time_ns()))
        save(E/'status.json',dict(state='failed',wall_ns=time.time_ns()))
        raise

if __name__=='__main__':
    argparse.ArgumentParser(description=__doc__).parse_args();run()
