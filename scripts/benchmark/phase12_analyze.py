"""Audit raw Phase12 evidence and derive output/step/prefill-window metrics."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics as st

from phase12_interference import construct, triggers


def rows(p):
    return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]


def read(p):return json.loads(p.read_text())
def require(value,message):
    if not value:raise ValueError(message)


def analyze(folder):
    run=folder/'run'; meta=read(run/'run.json')
    trials=rows(run/'trials.jsonl'); requests=rows(run/'requests.jsonl')
    require(len(trials)==len(meta['schedule'])==3,'Three paired scenarios required')
    require(all(all(t['checks'].values()) for t in trials),'Client checks failed')
    pool=read(run/'token-pool.json');requestmap={r['request_id']:r for r in requests}
    require(len(requestmap)==len(requests),'Duplicate request ID')
    bytrial=defaultdict(list); ts={}; singles={}; ids={}; input_hashes={}
    for r in requests:
        require(r['success'],r['request_id']+': request failed')
        bytrial[r['trial']].append(r)
    for t in trials:
        tid=t['trial'];b=t['batch_size'];rep=t['repeat']
        bg,intf=construct(pool,b,rep,meta['seed'])
        goals=triggers(b,t['regime'],rep,meta['seed'])
        expected_intf=4*len(goals)
        for role,count in [('warmup',b+len(intf)),('decode',b),('interferer',expected_intf)]:
            require(sum(r['role']==role for r in bytrial[tid])==count,tid+': role count '+role)
        for r in bytrial[tid]:
            i=int(r['request_id'].rsplit('_',1)[1]);role=r['role']
            prompt=(bg[i][:256] if i<b else intf[i-b][:2048]) if role=='warmup' else bg[i] if role=='decode' else intf[i]
            stem=run/r['raw_stem'];payload=read(Path(str(stem)+'.request.json'))
            require(payload['prompt']==prompt,'Input reconstruction mismatch')
            digest=hashlib.sha256(json.dumps(prompt).encode()).hexdigest()
            key=(role,i)
            require(key not in input_hashes or input_hashes[key]==digest,'Inputs differ across paired scenarios')
            input_hashes[key]=digest
            salt=f'{tid}/history/{i if role!="interferer" else b+i}'
            if role=='interferer' and t['scenario']=='full_prefill':salt=f'{tid}/cold/{i}'
            require(payload['cache_salt']==salt,'Wrong cache identity')
            cached=256 if role=='decode' else 2048 if role=='interferer' and t['scenario']=='append_prefill' else 0
            output=128 if role=='decode' else 1
            require(r['prompt_tokens']==len(prompt) and r['completion_tokens']==output and r['cached_tokens']==cached,'Token/cache mismatch')
            require(payload['max_tokens']==output and payload['temperature']==0 and payload['ignore_eos'],'Generation controls changed')
            require(Path(str(stem)+'.sse').stat().st_size>0,'Missing raw SSE')
            response=read(Path(str(stem)+'.response.json'))
            require(response['success'] and response['request_id']==r['request_id'],'Raw response mismatch')
            stamps=[];single=[];tokens=[]
            for ev in read(Path(str(stem)+'.events.json')):
                if not isinstance(ev['data'],dict):continue
                for c in ev['data'].get('choices',[]):
                    values=c.get('token_ids') or []
                    stamps.extend([ev['perf_ns']]*len(values));single.extend([len(values)==1]*len(values));tokens.extend(values)
            require(len(stamps)==output,'Incomplete SSE token IDs')
            ids[tid,role,i]=tokens
            if role=='decode':
                require(abs((stamps[-1]-stamps[0])/1e6/127-r['token_tpot_ms'])<1e-7,'TPOT recomputation mismatch')
                ts[tid,i]=stamps;singles[tid,i]=single
    observed=set();steps=defaultdict(list);chunks=defaultdict(list);recycles=[];observer=[]
    max_tokens=max_seqs=max_active_blocks=max_cached_hashes=0
    for s in rows(folder/'scheduler-trace.jsonl'):
        if s.get('kind')=='cache_recycle':recycles.append(s);continue
        require(0<=s['kv_active_blocks_excluding_null']<s['kv_total_blocks'],'Invalid active KV allocation')
        max_active_blocks=max(max_active_blocks,s['kv_active_blocks_excluding_null'])
        max_cached_hashes=max(max_cached_hashes,s['kv_cached_hashes_active_and_idle'])
        require(not s['preempted_ids'],'Preemption detected')
        tokens=sum(r['scheduled_tokens'] for r in s['requests'])
        require(tokens<=meta['token_budget'] and len(s['requests'])<=254,'Scheduler limits exceeded')
        max_tokens=max(tokens,max_tokens);max_seqs=max(max_seqs,len(s['requests']))
        observer.append(s['observer_us']);grouped=defaultdict(list)
        for r in s['requests']:
            require(not r['preemptions'],'Request preempted')
            rid=r['id'].removeprefix('cmpl-')
            if rid.endswith('-0'):rid=rid[:-2]
            if rid not in requestmap:continue
            observed.add(rid);a=requestmap[rid];grouped[a['trial']].append((a,r))
        for tid,items in grouped.items():
            positions={int(a['request_id'].rsplit('_',1)[1]):r['output_tokens_before'] for a,r in items
                if a['role']=='decode' and r['computed_before']>=r['prompt_tokens'] and r['scheduled_tokens']==1}
            prefills=[(a,r) for a,r in items if a['role']=='interferer' and r['computed_before']<r['prompt_tokens']]
            if positions:steps[tid].append(dict(step=s['step'],model_ms=s['model_wall_ms'],positions=positions,
                prefill_tokens=sum(r['scheduled_tokens'] for a,r in prefills)))
            for a,r in prefills:
                chunks[tid,a['event_index']].append(dict(step=s['step'],tokens=r['scheduled_tokens'],computed_before=r['computed_before'],
                    model_ms=s['model_wall_ms'],background_count=len(positions),
                    queue_ms=(s['schedule_wall_ns']/1e9-r['arrival_wall_s'])*1000))
    require(observed==set(requestmap),'Missing requests in scheduler trace')
    baseline=next(t for t in trials if t['scenario']=='decode_only');baseid=baseline['trial']
    summaries=[];trajectories=[]
    for t in trials:
        tid=t['trial'];b=t['batch_size'];rr=bytrial[tid]
        perrequest={i:[] for i in range(b)}
        for s in steps[tid]:
            for i,k in s['positions'].items():perrequest[i].append((s['step'],k,s['model_ms']))
        for i,ss in perrequest.items():require([k for step,k,m in ss]==list(range(1,128)),tid+': decode work differs')
        measured=[r for r in rr if r['role']=='decode'];ints=[r for r in rr if r['role']=='interferer']
        mean=st.mean(r['token_tpot_ms'] for r in measured)
        require(abs(mean-t['decode_avg_tpot_ms'])<1e-7,'Trial mean differs')
        eventdata=[];unions={str(w):set() for w in (1,5,16,'chunks')}
        for injection in t['injections']:
            wave=injection['event_index'];events=[]
            for member in range(4):
                index=4*wave+member;cc=chunks[tid,index]
                expected=128 if t['scenario']=='append_prefill' else 2176
                computed=2048 if t['scenario']=='append_prefill' else 0
                require(cc and sum(c['tokens'] for c in cc)==expected,'Interferer computed-token sum differs')
                for c in cc:
                    require(c['computed_before']==computed,'Non-contiguous prefill chunks');computed+=c['tokens']
                events.append(dict(index=index,chunks=cc))
            first=min(e['chunks'][0]['step'] for e in events);last=max(e['chunks'][-1]['step'] for e in events)
            for i,ss in perrequest.items():
                after=[(step,k) for step,k,m in ss if step>=first]
                for width in (1,5,16):unions[str(width)].update((i,k) for step,k in after[:width])
                unions['chunks'].update((i,k) for step,k in after if step<=last)
                if after and not any(step==last for step,k in after):
                    # If a prefill-only step stalls decode, its effect appears
                    # in the first subsequent output gap.
                    nextgap=next(((i,k) for step,k in after if step>last),None)
                    if nextgap:unions['chunks'].add(nextgap)
            participation=[c['background_count'] for e in events for c in e['chunks']]
            eventdata.append(dict(wave=wave,trigger=injection['trigger_tokens'],first_step=first,last_step=last,requests=events,
                min_backgrounds_in_prefill_step=min(participation),max_backgrounds_in_prefill_step=max(participation),
                requests_still_decoding_at_first_chunk=sum(any(step>=first for step,k,m in ss) for ss in perrequest.values())))
        windows={}
        for width,pairs in unions.items():
            valid=[(i,k) for i,k in sorted(pairs) if singles[tid,i][k] and singles[tid,i][k-1] and singles[baseid,i][k] and singles[baseid,i][k-1]]
            gaps=[(ts[tid,i][k]-ts[tid,i][k-1])/1e6 for i,k in valid]
            bases=[(ts[baseid,i][k]-ts[baseid,i][k-1])/1e6 for i,k in valid]
            windows[width]=dict(unique_request_gaps=len(pairs),valid_request_gaps=len(valid),excluded_bundled=len(pairs)-len(valid),
                tpot_ms=st.mean(gaps) if gaps else None,baseline_ms=st.mean(bases) if bases else None,
                excess_ms=st.mean(gaps)-st.mean(bases) if gaps else None)
        for s in steps[tid]:
            values=[(ts[tid,i][k]-ts[tid,i][k-1])/1e6 for i,k in s['positions'].items()]
            trajectories.append(dict(trial=tid,scenario=t['scenario'],step=s['step'],
                output_ordinal=st.mean(s['positions'].values()),background_count=len(values),tpot_ms=st.mean(values),
                model_ms=s['model_ms'],prefill_tokens=s['prefill_tokens']))
        summaries.append(dict(batch=b,repeat=t['repeat'],scenario=t['scenario'],budget=meta['token_budget'],
            tpot_ms=mean,baseline_ms=baseline['decode_avg_tpot_ms'],excess_ms=mean-baseline['decode_avg_tpot_ms'],
            waves=len(t['injections']),interferers=len(ints),background_schedule_steps=len(steps[tid]),
            interferer_ttft_ms=[r['ttft_ms'] for r in ints],finished_after_background=t['interferers_finished_after_background'],
            output_equal_to_baseline=all(ids[tid,'decode',i]==ids[baseid,'decode',i] for i in range(b)),
            windows=windows,events=eventdata))
    result=dict(verification=dict(passed=True,trials=3,requests=len(requests),max_scheduled_tokens=max_tokens,max_scheduled_seqs=max_seqs,
        preemptions=0,max_active_kv_token_slots=max_active_blocks*16,max_cached_hashes=max_cached_hashes,
        cache_recycle_operations=len(recycles),cache_recycle_total_us=sum(r['elapsed_us'] for r in recycles),
        observer_mean_us=st.mean(observer),observer_max_us=max(observer)),
        trials=summaries,trajectories=trajectories,cache_recycling=recycles)
    (folder/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path)
    a=p.parse_args();print(json.dumps(analyze(a.folder)['verification']))
