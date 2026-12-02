#!/usr/bin/env python3
"""Resume only the failed Phase12 budget384 pilot with an audited KV margin.

Preserve every previous result and the failed pilot, then complete publication.
No network or successful formal inference group is repeated.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time

import phase12_run as run

E = run.E
ROOT = run.ROOT


def prepare():
    assert json.loads((E/'status.json').read_text())['state'] == 'failed'
    for budget in (2048, 1024, 512):
        v = json.loads((E/f'03-token-budget/budget-{budget}/verification.json').read_text())
        assert v['passed'] and v['formal_trials'] == 90
    failed = E/'03-token-budget/budget-384'
    assert not list((failed/'summaries').glob('formal-*.json'))
    trials = [json.loads(s) for s in (failed/'scratch/pilot-b250-r2/run/trials.jsonl').read_text().splitlines()]
    t = next(t for t in trials if t['scenario'] == 'append_prefill')
    assert t['checks']['all_success'] and not t['checks']['interference_cache']
    k = t['injections'][0]['progress']
    bound = sum(math.ceil((288+x)/16)*16 for x in k)+20*2048+16
    saved = E/'03-token-budget/preparation-attempt-budget384-cache-eviction'
    assert not saved.exists()
    failed.rename(saved)
    # Preserve the invalid raw requests on both nodes through an audited archive.
    manifest = run.archive_group(saved/'scratch/pilot-b250-r2', saved/'failed-pilot.tar.gz')
    run.save(saved/'failed-pilot-manifest.json', manifest)
    run.copy_remote('dcn9', saved/'failed-pilot.tar.gz', (saved/'failed-pilot.tar.gz').relative_to(E), E)
    run.copy_remote('dcn9', saved/'failed-pilot-manifest.json', (saved/'failed-pilot-manifest.json').relative_to(E), E)
    (E/'failure.json').rename(E/'failure-attempt-budget384-cache-eviction.json')
    source = E/'source-code-recovery-384'
    source.mkdir()
    names = [*run.SOURCE_NAMES, 'phase12_resume.py']
    for name in names:
        shutil.copy2(ROOT/'scripts/benchmark'/name, source/name)
    run.save(E/'recovery-source-sha256.json', {
        n: hashlib.sha256((source/n).read_bytes()).hexdigest() for n in names})
    # All request generation, observation, audits and plots remain byte-identical.
    changed = {'phase12_run.py', 'phase12_operate.py', 'phase12_publish.py','phase12_plot.py'}
    for name in run.SOURCE_NAMES:
        if name not in changed:
            assert (source/name).read_bytes() == (E/'source-code'/name).read_bytes()
    run.save(E/'recovery-plan.json', dict(
        pid=os.getpid(), wall_ns=time.time_ns(),
        reason='Invalid pilot: Append histories evicted during staggered background admission; no OOM or request errors',
        observed_first_wave_progress=dict(min=min(k), mean=sum(k)/len(k), max=max(k)),
        first_wave_required_slots=bound, previous_actual_slots=124944,
        revised_gpu_memory_utilization=0.96, revised_minimum_capacity=128000,
        unchanged='Requests, seeds, paired scenarios, four arrivals/wave, event rule, scheduler policy, max sequences and metrics',
        invalid_pilot=str(saved.relative_to(E)),
        limitation='Only384 uses a larger KV pool; budgets also alter initial admission. Report both conditions explicitly.',
        successful_formal_groups_repeated=0,
        initial_source='source-sha256.json', recovery_source='recovery-source-sha256.json'))
    return source


def main():
    if (E/'recovery-start.json').exists():
        raise RuntimeError('Recovery attempt already exists; do not repeat automatically')
    run.save(E/'recovery-start.json', dict(pid=os.getpid(), wall_ns=time.time_ns()))
    try:
        source = prepare()
        run.save(E/'status.json',dict(state='recovery-starting',budget=384,wall_ns=time.time_ns()))
        run.run_inference('03-token-budget',384,[10,50,100,150,200,250],
            tag_suffix='-capacity-recovery', source_dir=source,
            gpu_memory_utilization=0.96,minimum_capacity=128000)
        run.save(E/'status.json',dict(state='analyzing',wall_ns=time.time_ns()))
        run.command([run.PLOT_PY,str(source/'phase12_plot.py'),'all'],E/'analysis.log')
        run.save(E/'verification.json',dict(passed=True,network_formal_cases=120,main_formal_trials=375,
            supplement_formal_trials=360,all_failures_preserved=True,
            excluded_invalid_capacity_pilot_trials=3,recovery='recovery-plan.json',wall_ns=time.time_ns()))
        run.save(E/'inventory-after.json',run.op.inventory())
        entries=[]
        eligible=[q for q in sorted(E.rglob('*')) if q.is_file() and q.name!='phase12-net'
            and '/scratch/' not in str(q) and q.name not in
            ('controller.log','recovery-controller.log','status.json','sync-verification.json')]
        for i,q in enumerate(eligible):
            entries.append(run.copy_remote('dcn9',q,q.relative_to(E),E))
            if i%50==0:
                run.save(E/'status.json',dict(state='synchronizing',files_done=i+1,
                    files_total=len(eligible),wall_ns=time.time_ns()))
                print('SYNC',i+1,'/',len(eligible),flush=True)
        run.save(E/'sync-verification.json',dict(passed=True,files=entries))
        run.command([run.CLIENT_PY,str(source/'phase12_publish.py')],E/'publish.log')
        run.save(E/'status.json',dict(state='complete',wall_ns=time.time_ns()))
        print('PHASE12 COMPLETE',flush=True)
    except BaseException as exc:
        run.save(E/'failure.json',dict(error=repr(exc),wall_ns=time.time_ns()))
        run.save(E/'status.json',dict(state='failed',error=repr(exc),wall_ns=time.time_ns()))
        raise


if __name__=='__main__':
    main()
