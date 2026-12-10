#!/usr/bin/env python3
"""Run the authorized short-background Phase12 extension in an isolated snapshot.

Original Phase12 scripts/results remain untouched. The exact substitutions below
produce audited, frozen client/analyzer/plot sources alongside their SHA256s.
No failed inference is retried. All raw requests, SSE and traces are archived.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
E = ROOT / 'artifacts/phase12-four-prefill-improved-evidence'
OUT = ROOT / 'results/figures/phase12/02-four-prefill-waves-improved'
PY = '/workspace/ppd-validation-env/bin/python'
PLOT_PY = '/workspace/ppd-paper-tools/bin/python'
BATCHES = [10, 50, 100, 150, 200, 250]
FORMAL_TRIALS = len(BATCHES) * 3 * 5
INTERFERER_NEW = 256
NAMES = (
    'phase12_run.py', 'phase12_operate.py', 'phase12_interference.py',
    'phase12_scheduler.py', 'phase12_validate.py', 'phase12_analyze.py',
    'phase12_plot.py', 'phase10_dense_scheduler.py', 'figure2_interference.py',
    'phase12_network.py', 'phase12_publish.py', 'phase10_dense_run.py',
    'phase10_dense_operate.py', 'phase10_dense_interference.py',
)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def substitute(text, old, new, count=1):
    actual = text.count(old)
    if actual != count:
        raise RuntimeError(f'Source changed: expected {count}, got {actual}: {old!r}')
    return text.replace(old, new)


def adapt(name, text):
    changes = []
    if name == 'phase12_interference.py':
        changes = [
            ('WORK_PER_EVENT = 4800', 'WORK_PER_EVENT = 2400'),
            ('ACTIVE_START, ACTIVE_END = 8, 104', 'ACTIVE_START, ACTIVE_END = 8, 56'),
            ("tokens('background-history', i, 256)", "tokens('background-history', i, 128)"),
            ("tokens('interference-new', i, 128)", f"tokens('interference-new', i, {INTERFERER_NEW})"),
            ('background=dict(history=256, new=32, output=128', 'background=dict(history=128, new=32, output=64'),
            ('interferer=dict(history=2048, new=128', f'interferer=dict(history=2048, new={INTERFERER_NEW}'),
            ('active_end=104, work_per_event=4800', 'active_end=56, work_per_event=2400'),
            ('mean all 127 token arrival gaps', 'mean all 63 token arrival gaps'),
            ('prefixes=[p[:256]', 'prefixes=[p[:128]'),
            ("p,'decode',i,salts[i],128", "p,'decode',i,salts[i],64"),
            ('progress[j]<128', 'progress[j]<64'),
            ("r['cached_tokens']==256", "r['cached_tokens']==128"),
            ("min(i['progress'])<128", "min(i['progress'])<64"),
            ('# All five conditions warm', '# All three conditions warm'),
        ]
    elif name == 'phase12_analyze.py':
        changes = [
            ('bg[i][:256]', 'bg[i][:128]'),
            ("cached=256 if role=='decode'", "cached=128 if role=='decode'"),
            ("output=128 if role=='decode'", "output=64 if role=='decode'"),
            ("/1e6/127-r['token_tpot_ms']", "/1e6/63-r['token_tpot_ms']"),
            ('list(range(1,128))', 'list(range(1,64))'),
            ("expected=128 if t['scenario']=='append_prefill' else 2176",
             f"expected={INTERFERER_NEW} if t['scenario']=='append_prefill' else {2048 + INTERFERER_NEW}"),
        ]
    elif name == 'phase12_operate.py':
        changes = [('artifacts/phase12-evidence/runtime-runs',
                    f'{E.relative_to(ROOT)}/runtime-runs')]
    elif name == 'phase12_run.py':
        changes = [
            ('ROOT=Path(__file__).resolve().parents[2]', f'ROOT=Path({str(ROOT)!r})'),
            ("E=ROOT/'artifacts/phase12-evidence'", f'E=Path({str(E)!r})'),
        ]
    elif name == 'phase12_plot.py':
        changes = [
            ("E=ROOT/'artifacts/phase12-evidence';OUT=ROOT/'results/figures/phase12'",
             f'E=Path({str(E)!r});OUT=Path({str(OUT)!r})'),
            ("d=OUT/'02-four-prefill-waves';d.mkdir", 'd=OUT;d.mkdir'),
            ('Full (recompute 2K + 128)', f'Full (recompute 2K + {INTERFERER_NEW})'),
            ('All 127 output gaps', 'All 63 output gaps'),
            ('Background 256 history + 32 new → 128 output; interferer 2K history + 128 new',
             f'Background 128 history + 32 new → 64 output; interferer 2K history + {INTERFERER_NEW} new'),
            ('Phase12 · Four concurrent prefills at each Phase10 event',
             f'Phase12 extension · Four-prefill waves, {INTERFERER_NEW} new tokens'),
            ('全部127个输出间隔', '全部63个输出间隔'),
            ('8～104输出区间，每4800背景decode token', '8～56输出区间，每2400背景decode token'),
            ('# Phase12 / 每事件四并发干扰', '# Phase12 / 四并发干扰改进实验（背景输出64）'),
            ('assert len(trials)==375', f'assert len(trials)=={FORMAL_TRIALS}'),
        ]
    for old, new in changes:
        text = substitute(text, old, new)
    return text


def prepare():
    E.mkdir(exist_ok=False)
    source = E / 'source-code'
    source.mkdir()
    records = {}
    for name in NAMES:
        original = (ROOT / 'scripts/benchmark' / name).read_text()
        transformed = adapt(name, original)
        compile(transformed, name, 'exec')
        (source / name).write_text(transformed)
        records[name] = dict(
            original_sha256=hashlib.sha256(original.encode()).hexdigest(),
            snapshot_sha256=hashlib.sha256(transformed.encode()).hexdigest(),
            adapted=original != transformed)
    shutil.copy2(__file__, source / Path(__file__).name)
    save(E / 'source-sha256.json', records)
    save(E / 'experiment-config.json', dict(
        node='dcn9', model='Qwen2.5-7B-Instruct', dtype='bfloat16',
        batches=BATCHES, repeats=5, formal_trials=FORMAL_TRIALS,
        background=dict(history=128, new=32, output=64, independent=True),
        interferer=dict(history=2048, new=INTERFERER_NEW, output=1, requests_per_wave=4),
        trigger=dict(start=8, end=56, work_per_wave=2400, mean_waves='batch/50'),
        scheduler=dict(policy='fcfs', chunked_prefill=True, eager=True,
                       token_budget=2048, max_num_seqs=254, max_model_len=18432,
                       gpu_memory_utilization=.95, block_size=16),
        cache_policy='Original Phase12 selective idle-only prefix recycling',
        minimum_kv_capacity=122000, all_output_gaps=63, event_windows=[1, 5, 16, 'chunks'],
        original_results_preserved=True, inference_retries=False,
    ))
    return source


def verify_design(client):
    plan = {}
    pool = list(range(100, 180))
    for batch in BATCHES:
        goals = [client.triggers(batch, 'scaled', r) for r in range(1, 6)]
        assert sum(map(len, goals)) == batch // 10
        assert all(g == sorted(set(g)) and all(8 < x <= 56 for x in g) for g in goals)
        assert all(len(g) <= (batch + 49) // 50 for g in goals)
        bg, interferers = client.construct(pool, batch, 1, 42)
        assert len(bg) == batch and all(len(p) == 160 for p in bg)
        assert all(len(p) == 2048 + INTERFERER_NEW for p in interferers)
        assert len({tuple(p) for p in bg + interferers}) == len(bg + interferers)
        assert client.construct(pool, batch, 1, 42) == (bg, interferers)
        plan[str(batch)] = goals
    assert all(len(g) == 5 for g in plan['250'])
    assert all(len(g) == 4 for g in plan['200'])
    save(E / 'offline-design-verification.json', dict(passed=True, triggers_by_batch_repeat=plan))


def run_snapshot():
    source = E / 'source-code'
    sys.path.insert(0, str(source))
    import phase12_interference as client
    import phase12_run as runner
    verify_design(client)
    if (E / 'runner-start.json').exists():
        raise RuntimeError('Attempt already exists; refusing inference retries')
    save(E / 'runner-start.json', dict(pid=os.getpid(), wall_ns=time.time_ns()))
    try:
        save(E / 'inventory-before.json', runner.op.inventory())
        runner.run_inference('02-four-prefill-waves', 2048, BATCHES,
                             tag_suffix=f'-short64-new{INTERFERER_NEW}-six-batches', source_dir=source)
        runner.command([PLOT_PY, str(source / 'phase12_plot.py'), 'main'], E / 'plot.log')
        verification = json.loads((E / '02-four-prefill-waves/budget-2048/verification.json').read_text())
        assert verification['passed'] and verification['formal_trials'] == FORMAL_TRIALS
        save(E / 'verification.json', verification)
        save(E / 'status.json', dict(state='complete', formal_trials=FORMAL_TRIALS, wall_ns=time.time_ns()))
        sync = []
        for path in sorted(E.rglob('*')):
            if not path.is_file() or path.name in ('controller.log', 'status.json', 'sync-verification.json'):
                continue
            if '/scratch/' in str(path):
                continue
            sync.append(runner.copy_remote('dcn9', path, path.relative_to(E), E))
        save(E / 'sync-verification.json', dict(passed=True, files=sync))
        print(f'PHASE12 SHORT64 NEW{INTERFERER_NEW} COMPLETE', flush=True)
    except BaseException as exc:
        save(E / 'failure.json', dict(error=repr(exc), wall_ns=time.time_ns()))
        save(E / 'status.json', dict(state='failed', error=repr(exc), wall_ns=time.time_ns()))
        raise


def main():
    global INTERFERER_NEW, E, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'run'])
    parser.add_argument('--interferer-new', type=int, choices=[256, 512], default=256)
    args = parser.parse_args()
    INTERFERER_NEW = args.interferer_new
    if INTERFERER_NEW != 256:
        E = ROOT / f'artifacts/phase12-four-prefill-improved-new{INTERFERER_NEW}-evidence'
        OUT = ROOT / f'results/figures/phase12/02-four-prefill-waves-improved-new{INTERFERER_NEW}'
    if args.action == 'prepare':
        print(prepare())
    else:
        run_snapshot()


if __name__ == '__main__':
    main()
