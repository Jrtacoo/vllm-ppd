#!/usr/bin/env python3
"""Phase10 extension: one 2K-history/512-new prefill per scaled event.

Freeze the previously measured four-prefill sources, with checked substitutions.
The one selected prompt is member zero of the corresponding four-request wave.
Previous evidence/results remain intact. Never retry failed inference requests.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import time

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'artifacts/phase12-four-prefill-improved-new512-evidence'
E = ROOT / 'artifacts/phase10-single-prefill-new512-evidence'
OUT = ROOT / 'results/figures/phase10/single-prefill-new512'
SECTION = '02-single-prefill-waves'
BATCHES = [10, 50, 100, 150, 200, 250]
PLOT_PY = '/workspace/ppd-paper-tools/bin/python'


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def sub(text, old, new, count=1):
    if text.count(old) != count:
        raise ValueError(f'Expected {count} occurrences: {old!r}; got {text.count(old)}')
    return text.replace(old, new)


def adapt(name, text):
    changes = []
    if name == 'phase12_interference.py':
        changes = [
            ('Phase12: four independent prefills at each Phase10 dense-workload event.',
             'Phase10 extension: one selected prefill at each scaled event.'),
            ('for i in range(4 * max(1, (batch + 49) // 50))]',
             'for i in range(0, 4 * max(1, (batch + 49) // 50), 4)]'),
            ('independent=True, burst=4', 'independent=True, burst=1'),
            ("wave_index=index//4 if role=='interferer' else None",
             "wave_index=index if role=='interferer' else None"),
            ("wave_member=index%4 if role=='interferer' else None",
             "wave_member=0 if role=='interferer' else None"),
            ('for member in range(4):\n                            index=4*i+member',
             'for member in range(1):\n                            index=i'),
            ('interference_count=len(intf)==4*len(goals)',
             'interference_count=len(intf)==len(goals)'),
        ]
    elif name == 'phase12_analyze.py':
        changes = [
            ('expected_intf=4*len(goals)', 'expected_intf=len(goals)'),
            ('for member in range(4):\n                index=4*wave+member;cc=chunks[tid,index]',
             'for member in range(1):\n                index=wave;cc=chunks[tid,index]'),
        ]
    elif name == 'phase12_operate.py':
        changes = [
            ('artifacts/phase12-four-prefill-improved-new512-evidence/runtime-runs',
             f'{E.relative_to(ROOT)}/runtime-runs'),
            ("f'ppd-phase12-{tag}-{node}'", "f'ppd-phase10-{tag}-{node}'"),
        ]
    elif name == 'phase12_run.py':
        changes = [(str(BASE), str(E))]
    elif name == 'phase12_plot.py':
        changes = [
            (str(BASE), str(E)),
            ('results/figures/phase12/02-four-prefill-waves-improved-new512',
             str(OUT.relative_to(ROOT))),
            ("load('02-four-prefill-waves')", f"load('{SECTION}')"),
            ('Phase12 extension · Four-prefill waves, 512 new tokens',
             'Phase10 extension · One prefill per wave, 512 new tokens'),
            ('4 independent requests per wave', '1 independent request per wave'),
            ('first actual prefill schedule in each four-request wave',
             'first actual prefill schedule in each single-request wave'),
            ('Four concurrent arrivals do not guarantee four prefills in the same scheduled batch; all actual chunks and overlap are retained.',
             'One request per wave; actual prefill chunks and completion overlap are retained.'),
            ('Phase12 · Interference event windows', 'Phase10 · Single-prefill event windows'),
            ('Phase12 · Interferer latency and scheduling', 'Phase10 · Interferer latency and scheduling'),
            ('Phase12 · Background decode trajectories (all five repeats)',
             'Phase10 · Background decode trajectories (all five repeats)'),
            ('# Phase12 / 四并发干扰改进实验（背景输出64）',
             '# Phase10 / 单请求干扰补充（背景输出64，干扰新增512）'),
            ('每波4条独立干扰', '每波1条独立干扰'),
            ('这是4090/Qwen负载扩展实验；事件次数随batch变化，不能直接视为原论文固定四prefill条件的复现。',
             '这是4090/Qwen的Phase10适配补充；事件次数随batch变化，不能视为原论文硬件条件下的等值复现。'),
        ]
        text = sub(text, "OUT/section/'plot-data.json'", "OUT/'plot-data.json'", 2)
    for old, new in changes:
        text = sub(text, old, new)
    return text


def prepare():
    records = json.loads((BASE / 'source-sha256.json').read_text())
    # Check all transformations before making any runtime directory.
    transformed = {}
    for name, record in records.items():
        p = BASE / 'source-code' / name
        assert sha(p) == record['snapshot_sha256'], f'Baseline source changed: {name}'
        transformed[name] = adapt(name, p.read_text())
        compile(transformed[name], name, 'exec')
    E.mkdir(exist_ok=False)
    source = E / 'source-code'
    source.mkdir()
    hashes = {}
    for name, text in transformed.items():
        p = source / name
        p.write_text(text)
        hashes[name] = dict(baseline_sha256=records[name]['snapshot_sha256'],
                            snapshot_sha256=sha(p), adapted=sha(p) != records[name]['snapshot_sha256'])
    shutil.copy2(__file__, source / Path(__file__).name)
    save(E / 'source-sha256.json', hashes)
    config = json.loads((BASE / 'experiment-config.json').read_text())
    config['interferer']['requests_per_wave'] = 1
    config['input_selection'] = 'Four-prefill wave member zero; original token seed index = 4 * wave index'
    config['warmup_selection'] = 'Only selected single-prefill histories; same histories in all three scenarios'
    config['baseline_evidence'] = str(BASE.relative_to(ROOT))
    save(E / 'experiment-config.json', config)
    protected = {}
    for directory in (ROOT / 'results/figures/phase10', ROOT / 'results/figures/phase12', BASE / 'source-code'):
        for p in directory.rglob('*'):
            if p.is_file():
                protected[str(p.relative_to(ROOT))] = sha(p)
    save(E / 'original-results-sha256.json', protected)
    verify_design()
    print(source)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_design():
    source = E / 'source-code'
    sys.path.insert(0, str(source))
    old = load_module('four_prefill_client', BASE / 'source-code/phase12_interference.py')
    new = load_module('one_prefill_client', source / 'phase12_interference.py')
    with tarfile.open(BASE / '02-four-prefill-waves/budget-2048/archives/formal-b150-r1.tar.gz') as tf:
        pool = json.load(tf.extractfile('run/token-pool.json'))
    plan = {}
    for b in BATCHES:
        goals = []
        for r in range(1, 6):
            bg0, ints0 = old.construct(pool, b, r, 42)
            bg1, ints1 = new.construct(pool, b, r, 42)
            assert bg0 == bg1 and ints1 == ints0[::4]
            assert len(ints1) == max(1, (b + 49)//50)
            assert all(len(p) == 160 for p in bg1) and all(len(p) == 2560 for p in ints1)
            assert len({tuple(p) for p in bg1 + ints1}) == len(bg1 + ints1)
            g = new.triggers(b, 'scaled', r)
            assert g == old.triggers(b, 'scaled', r)
            goals.append(g)
        assert sum(map(len, goals)) == b // 10
        plan[str(b)] = goals
    save(E / 'offline-design-verification.json', dict(passed=True, paired_cells=30,
        backgrounds_identical=True, selected_interferers_equal_four_wave_member_zero=True,
        trigger_positions_identical=True, warmup_other_three_members=False,
        triggers_by_batch_repeat=plan, conservative_b250_kv_slots=68880))


def run():
    source = E / 'source-code'
    assert not (E / 'runner-start.json').exists(), 'Existing attempt; refusing inference retries'
    verify_design()
    for name, record in json.loads((E / 'source-sha256.json').read_text()).items():
        assert sha(source / name) == record['snapshot_sha256']
    sys.path.insert(0, str(source))
    import phase12_run as runner
    save(E / 'runner-start.json', dict(pid=os.getpid(), wall_ns=time.time_ns()))
    try:
        save(E / 'inventory-before.json', runner.op.inventory())
        d = runner.run_inference(SECTION, 2048, BATCHES,
            tag_suffix='-short64-new512-six-batches', source_dir=source)
        runner.command([PLOT_PY, str(source / 'phase12_plot.py'), 'main'], E / 'plot.log')
        verification = json.loads((d / 'verification.json').read_text())
        assert verification['passed'] and verification['formal_trials'] == 90
        save(E / 'verification.json', verification)
        save(E / 'status.json', dict(state='measured-and-plotted', formal_trials=90, wall_ns=time.time_ns()))
        entries = []
        for p in sorted(E.rglob('*')):
            if not p.is_file() or '/scratch/' in str(p) or p.name in ('controller.log', 'status.json', 'sync-verification.json'):
                continue
            entries.append(runner.copy_remote('dcn9', p, p.relative_to(E), E))
        save(E / 'sync-verification.json', dict(passed=True, files=entries))
        save(E / 'status.json', dict(state='complete', formal_trials=90, wall_ns=time.time_ns()))
        print('PHASE10 SINGLE PREFILL NEW512 COMPLETE', flush=True)
    except BaseException as exc:
        save(E / 'failure.json', dict(error=repr(exc), wall_ns=time.time_ns()))
        save(E / 'status.json', dict(state='failed', error=repr(exc), wall_ns=time.time_ns()))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'run'])
    args = parser.parse_args()
    globals()[args.action]()


if __name__ == '__main__':
    main()
