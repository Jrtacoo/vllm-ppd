#!/usr/bin/env python3
"""Read existing Phase11 traces; map Qwen layers and explain GPU timelines offline."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
import statistics as st

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / 'artifacts/phase11-resource-timeline-evidence'
OUT = ROOT / 'results/figures/phase11/nsight-layer-analysis'
DETAIL = EVIDENCE / 'nsight-layer-analysis'
CASES = ('decode_only', 'append_prefill', 'full_chunk_1', 'full_chunk_2')
LABELS = {'decode_only': 'Decode only', 'append_prefill': 'Append',
          'full_chunk_1': 'Full / chunk 1', 'full_chunk_2': 'Full / chunk 2'}
STAGES = ('QKV', 'Attention', 'Attn output', 'MLP up', 'MLP down', 'Other')
COLORS = dict(zip(STAGES, ('#4E79A7', '#E58B35', '#72A9CF', '#9673B4', '#BB9BC9', '#8C9A91')))


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def union(intervals):
    result = []
    for a, b in sorted(intervals):
        if result and a <= result[-1][1]:
            result[-1][1] = max(result[-1][1], b)
        else:
            result.append([a, b])
    return result


def duration(intervals):
    return sum(b - a for a, b in union(intervals))


def metrics(hardware, lo, hi):
    ends = hardware['timestamp_ns']
    starts = np.r_[ends[0] - 100000, ends[:-1]]
    weights = np.maximum(0, np.minimum(ends, hi) - np.maximum(starts, lo))
    assert weights.sum() >= .999 * (hi - lo), 'Incomplete metric coverage'
    return {k: float(np.average(hardware[k], weights=weights)) for k in ('sm', 'read', 'write')}


def is_gemm(kernel):
    return 'gemm' in kernel['name'].lower() and 'reduce' not in kernel['name'].lower()


def map_layers(kernels):
    """Infer boundaries from source order, validating every layer independently."""
    rope = [i for i, k in enumerate(kernels) if k['short'] == 'rotary_embedding_kernel']
    assert len(rope) == 28
    starts = []
    for i in rope:
        qkv = next(j for j in range(i - 1, -1, -1) if is_gemm(kernels[j]))
        norm = next(j for j in range(qkv - 1, -1, -1) if 'rms_norm_kernel' in kernels[j]['short'])
        starts.append(norm)
    assert len(set(starts)) == 28
    final_norm = next(j for j in range(rope[-1] + 1, len(kernels))
                      if j > max(i for i, k in enumerate(kernels) if is_gemm(k))
                      and 'rms_norm_kernel' in kernels[j]['short'])
    layers = []
    for layer, (lo, hi) in enumerate(zip(starts, starts[1:] + [final_norm]), 1):
        kk = kernels[lo:hi]
        gemms = [k for k in kk if is_gemm(k)]
        assert len(gemms) == 4, (layer, [k['short'] for k in kk])
        assert sum(k['short'] == 'rotary_embedding_kernel' for k in kk) == 1
        assert sum(k['short'] == 'reshape_and_cache_flash_kernel' for k in kk) == 1
        assert sum('flash_fwd' in k['short'] and 'combine' not in k['short'] for k in kk) == 1
        assert sum(k['short'] == 'act_and_mul_kernel' for k in kk) == 1
        for k in kk:
            k['layer'] = layer
            k['stage'] = 'Attention' if 'flash_fwd' in k['short'] else 'Other'
        for stage, k in zip(('QKV', 'Attn output', 'MLP up', 'MLP down'), gemms):
            k['stage'] = stage
        a = kk[0]['start_ns']
        # Inter-layer launch gaps belong to the preceding layer's span.
        b = kernels[hi]['start_ns'] if layer < 28 else kk[-1]['end_ns']
        layers.append(dict(layer=layer, start_ns=a, end_ns=b, kernels=len(kk),
                           kernel_union_ms=duration((k['start_ns'], k['end_ns']) for k in kk) / 1e6))
    assert sum(is_gemm(k) for k in kernels) == 112
    return layers


def analyze_forward(connection, report, step, case, hardware, relative_db):
    a, b = step['execute']['start_ns'], step['execute']['end_ns']
    rows = connection.execute('''select k.start,k.end,k.correlationId,k.streamId,sh.value,n.value,
        k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ
        from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds sh on sh.id=k.shortName
        join StringIds n on n.id=k.demangledName where k.start>=? and k.end<=? order by k.start''', (a, b))
    kernels = [dict(start_ns=x, end_ns=y, correlation_id=cor, stream=stream, short=short,
                    name=name, grid=[gx, gy, gz], block=[bx, by, bz], stage='Other', layer=0)
               for x, y, cor, stream, short, name, gx, gy, gz, bx, by, bz in rows]
    assert len(kernels) == step['execute']['kernels']
    body = [k for k in kernels if k['start_ns'] >= step['body']['start_ns']
            and k['end_ns'] <= step['body']['end_ns']]
    assert len(body) == step['body']['kernels']
    layers = map_layers(body)
    # The scalar breakdown uses serial kernel times; reject hidden overlaps.
    kernel_ns = sum(k['end_ns'] - k['start_ns'] for k in kernels)
    union_ns = duration((k['start_ns'], k['end_ns']) for k in kernels)
    assert kernel_ns == union_ns, 'Concurrent kernels require a different time breakdown'
    runtime = {cor: dict(start_ns=x, end_ns=y, name=name) for x, y, cor, name in connection.execute('''
        select r.start,r.end,r.correlationId,n.value from CUPTI_ACTIVITY_KIND_RUNTIME r
        join StringIds n on n.id=r.nameId where r.start>=? and r.start<=?''',
        (step['execute']['cpu_start_ns'], step['execute']['cpu_end_ns']))}
    assert all(k['correlation_id'] in runtime for k in kernels)
    memory = []
    for table in ('CUPTI_ACTIVITY_KIND_MEMCPY', 'CUPTI_ACTIVITY_KIND_MEMSET'):
        memory.extend(dict(start_ns=x, end_ns=y, kind=table) for x, y in connection.execute(
            f'select start,end from {table} where start<? and end>?', (b, a)))
    gaps = []
    for prev, nxt in zip(kernels, kernels[1:]):
        lo, hi = prev['end_ns'], nxt['start_ns']
        if hi <= lo:
            continue
        api = runtime[nxt['correlation_id']]
        gaps.append(dict(start_ns=lo, end_ns=hi, duration_ms=(hi - lo) / 1e6,
            previous=prev['short'], next=nxt['short'], layer=nxt['layer'],
            next_launch=api, next_launch_started_after_gap_start=api['start_ns'] > lo,
            pre_launch_part_ms=max(0, min(hi, api['start_ns']) - lo) / 1e6,
            overlap_memops_ns=duration((max(lo, m['start_ns']), min(hi, m['end_ns']))
                for m in memory if m['start_ns'] < hi and m['end_ns'] > lo)))
    bystage = {stage: sum(k['end_ns'] - k['start_ns'] for k in kernels if k['stage'] == stage) / 1e6
               for stage in STAGES}
    for layer in layers:
        layer['metrics'] = metrics(hardware, layer['start_ns'], layer['end_ns'])
        layer['span_ms'] = (layer['end_ns'] - layer['start_ns']) / 1e6
    result = dict(trial=report['trial'], batch=report['batch'], repeat=report['repeat'], case=case,
        step=step['step'], sqlite=relative_db, body=step['body'], execute=step['execute'],
        prefill_tokens=step['prefill_tokens'], background=step['background'],
        output_ordinals=step['background_outputs'], execute_ms=(b - a) / 1e6,
        body_ms=(step['body']['end_ns'] - step['body']['start_ns']) / 1e6,
        kernel_union_ms=union_ns / 1e6, no_kernel_ms=(b - a - union_ns) / 1e6,
        stage_ms=bystage, metrics=metrics(hardware, a, b), layers=layers,
        kernel_counts=dict(Counter(k['short'] for k in body)),
        gemm_implementations=dict(Counter(k['name'] for k in body if is_gemm(k))),
        gaps=sorted(gaps, key=lambda g: g['duration_ms'], reverse=True), kernels=kernels,
        memory_operation_count=len(memory))
    assert abs(sum(bystage.values()) + result['no_kernel_ms'] - result['execute_ms']) < 1e-8
    return result


def analyze_step_gap(connection, report, first, following, case, hardware):
    lo, hi = first['execute']['end_ns'], following['execute']['start_ns']
    assert hi > lo
    kernels = [dict(start_ns=a, end_ns=b, name=name) for a, b, name in connection.execute('''
        select k.start,k.end,n.value from CUPTI_ACTIVITY_KIND_KERNEL k
        join StringIds n on n.id=k.demangledName where k.start<? and k.end>? order by k.start''', (hi, lo))]
    memory = []
    for table in ('CUPTI_ACTIVITY_KIND_MEMCPY', 'CUPTI_ACTIVITY_KIND_MEMSET'):
        memory.extend(dict(start_ns=a, end_ns=b, kind=table) for a, b in connection.execute(
            f'select start,end from {table} where start<? and end>?', (hi, lo)))
    runtime = [dict(start_ns=a, end_ns=b, name=name) for a, b, name in connection.execute('''
        select r.start,r.end,n.value from CUPTI_ACTIVITY_KIND_RUNTIME r
        join StringIds n on n.id=r.nameId where r.start<? and r.end>? order by r.start''', (hi, lo))]
    all_intervals = [(max(lo, x['start_ns']), min(hi, x['end_ns'])) for x in kernels + memory]
    return dict(trial=report['trial'], batch=report['batch'], repeat=report['repeat'], after_case=case,
        first_step=first['step'], next_step=following['step'], start_ns=lo, end_ns=hi,
        span_ms=(hi - lo) / 1e6,
        traced_kernel_ms=duration((max(lo, k['start_ns']), min(hi, k['end_ns'])) for k in kernels) / 1e6,
        no_traced_gpu_activity_ms=((hi - lo) - duration(all_intervals)) / 1e6,
        next_step_cpu_start_ms=(following['execute']['cpu_start_ns'] - lo) / 1e6,
        argmax_kernels=sum('ArgMax' in k['name'] for k in kernels),
        kernels=kernels, memory=memory, runtime=runtime, metrics=metrics(hardware, lo, hi))


def extract():
    DETAIL.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    published = read(ROOT / 'results/figures/phase11/plot-data.json')
    results, snapshots, provenance, step_gaps = [], {}, [], []
    for batch in (10, 50, 100, 150, 200, 250):
        folder = EVIDENCE / f'formal-b{batch}'
        trials = [json.loads(line) for line in (folder / 'on/trials.jsonl').read_text().splitlines() if line.strip()]
        lookup = {t['trial']: (i, t) for i, t in enumerate(trials, 1)}
        reports = [read(path) for path in sorted((folder / 'extracted').glob('*.json'))]
        for repeat in range(1, 6):
            rr = {r['scenario']: r for r in reports if r['repeat'] == repeat}
            event = next(s for s in rr['append_prefill']['steps'] if s['prefill_tokens'])
            ordinal = min(event['background_outputs'])
            eligible = [s for s in rr['decode_only']['steps'] if not s['background_prefill']
                        and s['background'] == batch and s['background_outputs']]
            baseline = min(eligible, key=lambda s: abs(st.mean(s['background_outputs']) - ordinal))
            choices = {'decode_only': [baseline], 'append_prefill': [event],
                       'full_prefill': [s for s in rr['full_prefill']['steps'] if s['prefill_tokens']]}
            assert len(choices['full_prefill']) == 2
            for scenario, steps in choices.items():
                report = rr[scenario]
                index, _ = lookup[report['trial']]
                db = folder / f'profile.{index}.sqlite'
                relative_db = str(db.relative_to(ROOT))
                provenance.append(dict(trial=report['trial'], sqlite=relative_db,
                    sqlite_bytes=db.stat().st_size,
                    extracted_sha256=hashlib.sha256((folder / 'extracted' / (report['trial'] + '.json')).read_bytes()).hexdigest()))
                with np.load(folder / 'extracted' / (report['trial'] + '.npz')) as z:
                    hardware = {k: z[k] for k in z.files}
                with sqlite3.connect('file:' + str(db.resolve()) + '?mode=ro', uri=True) as connection:
                    for i, step in enumerate(steps, 1):
                        case = f'full_chunk_{i}' if scenario == 'full_prefill' else scenario
                        r = analyze_forward(connection, report, step, case, hardware, relative_db)
                        results.append(r)
                        position = report['steps'].index(step)
                        if position + 1 < len(report['steps']):
                            step_gaps.append(analyze_step_gap(connection, report, step,
                                report['steps'][position + 1], case, hardware))
                        if repeat == published['selected_repeat']:
                            ends = hardware['timestamp_ns']
                            mask = (ends >= step['execute']['start_ns'] - 100000) & (ends <= step['execute']['end_ns'] + 100000)
                            snapshots[f'{batch}/{case}'] = {k: v[mask].tolist() for k, v in hardware.items()}
        print(f'Analyzed batch {batch}: 5 repeats, 20 forward ranges', flush=True)
    assert len(results) == 120 and len(provenance) == 90 and len(snapshots) == 24
    assert all(len(r['layers']) == 28 for r in results)
    summary = []
    for batch in (10, 50, 100, 150, 200, 250):
        for case in CASES:
            rows = [r for r in results if r['batch'] == batch and r['case'] == case]
            row = dict(batch=batch, case=case, n=len(rows))
            for key in ('execute_ms', 'body_ms', 'kernel_union_ms', 'no_kernel_ms'):
                vv = [r[key] for r in rows]
                row[key] = dict(mean=st.mean(vv), sd=st.stdev(vv))
            row['stage_ms'] = {stage: dict(mean=st.mean(r['stage_ms'][stage] for r in rows),
                sd=st.stdev(r['stage_ms'][stage] for r in rows)) for stage in STAGES}
            summary.append(row)
    save(DETAIL / 'kernel-mapping.json', dict(forwards=results, provenance=provenance, step_gaps=step_gaps))
    with (DETAIL / 'forward-summary.csv').open('w', newline='') as f:
        keys = ['trial', 'batch', 'repeat', 'case', 'step', 'execute_ms', 'body_ms', 'kernel_union_ms', 'no_kernel_ms']
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows({k: r[k] for k in keys} for r in results)
    selected = [r for r in results if r['repeat'] == published['selected_repeat']]
    gap_examples = []
    for repeat in (1, 3):
        r = next(r for r in results if r['batch'] == 10 and r['repeat'] == repeat and r['case'] == 'append_prefill')
        hw_path = EVIDENCE / 'formal-b10/extracted' / (r['trial'] + '.npz')
        with np.load(hw_path) as z:
            ends = z['timestamp_ns']
            mask = (ends >= r['execute']['start_ns'] - 100000) & (ends <= r['execute']['end_ns'] + 100000)
            hw = {k: z[k][mask].tolist() for k in z.files}
        gap_examples.append(dict(forward=r, hardware=hw))
    save(OUT / 'plot-data.json', dict(method=dict(repeats=5, forwards=120, layers_per_forward=28,
        selected_repeat=published['selected_repeat'], sampling_us=100,
        boundaries='Inferred from Qwen2 source order and verified 4 GEMMs, RoPE, KV store, attention, activation per layer; not per-layer NVTX.',
        counters='Interval averages of global GPU metrics. Overlapping kernels/bins do not identify per-kernel FLOPS or memory traffic.',
        gaps='Intervals without a traced kernel; memcopies/memsets checked separately; host root cause not inferred from absence of kernels.'),
        groups=summary, selected=selected, snapshots=snapshots, gap_examples=gap_examples,
        step_gaps=step_gaps))
    save(DETAIL / 'verification.json', dict(passed=True, raw_traces_opened_readonly=True,
        traces=90, forward_ranges=120, inferred_layers=3360, representative_ranges=24,
        checks=['NVTX kernel counts match', '28 independently validated layer sequences per forward',
                '112 GEMM kernels per forward', 'no concurrent kernels in analyzed ranges',
                'kernel stage times plus uncovered time equal execute span', '100us metric coverage complete'],
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    return read(OUT / 'plot-data.json')


def figures(data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
        'axes.spines.top': False, 'axes.spines.right': False,
        'svg.fonttype': 'none', 'pdf.fonttype': 42, 'axes.grid': True, 'grid.alpha': .15})
    metric_colors = {'sm': '#2765B0', 'read': '#DD8130', 'write': '#38936B'}
    def savefig(fig, name):
        for ext in ('png', 'svg', 'pdf'):
            path = OUT / f'{name}.{ext}'
            fig.savefig(path, dpi=200, bbox_inches='tight')
            if ext == 'svg':
                path.write_text('\n'.join(s.rstrip() for s in path.read_text().splitlines()) + '\n')
        plt.close(fig)
    for batch in (10, 250):
        fig, axes = plt.subplots(4, 2, figsize=(15, 11), gridspec_kw={'width_ratios': [1.8, 1]})
        for row, case in enumerate(CASES):
            r = next(r for r in data['selected'] if r['batch'] == batch and r['case'] == case)
            hw = data['snapshots'][f'{batch}/{case}']
            ends = np.array(hw['timestamp_ns'], dtype=np.int64)
            origin = r['execute']['start_ns']
            left, right = axes[row]
            layer = r['layers'][13]  # Fixed layer 14, not selected by peak size.
            for ax, lo, hi in ((left, origin, r['execute']['end_ns']),
                               (right, layer['start_ns'], layer['end_ns'])):
                mask = (ends >= lo - 100000) & (ends <= hi + 100000)
                for key, color in metric_colors.items():
                    ax.step((ends[mask] - lo) / 1e6, np.array(hw[key])[mask], where='pre',
                            color=color, lw=.85, zorder=3)
                ax.set_xlim(0, (hi - lo) / 1e6)
                ax.set_ylim(-20, 105)
                ax.set_yticks([0, 25, 50, 75, 100])
                ax.set_ylabel('Nsight throughput (%)')
                ax.set_xlabel('Time in selected range (ms)')
            for layer_range in r['layers']:
                lo = (layer_range['start_ns'] - origin) / 1e6
                hi = (layer_range['end_ns'] - origin) / 1e6
                if layer_range['layer'] % 2:
                    left.axvspan(lo, hi, color='#748399', alpha=.10, zorder=0)
                left.axvline(lo, lw=.4, color='#7B8795', alpha=.6)
                if layer_range['layer'] in (1, 4, 8, 12, 16, 20, 24, 28):
                    left.text((lo + hi) / 2, -11, str(layer_range['layer']), ha='center', fontsize=7)
            for k in r['kernels']:
                if k['layer'] != 14:
                    continue
                lo = (k['start_ns'] - layer['start_ns']) / 1e6
                width = (k['end_ns'] - k['start_ns']) / 1e6
                right.broken_barh([(lo, width)], (-16, 9), facecolors=COLORS[k['stage']], zorder=4)
            left.set_title(f"{LABELS[case]} · {r['execute_ms']:.2f} ms · 28 inferred layers", loc='left', fontsize=11)
            right.set_title(f"Layer 14 · {layer['span_ms']:.3f} ms · kernel strip below", loc='left', fontsize=10)
        handles = [Line2D([], [], color=color, label={'sm': 'SM active', 'read': 'DRAM read', 'write': 'DRAM write'}[key])
                   for key, color in metric_colors.items()]
        fig.suptitle(f'Phase11 · Layer-aligned Nsight detail · batch {batch}', fontsize=17, fontweight='bold', y=.99)
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .965), ncol=3)
        fig.legend(handles=[Patch(color=COLORS[s], label=s) for s in STAGES],
                   loc='lower center', bbox_to_anchor=(.5, .038), ncol=6, title='Right-panel strip: actual kernel intervals; blank = no kernel')
        fig.text(.02, .008, 'Fixed repeat 3; original 100 us interval averages, no smoothing. Layer boundaries inferred from verified kernel order, not layer NVTX.\n'
                 'Sub-100 us kernels cannot be assigned an isolated counter value. Full chunks are separate forwards; each runs all 28 layers.', fontsize=8, color='#55616C')
        fig.tight_layout(rect=(0, .105, 1, .935), h_pad=1.6)
        savefig(fig, f'layer-aligned-b{batch}')
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, batch in zip(axes[0], (10, 250)):
        rr = [next(g for g in data['groups'] if g['batch'] == batch and g['case'] == case) for case in CASES]
        bottom = np.zeros(4)
        for stage in STAGES:
            values = np.array([r['stage_ms'][stage]['mean'] for r in rr])
            ax.bar(range(4), values, bottom=bottom, color=COLORS[stage], label=stage)
            bottom += values
        values = np.array([r['no_kernel_ms']['mean'] for r in rr])
        ax.bar(range(4), values, bottom=bottom, color='white', edgecolor='#7B8795', hatch='///', label='No traced kernel')
        ax.errorbar(range(4), [r['execute_ms']['mean'] for r in rr],
                    yerr=[r['execute_ms']['sd'] for r in rr], fmt='none', color='#354454', capsize=3)
        ax.set_xticks(range(4), [LABELS[c].replace(' / ', '\n') for c in CASES])
        ax.set_ylabel('GPU execute span (ms)')
        ax.set_title(f'Batch {batch}: kernel time breakdown (5-repeat means)')
    for case, color in zip(CASES, ('#436A9E', '#169C88', '#D47B38', '#996BA7')):
        rr = sorted([g for g in data['groups'] if g['case'] == case], key=lambda g: g['batch'])
        axes[1, 0].errorbar([r['batch'] for r in rr], [r['stage_ms']['Attention']['mean'] for r in rr],
            yerr=[r['stage_ms']['Attention']['sd'] for r in rr], color=color, marker='o', ms=4, capsize=2, label=LABELS[case])
        axes[1, 1].errorbar([r['batch'] for r in rr], [r['no_kernel_ms']['mean'] for r in rr],
            yerr=[r['no_kernel_ms']['sd'] for r in rr], color=color, marker='o', ms=4, capsize=2, label=LABELS[case])
    axes[1, 0].set_title('Attention kernel time across 28 layers')
    axes[1, 0].set_ylabel('Attention kernels (ms)')
    axes[1, 1].set_title('Intervals without a traced kernel')
    axes[1, 1].set_ylabel('Uncovered GPU span (ms)')
    axes[1, 0].legend(fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel('Background batch size')
        ax.set_xticks([10, 50, 100, 150, 200, 250])
    axes[1, 1].set_ylim(bottom=0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .95), ncol=7, fontsize=8)
    fig.suptitle('Phase11 · Measured kernel time and uncovered intervals', fontsize=16, fontweight='bold', y=.995)
    fig.text(.02, .01, '90 existing captures; 120 selected forwards; five repeats per condition; error bars = sample SD. Serial kernel durations, not estimated FLOPs.\n'
             'Full chunk sizes vary with background batch. A kernel gap does not by itself identify a CPU scheduling or GPU stall cause.', fontsize=8, color='#55616C')
    fig.tight_layout(rect=(0, .07, 1, .9))
    savefig(fig, 'kernel-time-breakdown')
    fig, axes = plt.subplots(2, 1, figsize=(13, 6.5))
    for ax, example in zip(axes, data['gap_examples']):
        r, hw = example['forward'], example['hardware']
        origin = r['execute']['start_ns']
        ends = np.array(hw['timestamp_ns'], dtype=np.int64)
        for key, color in metric_colors.items():
            ax.step((ends - origin) / 1e6, hw[key], where='pre', color=color, lw=.9,
                    label={'sm': 'SM active', 'read': 'DRAM read', 'write': 'DRAM write'}[key])
        for k in r['kernels']:
            ax.broken_barh([((k['start_ns'] - origin) / 1e6, (k['end_ns'] - k['start_ns']) / 1e6)],
                          (-14, 8), facecolors=COLORS[k['stage']])
        gap = r['gaps'][0]
        lo, hi = (gap['start_ns'] - origin) / 1e6, (gap['end_ns'] - origin) / 1e6
        ax.axvspan(lo, hi, color='#C66157', alpha=.15)
        api = gap['next_launch']
        ax.broken_barh([((api['start_ns'] - origin) / 1e6, (api['end_ns'] - api['start_ns']) / 1e6)],
                      (-28, 8), facecolors='#C66157')
        ax.set_xlim(0, r['execute_ms']);ax.set_ylim(-33, 105)
        ax.set_yticks([0, 25, 50, 75, 100]);ax.set_ylabel('Nsight throughput (%)')
        ax.set_xlabel('Time since selected execute start (ms)')
        ax.set_title(f"Repeat {r['repeat']} · span {r['execute_ms']:.2f} ms · kernel union {r['kernel_union_ms']:.2f} ms · largest gap {gap['duration_ms']:.3f} ms", loc='left')
    axes[0].legend(loc='upper right', ncol=3, fontsize=8)
    fig.suptitle('Phase11 · Batch 10 Append: traced launch-API outlier', fontsize=16, fontweight='bold', y=.99)
    fig.text(.02, .01, 'Upper strip below zero: GPU kernels. Lower red strip: next kernel launch API on the CPU (a different execution track).\n'
        'Repeat 1: 35.164 ms kernel gap, no overlapping traced memcpy/memset; the splitK reduction launch API spans this interval.\n'
        'This locates the delay but does not identify driver/runtime/OS root cause. Repeat 1 stays in all five-repeat statistics.', fontsize=8, color='#55616C')
    fig.tight_layout(rect=(0, .10, 1, .95), h_pad=1.8)
    savefig(fig, 'launch-api-gap-b10')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plots-only', action='store_true')
    args = parser.parse_args()
    data = read(OUT / 'plot-data.json') if args.plots_only else extract()
    figures(data)
    print('Offline layer analysis completed:', OUT)
