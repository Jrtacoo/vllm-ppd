#!/usr/bin/env python3
"""Plot direct NCU BF16 Tensor utilization from a portable snapshot.

Default mode reads plot-data.json only. --refresh-snapshot audits the original
NCU CSV against the existing kernel-to-layer map before publishing a snapshot.
No model inference, network access, or NSYS timing is used.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
CASES = [('decode_only', 'Decode only'), ('append_prefill', 'Append prefill'),
         ('full_chunk_1', 'Full prefill · chunk 1'), ('full_chunk_2', 'Full prefill · chunk 2')]
STAGES = {'QKV': ('#3276AF', 'QKV'), 'Attention': ('#D38B22', 'Attention'),
          'Attn output': ('#269B91', 'Attn output'), 'MLP up': ('#8B67AE', 'MLP up'),
          'MLP down': ('#CA6470', 'MLP down'), 'Other': ('#9AA6B4', 'Other')}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def weighted(kernels):
    active = [k for k in kernels if k['bf16_tensor_ops'] > 0]
    assert active
    return sum(k['pct_peak_ncu'] * k['ncu_duration_us'] for k in active) / sum(k['ncu_duration_us'] for k in active)


def audit_snapshot():
    root = HERE.parents[4]
    evidence = root / 'artifacts/phase13-experiment2-compute'
    raw_path = evidence / 'runtime/ncu/kernels.csv'
    map_path = evidence / 'analysis/kernel-matched.csv'
    original = list(csv.DictReader(raw_path.open(newline='')))
    mapped = list(csv.DictReader(map_path.open(newline='')))
    assert len(original) == len(mapped) == 7464
    raw_index = {}
    for item in original:
        case = ('decode_only' if item['kind'] == 'decode' else
                'full_chunk_' + item['range_index'] if 'full_prefill' in item['trial'] else 'append_prefill')
        key = (item['trial'], case, int(item['kernel_index']))
        assert key not in raw_index
        raw_index[key] = item
    groups = defaultdict(list)
    for item in mapped:
        key = (item['trial'], item['case'], int(item['index']))
        raw = raw_index.pop(key)
        assert all(item[k] == raw[k] for k in ('kernel_name', 'grid', 'block'))
        assert float(item['pct_peak_ncu']) == float(raw['pct_peak'])
        assert float(item['ncu_duration_us']) == float(raw['ncu_duration_us'])
        assert float(item['bf16_tensor_ops']) == float(raw['bf16_tensor_ops'])
        groups[(int(item['batch']), int(item['repeat']), item['case'], item['trial'])].append(dict(
            index=int(item['index']), layer=int(item['layer']), stage=item['stage'],
            kernel_name=item['kernel_name'], grid=item['grid'], block=item['block'],
            ncu_duration_us=float(raw['ncu_duration_us']), pct_peak_ncu=float(raw['pct_peak']),
            bf16_tensor_ops=float(raw['bf16_tensor_ops'])))
    assert not raw_index and len(groups) == 24
    forwards = []
    positive = 0
    for (batch, repeat, case, trial), kernels in sorted(groups.items()):
        kernels.sort(key=lambda x: x['index'])
        assert [k['index'] for k in kernels] == list(range(1, len(kernels) + 1))
        assert {k['layer'] for k in kernels} == set(range(29))
        last_layer = 0
        for k in kernels:
            assert k['ncu_duration_us'] > 0 and k['pct_peak_ncu'] >= 0
            if k['layer']:
                assert k['layer'] >= last_layer
                last_layer = k['layer']
            if k['bf16_tensor_ops'] == 0:
                assert k['pct_peak_ncu'] == 0
            else:
                positive += 1
        for layer in range(1, 29):
            stages = [k['stage'] for k in kernels if k['layer'] == layer and k['bf16_tensor_ops'] > 0]
            assert sorted(stages) == sorted(['QKV', 'Attention', 'Attn output', 'MLP up', 'MLP down'])
        forwards.append(dict(batch=batch, repeat=repeat, case=case, trial=trial,
            weighted_positive_kernel_pct=weighted(kernels),
            cumulative_kernel_ms=sum(k['ncu_duration_us'] for k in kernels) / 1000,
            kernels=kernels))
    assert positive == 3360
    data = dict(method=dict(metric='sm__ops_path_tensor_src_bf16_dst_fp32.sum.pct_of_peak_sustained_elapsed',
        y='NCU direct percent of sustained peak; per-kernel average',
        x='Cumulative NCU kernel duration; no gaps; not a wall-clock timeline',
        representative_repeat=3, zoom_layer=14,
        mapping='Phase11 inferred layers and operator categories; no NSYS duration used',
        summary='Within each forward, duration-weighted mean over positive BF16 Tensor-op kernels; three-repeat median',
        source_hashes={str(p.relative_to(root)): sha(p) for p in (raw_path, map_path)}),
        verification=dict(passed=True, forwards=24, kernels=7464, positive_tensor_kernels=3360,
            repeats=[1, 2, 3], batches=[10, 250], raw_values_exactly_matched=True,
            layer_sequences_checked=True), forwards=forwards)
    (HERE / 'plot-data.json').write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    return data


def summary(data):
    rows = []
    for batch in (10, 250):
        for case, _ in CASES:
            captures = [f for f in data['forwards'] if f['batch'] == batch and f['case'] == case]
            assert len(captures) == 3
            for stage in ('ALL_POSITIVE', *STAGES):
                values = []
                for f in captures:
                    kernels = [k for k in f['kernels'] if k['bf16_tensor_ops'] > 0 and (stage == 'ALL_POSITIVE' or k['stage'] == stage)]
                    if kernels:
                        values.append(weighted(kernels))
                if values:
                    rows.append(dict(batch=batch, case=case, stage=stage, n=len(values),
                        median_pct=statistics.median(values), mean_pct=statistics.mean(values),
                        sample_sd_pct=statistics.stdev(values) if len(values) > 1 else '',
                        min_pct=min(values), max_pct=max(values)))
    with (HERE / 'utilization-summary.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def intervals(kernels):
    elapsed = 0.0
    out = []
    for kernel in kernels:
        end = elapsed + kernel['ncu_duration_us'] / 1000
        out.append((elapsed, end, kernel))
        elapsed = end
    return out


def draw(ax, segments, origin=0, focus=False):
    lines, colors = [], []
    for lo, hi, kernel in segments:
        a, b = lo - origin, hi - origin
        color = STAGES[kernel['stage']][0]
        if kernel['bf16_tensor_ops'] > 0:
            lines.append([(a, kernel['pct_peak_ncu']), (b, kernel['pct_peak_ncu'])])
            colors.append(color)
            ax.broken_barh([(a, b-a)], (-6, 3.3), facecolors=color, linewidth=0)
        else:
            ax.broken_barh([(a, b-a)], (-6, 3.3), facecolors='#D8DEE6',
                edgecolors='#AAB3BF', hatch='///', linewidth=.2)
    ax.add_collection(LineCollection(lines, colors=colors, linewidths=1.65 if focus else .8))
    ax.set_ylim(-8, 60)
    ax.set_yticks((0, 10, 20, 30, 40, 50, 60))
    ax.set_xlim(segments[0][0] - origin, segments[-1][1] - origin)
    ax.grid(axis='y', color='#E0E6ED', linewidth=.6)
    ax.axhline(0, color='#B8C1CD', linewidth=.6)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_axisbelow(True)
    ax.set_ylabel('BF16 Tensor throughput\n(% of sustained peak)', fontsize=9)
    ax.tick_params(labelsize=8)
    if focus:
        for lo, hi, kernel in segments:
            if kernel['bf16_tensor_ops'] > 0:
                label = STAGES[kernel['stage']][1]
                label = {'Attn output': 'Attn\noutput', 'MLP up': 'MLP\nup', 'MLP down': 'MLP\ndown'}.get(label, label)
                ax.annotate(label, ((lo + hi)/2-origin, kernel['pct_peak_ncu']),
                    xytext=(0, 6), textcoords='offset points', ha='center', va='bottom',
                    color=STAGES[kernel['stage']][0], fontsize=8, fontweight='medium')


def plot(data, batch):
    fig, axes = plt.subplots(4, 2, figsize=(17, 12.5), gridspec_kw={'width_ratios': [1.65, 1]})
    fig.patch.set_facecolor('#FFFFFF')
    fig.subplots_adjust(left=.065, right=.982, bottom=.105, top=.865, hspace=.65, wspace=.23)
    fig.suptitle(f'BF16 Tensor utilization across 28 model layers · batch {batch}',
        x=.065, y=.975, ha='left', fontsize=21, weight='bold', color='#172D46')
    fig.text(.065, .944, 'Qwen2.5-7B · RTX 4090 · BF16 · eager · fixed repeat 3 · direct NCU metrics',
        fontsize=11, color='#526579')
    handles = [Line2D([], [], color=color, linewidth=2, label=label) for name, (color, label) in STAGES.items() if name != 'Other']
    handles.append(Patch(facecolor='#D8DEE6', edgecolor='#AAB3BF', hatch='///', label='No BF16 Tensor ops (other GPU work)'))
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.058, .924), ncol=6,
        frameon=False, fontsize=9, handlelength=1.8, columnspacing=1.7)
    for i, (case, label) in enumerate(CASES):
        f = next(f for f in data['forwards'] if f['batch'] == batch and f['repeat'] == 3 and f['case'] == case)
        all_segments = intervals(f['kernels'])
        selected = [s for s in all_segments if s[2]['layer'] == 14]
        ax, zoom = axes[i]
        draw(ax, all_segments)
        ax.set_title(f'{label}   |   Tensor-kernel mean {f["weighted_positive_kernel_pct"]:.2f}%',
            loc='left', fontsize=11, fontweight='bold', pad=23, color='#263E57')
        ax.set_xlabel('Cumulative NCU kernel duration (ms; gaps excluded)', fontsize=9)
        starts = []
        for layer in range(1, 29):
            seg = [s for s in all_segments if s[2]['layer'] == layer]
            lo, hi = seg[0][0], seg[-1][1]
            starts.append((lo, hi, layer))
            if layer % 2 == 0:
                ax.axvspan(lo, hi, color='#EDF1F6', alpha=.45, zorder=-2)
            ax.axvline(lo, color='#B5C1CF', linewidth=.4, alpha=.8)
        ax.axvspan(selected[0][0], selected[-1][1], color='#F2D982', alpha=.25, zorder=-1)
        ticks = [x for x in starts if x[2] in (1, 4, 7, 10, 14, 18, 21, 24, 28)]
        top = ax.secondary_xaxis('top')
        top.set_xticks([(lo + hi)/2 for lo, hi, _ in ticks], [str(layer) for _, _, layer in ticks])
        top.tick_params(labelsize=8, length=0, pad=3)
        top.spines['top'].set_visible(False)
        draw(zoom, selected, selected[0][0], focus=True)
        zoom.set_title('Layer 14 · operator detail', loc='left', fontsize=11,
            fontweight='bold', pad=23, color='#263E57')
        zoom.set_xlabel('Cumulative NCU kernel duration within layer (ms)', fontsize=9)
    fig.text(.065, .061, 'Left upper ticks show inferred layer numbers. Gold shading selects layer 14. Bottom strips show kernel categories.',
        fontsize=9, color='#526579')
    fig.text(.065, .040, 'Each horizontal segment is one kernel average. Durations are concatenated NCU measurements; inter-kernel gaps are excluded.',
        fontsize=9, color='#526579')
    fig.text(.065, .019, 'BF16 Tensor arithmetic only. Grey strips indicate zero operations on this path, not GPU idle time. No within-kernel time resolution.',
        fontsize=9, color='#526579')
    for ext in ('png', 'svg', 'pdf'):
        fig.savefig(HERE / f'layer-aligned-b{batch}.{ext}', dpi=190, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refresh-snapshot', action='store_true')
    args = parser.parse_args()
    data = audit_snapshot() if args.refresh_snapshot else json.loads((HERE / 'plot-data.json').read_text())
    assert data['verification']['passed']
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'svg.fonttype': 'none', 'pdf.fonttype': 42,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#AEBCCA',
        'text.color': '#263E57', 'axes.labelcolor': '#40576C', 'xtick.color': '#526579', 'ytick.color': '#526579'})
    summary(data)
    for batch in (10, 250):
        plot(data, batch)
    verification = dict(data['verification'], plotted_repeat=3, zoom_layer=14,
        plots=['layer-aligned-b10', 'layer-aligned-b250'], formats=['png', 'svg', 'pdf'],
        direct_metric_only=True, nsys_duration_used=False)
    (HERE / 'verification.json').write_text(json.dumps(verification, indent=2) + '\n')
    print(json.dumps(verification, indent=2))


if __name__ == '__main__':
    main()
