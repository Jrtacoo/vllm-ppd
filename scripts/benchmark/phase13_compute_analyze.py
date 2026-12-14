#!/usr/bin/env python3
"""Validate Phase13 E2 NCU kernels against Phase11 NSYS forwards; quantify BF16 ceiling."""
import csv
import json
import math
from pathlib import Path
import re
import statistics as st

ROOT = Path(__file__).resolve().parents[2]
E = ROOT / 'artifacts/phase13-experiment2-compute'
N = E / 'runtime/ncu/kernels.csv'
W = E / 'runtime/worker'
M = ROOT / 'artifacts/phase11-resource-timeline-evidence/nsight-layer-analysis/kernel-mapping.json'
OUT = E / 'analysis'
CASES = ('decode_only', 'append_prefill', 'full_chunk_1', 'full_chunk_2')


def load_trials():
    trials = []
    for part in ('final-r1', 'final-r23'):
        path = E / 'runtime/client' / part / 'trials.jsonl'
        trials.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
    assert len(trials) == 18
    assert all(all(t['checks'].values()) for t in trials)
    return trials


def triple(value):
    return [int(x.strip()) for x in value.strip('()').split(',')]


def short(name):
    for token in ('Kernel2', 'flash_fwd_splitkv_combine_kernel',
                  'flash_fwd_splitkv_kernel', 'rotary_embedding_kernel',
                  'reshape_and_cache_flash_kernel', 'fused_add_rms_norm_kernel',
                  'rms_norm_kernel', 'act_and_mul_kernel', 'elementwise_kernel',
                  'vectorized_gather_kernel', 'unrolled_elementwise_kernel'):
        if token in name:
            return token
    return name.split('<')[0].split('::')[-1].strip()


def main():
    assert not OUT.exists()
    trials = load_trials()
    mapping = json.loads(M.read_text())
    old = {(x['batch'], x['repeat'], x['case']): x for x in mapping['forwards']
           if x['batch'] in (10, 250) and x['repeat'] in (1, 2, 3)}
    assert len(old) == 24
    by_range = {}
    with N.open(newline='') as handle:
        for row in csv.DictReader(handle):
            key = (row['trial'], int(row['range_index']))
            by_range.setdefault(key, []).append(row)
    assert len(by_range) == 24, len(by_range)
    detail = []
    forward = []
    for t in trials:
        trial = t['trial']; batch = t['batch_size']; repeat = t['repeat']
        worker = json.loads((W / (trial + '.json')).read_text())
        ranges = worker['ranges']
        expected_count = 2 if t['scenario'] == 'full_prefill' else 1
        assert len(ranges) == expected_count
        for capture in ranges:
            index = capture['index']
            case = (f'full_chunk_{index}' if t['scenario'] == 'full_prefill'
                    else t['scenario'])
            reference = old[(batch, repeat, case)]
            measured = by_range[(trial, index)]
            body = [k for k in reference['kernels']
                    if k['start_ns'] >= reference['body']['start_ns']
                    and k['end_ns'] <= reference['body']['end_ns']]
            assert len(measured) == len(body), (trial, case, len(measured), len(body))
            if case.startswith('full_chunk'):
                assert sum(capture['scheduled_tokens'].values()) == reference['prefill_tokens']
            elif case == 'append_prefill':
                assert sum(capture['scheduled_tokens'].values()) == 128
            else:
                assert len(capture['scheduled_tokens']) == batch
                assert set(capture['scheduled_tokens'].values()) == {1}
            mismatches = []
            total_ops = 0
            tensor_ns = 0
            ideal_ns = 0
            positive = 0
            for j, (ncu, nsys) in enumerate(zip(measured, body), 1):
                name_match = short(ncu['kernel_name']) == short(nsys['name'])
                grid_match = triple(ncu['grid']) == nsys['grid']
                block_match = triple(ncu['block']) == nsys['block']
                if not (name_match and grid_match and block_match):
                    mismatches.append(dict(index=j, ncu_name=short(ncu['kernel_name']),
                        nsys_name=short(nsys['name']), ncu_grid=ncu['grid'],
                        nsys_grid=nsys['grid'], ncu_block=ncu['block'],
                        nsys_block=nsys['block']))
                ops = float(ncu['bf16_tensor_ops'] or 0)
                ncu_us = float(ncu['ncu_duration_us'])
                normal_ns = nsys['end_ns'] - nsys['start_ns']
                pct = float(ncu['pct_peak'] or 0)
                rate = float(ncu['bf16_ops_per_ns'] or 0)
                peak = rate / (pct / 100) if pct > 0 else 0
                if ops > 0:
                    assert pct > 0 and peak > 0
                    positive += 1
                    total_ops += ops
                    tensor_ns += normal_ns
                    ideal_ns += ops / peak
                detail.append(dict(trial=trial, batch=batch, repeat=repeat, case=case,
                    index=j, kernel_name=ncu['kernel_name'], stage=nsys['stage'],
                    layer=nsys['layer'], grid=ncu['grid'], block=ncu['block'],
                    ncu_duration_us=ncu_us, normal_duration_us=normal_ns / 1000,
                    bf16_tensor_ops=ops, bf16_ops_per_ns_ncu=rate,
                    pct_peak_ncu=pct, peak_ops_per_ns_ncu=peak,
                    ideal_duration_us=ops / peak / 1000 if ops else 0))
            assert not mismatches, (trial, case, mismatches[:10])
            body_ns = reference['body_ms'] * 1e6
            execute_ns = reference['execute_ms'] * 1e6
            body_kernel_ns = sum(k['end_ns'] - k['start_ns'] for k in body)
            assert tensor_ns <= body_kernel_ns <= body_ns + 1e4
            assert ideal_ns <= tensor_ns * 1.05, (trial, case, ideal_ns, tensor_ns)
            saving_ns = max(0, tensor_ns - ideal_ns)
            forward.append(dict(trial=trial, batch=batch, repeat=repeat, case=case,
                prefill_tokens=reference['prefill_tokens'], ncu_kernels=len(measured),
                tensor_kernels=positive, bf16_tensor_ops=total_ops,
                bf16_tensor_tflops_normal=total_ops / tensor_ns * 1e-3 if tensor_ns else 0,
                bf16_tensor_tflops_execute=total_ops / execute_ns * 1e-3,
                execute_ms=execute_ns / 1e6, body_ms=body_ns / 1e6,
                tensor_kernel_ms=tensor_ns / 1e6,
                other_kernel_ms=(body_kernel_ns - tensor_ns) / 1e6,
                body_gap_ms=(body_ns - body_kernel_ns) / 1e6,
                outside_body_ms=(execute_ns - body_ns) / 1e6,
                ideal_tensor_ms=ideal_ns / 1e6,
                tensor_efficiency_pct=100 * ideal_ns / tensor_ns if tensor_ns else 0,
                upper_saving_ms=saving_ns / 1e6,
                upper_speedup=execute_ns / (execute_ns - saving_ns)))
    assert len(forward) == 24
    OUT.mkdir(parents=True)
    def write_csv(name, data):
        with (OUT / name).open('x', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0]))
            writer.writeheader(); writer.writerows(data)
    write_csv('kernel-matched.csv', detail)
    write_csv('forward-summary.csv', forward)
    groups = []
    numeric = ('bf16_tensor_ops', 'bf16_tensor_tflops_normal',
               'bf16_tensor_tflops_execute', 'execute_ms', 'body_ms',
               'tensor_kernel_ms', 'other_kernel_ms', 'body_gap_ms',
               'outside_body_ms', 'ideal_tensor_ms', 'tensor_efficiency_pct',
               'upper_saving_ms', 'upper_speedup')
    for batch in (10, 250):
        for case in CASES:
            subset = [x for x in forward if x['batch'] == batch and x['case'] == case]
            assert len(subset) == 3
            row = dict(batch=batch, case=case, n=3)
            for key in numeric:
                values = [x[key] for x in subset]
                row[key + '_mean'] = st.mean(values)
                row[key + '_sd'] = st.stdev(values)
                row[key + '_median'] = st.median(values)
                row[key + '_min'] = min(values)
                row[key + '_max'] = max(values)
            groups.append(row)
    write_csv('condition-summary.csv', groups)
    (OUT / 'verification.json').write_text(json.dumps(dict(passed=True,
        trials=18, matched_forwards=24, matched_kernels=len(detail),
        source_ncu='runtime/ncu/phase13-e2-complete.ncu-rep',
        source_nsys=str(M.relative_to(ROOT)),
        matching='Exact kernel order, normalized kernel name, grid and block dimensions; token counts checked',
        method='NCU BF16 Tensor math ops / per-kernel sustained peak gives ideal Tensor time. Normal kernel and forward durations are from independent Phase11 NSYS traces with matched workload shape. Other kernel time and gaps held fixed.',
        limitations=['BF16 Tensor math ops exclude other arithmetic pathways',
            'Ideal peak is a hardware counter reference and is not a realizable model end-to-end speedup',
            'NCU replay timings are excluded from latency calculations',
            'Matched normal-time traces are earlier Phase11 runs, not simultaneous with NCU']),
        indent=2) + '\n')
    print(json.dumps(groups, indent=2))


if __name__ == '__main__':
    main()
