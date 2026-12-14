#!/usr/bin/env python3
"""Export selected NCU kernel counters from a Phase13 report.

Run inside the analysis container after stopping the profiled server.  The
original .ncu-rep is retained; this CSV is a compact index for cross matching
with the prior NSYS model forward traces.
"""
import csv
import json
from pathlib import Path
import re
import subprocess
import sys

NCU = '/usr/local/cuda-12.9/nsight-compute-2025.2.1/ncu'
REPORT = '/evidence/ncu/phase13-e2-complete.ncu-rep'
OUTPUT = Path('/evidence/ncu/kernels.csv')
META = Path('/evidence/ncu/export-verification.json')
COUNTER = 'sm__ops_path_tensor_src_bf16_dst_fp32.sum'
RANGE_COLUMN = 'thread Domain:Push/Pop_Range:PL_Type:PL_Value:CLR_Type:Color:Msg_Type:Msg'
PATTERN = re.compile(r'P13_FORWARD\|([^|]+)\|(decode|prefill)\|(\d+)')


def main():
    assert Path(REPORT).is_file()
    assert not OUTPUT.exists() and not META.exists()
    command = [NCU, '--import', REPORT, '--page', 'raw', '--csv']
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, bufsize=1024 * 1024)
    counts = {}
    try:
        reader = csv.DictReader(process.stdout)
        required = ['ID', 'Kernel Name', 'Grid Size', 'Block Size', RANGE_COLUMN,
                    'gpu__time_duration.sum', COUNTER,
                    COUNTER + '.per_second',
                    COUNTER + '.pct_of_peak_sustained_elapsed']
        assert all(field in reader.fieldnames for field in required), reader.fieldnames
        columns = ['trial', 'kind', 'range_index', 'kernel_index', 'ncu_id',
                   'kernel_name', 'grid', 'block', 'ncu_duration_us',
                   'bf16_tensor_ops', 'bf16_ops_per_ns', 'pct_peak']
        with OUTPUT.open('x', newline='') as target:
            writer = csv.DictWriter(target, fieldnames=columns)
            writer.writeheader()
            unit = next(reader)
            duration_unit = unit['gpu__time_duration.sum']
            duration_to_us = {'ns': 0.001, 'us': 1, 'ms': 1000}.get(duration_unit)
            assert duration_to_us is not None, duration_unit
            assert unit[COUNTER + '.per_second'] == '1/ns'
            for item in reader:
                match = PATTERN.search(item[RANGE_COLUMN])
                if not match:
                    raise ValueError('missing P13_FORWARD range for kernel ' + item['ID'])
                trial, kind, index = match.groups()
                key = (trial, int(index))
                counts[key] = counts.get(key, 0) + 1
                writer.writerow(dict(trial=trial, kind=kind, range_index=int(index),
                    kernel_index=counts[key], ncu_id=item['ID'],
                    kernel_name=item['Kernel Name'], grid=item['Grid Size'],
                    block=item['Block Size'],
                    ncu_duration_us=float(item['gpu__time_duration.sum']) * duration_to_us,
                    bf16_tensor_ops=item[COUNTER],
                    bf16_ops_per_ns=item[COUNTER + '.per_second'],
                    pct_peak=item[COUNTER + '.pct_of_peak_sustained_elapsed']))
        stderr = process.stderr.read()
        rc = process.wait()
        if rc:
            raise RuntimeError('NCU import failed: ' + stderr[-2000:])
        META.write_text(json.dumps(dict(report=REPORT, rows=sum(counts.values()),
            ranges=len(counts), range_counts={f'{trial}|{index}': n
                for (trial, index), n in counts.items()},
            units=dict(source_duration=duration_unit, exported_duration='us',
                       ops='BF16 Tensor math ops', rate='ops/ns',
                       pct_peak='NCU sustained peak for BF16 Tensor ops'),
            export_command=command, passed=True), indent=2) + '\n')
        print(META.read_text())
    except BaseException:
        process.kill()
        process.wait()
        raise


if __name__ == '__main__':
    main()
