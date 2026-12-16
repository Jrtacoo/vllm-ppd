#!/usr/bin/env python3
"""Plot Phase13 experiment2 Nsight Systems sampled GPU metrics.

Default mode is standalone and reads plot-data.json. Use --refresh-snapshot to
extract the read-only Nsight SQLite captures stored under artifacts/.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import sqlite3
import statistics
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
ARTIFACT = ROOT / "artifacts/phase13-experiment2-resource-timeseries"
SNAPSHOT = HERE / "plot-data.json"
SUMMARY = HERE / "capture-summary.csv"
METRIC_SUMMARY = HERE / "metric-summary.csv"
VERIFY = HERE / "verification.json"

METRICS = [
    ("SM Issue [Throughput %]", "SM Issue", "% of peak throughput", True),
    ("Tensor Active [Throughput %]", "Tensor Active", "% of peak throughput", True),
    ("Compute Warps in Flight [Throughput %]", "Compute Warps in Flight", "% of peak throughput", True),
    ("SMs Active [Throughput %]", "SMs Active", "% of peak throughput", True),
    ("DRAM Read Bandwidth [Throughput %]", "DRAM read bandwidth", "% of peak throughput", True),
    ("DRAM Write Bandwidth [Throughput %]", "DRAM write bandwidth", "% of peak throughput", True),
]
COLORS = {
    ("decode_only", 0): "#1769aa",
    ("append_prefill", 0): "#009688",
    ("full_prefill", 1): "#e76f51",
    ("full_prefill", 2): "#f4a261",
}
LABELS = {
    ("decode_only", 0): "Decode only",
    ("append_prefill", 0): "Append prefill",
    ("full_prefill", 1): "Full prefill chunk 1",
    ("full_prefill", 2): "Full prefill chunk 2",
}


def extract_snapshot():
    run = json.loads((ARTIFACT / "runtime/client/formal-nsys/run.json").read_text())
    schedule = run["schedule"]
    captures = []
    report_files = sorted((ARTIFACT / "runtime/nsys").glob("phase13-e2-resource.*.sqlite"),
                          key=lambda p: int(p.stem.rsplit(".", 1)[1]))
    expected = []
    for cell in schedule:
        trial = (f"phase13-e2-resource-nsys-b{cell['batch_size']}-r{cell['repeat']}-"
                 f"{cell['regime']}-{cell['scenario']}")
        worker = json.loads((ARTIFACT / "worker" / f"{trial}.json").read_text())
        assert worker["trial"] == trial
        for info in sorted(worker["ranges"], key=lambda x: x["index"]):
            expected.append((cell, trial, info))
    assert len(report_files) == len(expected) == 8, (len(report_files), len(expected))

    report_checks = []
    for report_path, (cell, trial, info) in zip(report_files, expected):
        conn = sqlite3.connect(f"file:{report_path.resolve()}?mode=ro", uri=True)
        metric_ids = dict(conn.execute(
            "SELECT metricName, metricId FROM TARGET_INFO_GPU_METRICS"))
        missing = [name for name, *_ in METRICS if name not in metric_ids]
        if missing:
            raise ValueError(f"{report_path.name} missing metrics {missing}")
        series = {}
        for name, _, _, is_pct in METRICS:
            rows = conn.execute(
                "SELECT timestamp, value FROM GPU_METRICS WHERE metricId=? ORDER BY timestamp",
                (metric_ids[name],)).fetchall()
            a = np.asarray(rows, dtype=np.float64)
            if len(a) < 100 or not np.all(np.diff(a[:, 0]) > 0):
                raise ValueError(f"Invalid sample sequence: {report_path.name} {name}")
            series[name] = a
        ts = series[METRICS[0][0]][:, 0].astype(np.int64)
        for name, *_ in METRICS[1:]:
            if not np.array_equal(ts, series[name][:, 0].astype(np.int64)):
                raise ValueError(f"Metric timestamps differ in {report_path.name}")
        gaps = np.diff(ts)
        median_gap = int(statistics.median(gaps))
        max_gap = int(max(gaps))
        if not 95_000 <= median_gap <= 105_000 or max_gap > 150_000:
            raise ValueError(f"Unexpected sample cadence in {report_path.name}: {median_gap}, {max_gap}")
        if "DIAGNOSTIC_EVENT" in {r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}:
            diagnostics = conn.execute(
                "SELECT timestamp, severity, text FROM DIAGNOSTIC_EVENT ORDER BY timestamp").fetchall()
        else:
            diagnostics = []
        bad = [d for d in diagnostics if d[1] >= 3 or any(
            token in d[2].lower() for token in ("overflow", "dropped", "missing gpu", "insufficient"))]
        if bad:
            raise ValueError(f"NSYS diagnostics in {report_path.name}: {bad[:3]}")

        kernel_bounds = conn.execute(
            "SELECT MIN(start), MAX(end), COUNT(*), SUM(end-start) FROM CUPTI_ACTIVITY_KIND_KERNEL"
        ).fetchone()
        if not kernel_bounds[0] or not kernel_bounds[1] or kernel_bounds[2] < 20:
            raise ValueError(f"No complete forward kernel range in {report_path.name}: {kernel_bounds}")
        lo, hi = int(kernel_bounds[0]), int(kernel_bounds[1])
        sample_starts = np.concatenate(([ts[0] - median_gap], ts[:-1])).astype(np.int64)
        sample_ends = ts
        clipped_starts = np.maximum(sample_starts, lo)
        clipped_ends = np.minimum(sample_ends, hi)
        weights = np.maximum(0, clipped_ends - clipped_starts)
        coverage = float(weights.sum() / (hi - lo))
        if coverage < 0.98:
            raise ValueError(f"Incomplete GPU metric coverage in {report_path.name}: {coverage:.3f}")

        record = dict(batch=int(cell["batch_size"]), repeat=int(cell["repeat"]),
                      scenario=cell["scenario"], trial=trial, chunk=int(info["index"]),
                      capture_kind=info["kind"], report=report_path.name,
                      kernel_count=int(kernel_bounds[2]), kernel_span_ms=(hi-lo)/1e6,
                      kernel_busy_sum_ms=float(kernel_bounds[3])/1e6,
                      sample_count=len(ts), median_interval_ns=median_gap,
                      max_interval_ns=max_gap, max_gap_over_150us=int(np.sum(gaps > 150_000)),
                      metric_kernel_coverage=coverage, diagnostics=diagnostics,
                      metrics={})
        for name, _, _, is_pct in METRICS:
            values = series[name][:, 1]
            if is_pct and (np.nanmin(values) < 0 or np.nanmax(values) > 100):
                raise ValueError(f"Out-of-range percentage in {report_path.name} {name}")
            intervals = []
            for a, b, value in zip(clipped_starts, clipped_ends, values):
                if b <= a:
                    continue
                intervals.append([float((a-lo)/1e6), float((b-lo)/1e6), float(value)])
            record["metrics"][name] = intervals
        captures.append(record)
        report_checks.append(dict(report=report_path.name, trial=trial, batch=record["batch"],
                                  scenario=record["scenario"], chunk=record["chunk"],
                                  sample_count=len(ts), median_interval_ns=median_gap,
                                  max_interval_ns=max_gap, kernel_count=record["kernel_count"],
                                  kernel_span_ms=record["kernel_span_ms"],
                                  kernel_busy_sum_ms=record["kernel_busy_sum_ms"],
                                  coverage=coverage, diagnostics=diagnostics))
        conn.close()

    data = dict(version=1,
        source="Nsight Systems 2025.1.3 GPU metrics, AD10x metric set, 10 kHz sampling",
        mapping_method="Capture reports follow the client schedule. Every selected forward brackets one cudaProfilerStart/Stop range. Full prefill contributes two reports, one per scheduler chunk.",
        metric_definitions=[dict(name=n, label=l, unit=u, is_percentage=p) for n,l,u,p in METRICS],
        workload=dict(model="Qwen2.5-7B-Instruct BF16", vllm="0.13.0+ppd.local",
                      background="independent 256 history + 32 new, 128 output",
                      interferer="2048 history + 128 new, 1 output",
                      max_num_batched_tokens=2048, max_num_seqs=251,
                      prefix_cache_reset="before each trial", repeats=1,
                      batches=[10,250]),
        captures=captures)
    SNAPSHOT.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n")
    VERIFY.write_text(json.dumps(dict(passed=True, method="Nsight Systems 10 kHz metric sampling, no kernel replay",
        requested_metrics=[x[0] for x in METRICS], capture_count=len(captures),
        forward_captures=report_checks, nsys_overhead_context="Current GPU metrics are per-device samples. The alltoallv_perf process remained present, but pre-run and post-run idle checks showed 0% GPU, SM and memory utilization. Concurrent GPU activity during the selected captures cannot be attributed per process by these counters.",
        limitations=["SM Issue, Tensor Active, SMs Active, and DRAM bandwidth are Nsight Systems activity/throughput indicators, not total GPU FLOP utilization.",
                     "No L2 bandwidth or per-precision FLOP/s series is available in the selected AD10x metric set.",
                     "One repetition per workload condition. Full prefill chunk 1 and chunk 2 are separate captures." ]), ensure_ascii=False, indent=2) + "\n")
    write_summary(report_checks)
    return data


def write_summary(rows):
    fields = ["report", "trial", "batch", "scenario", "chunk", "sample_count",
              "median_interval_ns", "max_interval_ns", "kernel_count", "kernel_span_ms",
              "kernel_busy_sum_ms", "coverage"]
    with SUMMARY.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows([{k: row[k] for k in fields} for row in rows])


def draw(data):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .22})
    columns = [
        (("decode_only", 0), "Decode only"),
        (("append_prefill", 0), "Append prefill"),
        (("full_prefill", 1), "Full prefill · chunk 1"),
        (("full_prefill", 2), "Full prefill · chunk 2"),
    ]
    for batch in (10, 250):
        fig, axes = plt.subplots(6, 4, figsize=(17.2, 13.6), sharey="row",
                                 constrained_layout=False)
        fig.subplots_adjust(top=.91, bottom=.105, left=.12, right=.985,
                            hspace=.32, wspace=.12)
        fig.suptitle(f"Phase 13 Experiment 2 · GPU activity timeline · batch={batch}",
                     fontsize=14, fontweight="bold", y=.975)
        subset = [c for c in data["captures"] if c["batch"] == batch]
        global_subset = data["captures"]
        for col, (key, title) in enumerate(columns):
            axes[0, col].set_title(title, fontsize=9.5, fontweight="semibold", pad=8)
            capture = next((c for c in subset if
                            (c["scenario"], c["chunk"] if c["scenario"] == "full_prefill" else 0) == key), None)
            for row, (metric_name, label, unit, is_pct) in enumerate(METRICS):
                ax = axes[row, col]
                if capture is not None:
                    intervals = capture["metrics"][metric_name]
                    if intervals:
                        starts = np.asarray([x[0] for x in intervals])
                        ends = np.asarray([x[1] for x in intervals])
                        vals = np.asarray([x[2] for x in intervals])
                        edges = np.concatenate((starts[:1], ends))
                        color = COLORS[key]
                        ax.stairs(vals, edges, color=color, linewidth=1.0, baseline=None)
                        ax.text(.98, .94, f"{capture['kernel_count']} kernels · "
                                f"{capture['kernel_span_ms']:.1f} ms",
                                transform=ax.transAxes, ha="right", va="top",
                                fontsize=6.5, color="#555555")
                if col == 0:
                    ax.set_ylabel(f"{label}\n{unit}", fontsize=7.5)
                if row == 5:
                    ax.set_xlabel("ms from first GPU kernel", fontsize=7)
                ax.set_xlim(left=0)
                values = [v for cap in global_subset for a,b,v in cap["metrics"][metric_name]]
                peak = max(values) if values else 1
                ax.set_ylim(0, max(1, int(np.ceil(peak / 10.0) * 10)))
        fig.text(.12, .025,
                 "Nsight Systems AD10x samples at 10 kHz. Separate x-scales show each forward at its own duration. "
                 "Percentages describe individual hardware activity/throughput indicators, not total GPU FLOP utilization. "
                 "Device-wide metrics may include concurrent GPU work.",
                 fontsize=7.3, color="#555555")
        stem = HERE / f"gpu-metrics-b{batch}"
        fig.savefig(stem.with_suffix(".png"), dpi=240, facecolor="white")
        fig.savefig(stem.with_suffix(".svg"), facecolor="white")
        fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
        plt.close(fig)

def write_metric_summary(data):
    fields = ["batch", "scenario", "chunk", "trial"]
    for name, _, _, _ in METRICS:
        fields.extend([name + "_duration_weighted_mean_pct", name + "_max_pct"])
    with METRIC_SUMMARY.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for c in data["captures"]:
            row = {"batch": c["batch"], "scenario": c["scenario"],
                   "chunk": c["chunk"], "trial": c["trial"]}
            for name, _, _, _ in METRICS:
                iv = c["metrics"][name]
                total = sum(b-a for a,b,_ in iv)
                row[name + "_duration_weighted_mean_pct"] = sum((b-a)*v for a,b,v in iv) / total
                row[name + "_max_pct"] = max(v for _,_,v in iv)
            writer.writerow(row)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--refresh-snapshot", action="store_true",
                   help="Extract checked metric samples from the original read-only SQLite reports")
    args = p.parse_args()
    if args.refresh_snapshot:
        data = extract_snapshot()
    else:
        data = json.loads(SNAPSHOT.read_text())
    draw(data)
    write_metric_summary(data)
    print(json.dumps({"captures": len(data["captures"]), "images": [
        str(HERE / "gpu-metrics-b10.png"), str(HERE / "gpu-metrics-b250.png")]}))

if __name__ == "__main__":
    main()
