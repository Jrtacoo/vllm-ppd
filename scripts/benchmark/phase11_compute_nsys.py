#!/usr/bin/env python3
"""Extract compute activity metrics from existing Phase11 Nsight Systems traces.

All Phase11 SQLite databases are opened read-only. Results are written to a new,
separate evidence directory so existing captures and figures remain untouched.
"""
import argparse
import bisect
import csv
import json
import sqlite3
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAPPING = ROOT / "artifacts/phase11-resource-timeline-evidence/nsight-layer-analysis/kernel-mapping.json"
DEFAULT_OUT = ROOT / "artifacts/phase11-compute-evidence/nsys-activity"
METRICS = {
    "sm_issue_pct": "SM Issue [Throughput %]",
    "tensor_active_pct": "Tensor Active [Throughput %]",
    "compute_warps_avg": "Compute Warps in Flight [Avg]",
}


def read_json(path):
    return json.loads(path.read_text())


def weighted_interval(samples, starts, ends, lo, hi):
    first = bisect.bisect_right(ends, lo)
    stop = bisect.bisect_left(starts, hi)
    covered = 0
    weighted_sum = 0.0
    for index in range(first, stop):
        overlap = max(0, min(ends[index], hi) - max(starts[index], lo))
        covered += overlap
        weighted_sum += samples[index] * overlap
    span = hi - lo
    if span <= 0 or covered < 0.999 * span:
        raise ValueError(f"incomplete sample coverage: {covered}/{span} ns")
    return weighted_sum / covered, covered, span


def extract_database(relative_path, cache):
    path = ROOT / relative_path
    if relative_path not in cache:
        connection = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)
        names = {name: metric_id for metric_id, name in connection.execute(
            "select metricId, metricName from TARGET_INFO_GPU_METRICS")}
        missing = [name for name in METRICS.values() if name not in names]
        if missing:
            connection.close()
            raise ValueError(f"{relative_path} missing GPU metrics: {missing}")
        values = {}
        timestamps = None
        for key, name in METRICS.items():
            rows = connection.execute(
                "select timestamp,value from GPU_METRICS where metricId=? order by timestamp",
                (names[name],)).fetchall()
            if len(rows) < 100 or any(rows[i][0] >= rows[i + 1][0] for i in range(len(rows) - 1)):
                connection.close()
                raise ValueError(f"invalid sample sequence in {relative_path}: {name}")
            if timestamps is None:
                timestamps = [int(row[0]) for row in rows]
            elif timestamps != [int(row[0]) for row in rows]:
                connection.close()
                raise ValueError(f"metric timestamps differ in {relative_path}")
            values[key] = [float(row[1]) for row in rows]
        deltas = [b - a for a, b in zip(timestamps, timestamps[1:])]
        median_interval = int(statistics.median(deltas))
        if not 95_000 <= median_interval <= 105_000 or max(deltas) > 150_000:
            connection.close()
            raise ValueError(f"unexpected metric cadence in {relative_path}")
        starts = [timestamps[0] - median_interval, *timestamps[:-1]]
        cache[relative_path] = (connection, timestamps, starts, values, median_interval)
    return cache[relative_path]


def summarize(rows, fields, group_fields):
    grouped = {}
    for row in rows:
        key = tuple(row[k] for k in group_fields)
        grouped.setdefault(key, []).append(row)
    out = []
    for key, items in sorted(grouped.items()):
        record = dict(zip(group_fields, key))
        record["n"] = len(items)
        for field in fields:
            values = [float(x[field]) for x in items]
            record[field + "_mean"] = statistics.mean(values)
            record[field + "_sd"] = statistics.stdev(values) if len(values) > 1 else 0.0
        out.append(record)
    return out


def write_csv(path, rows, fields):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    if not MAPPING.is_file():
        raise SystemExit(f"missing prior Phase11 mapping: {MAPPING}")
    args.output.mkdir(parents=True, exist_ok=False)

    mapping = read_json(MAPPING)
    cache = {}
    forward_rows, layer_rows, provenance = [], [], []
    try:
        for forward in mapping["forwards"]:
            db = forward["sqlite"]
            connection, timestamps, starts, values, interval = extract_database(db, cache)
            record = {k: forward[k] for k in ("trial", "batch", "repeat", "case", "step")}
            record.update(sqlite=db, execute_ms=forward["execute_ms"], body_ms=forward["body_ms"])
            for key, bounds in (("execute", forward["execute"]), ("body", forward["body"])):
                for metric, samples in values.items():
                    value, covered, span = weighted_interval(
                        samples, starts, timestamps, bounds["start_ns"], bounds["end_ns"])
                    record[f"{key}_{metric}"] = value
                    record[f"{key}_{metric}_coverage"] = covered / span
            forward_rows.append(record)
            for layer in forward["layers"]:
                row = {k: forward[k] for k in ("trial", "batch", "repeat", "case", "step")}
                row.update(layer=layer["layer"], span_ms=layer["span_ms"],
                           kernel_union_ms=layer["kernel_union_ms"])
                for metric, samples in values.items():
                    value, covered, span = weighted_interval(
                        samples, starts, timestamps, layer["start_ns"], layer["end_ns"])
                    row[metric] = value
                    row[metric + "_coverage"] = covered / span
                layer_rows.append(row)
        for rel, (connection, timestamps, starts, values, interval) in cache.items():
            provenance.append(dict(sqlite=rel, bytes=(ROOT / rel).stat().st_size,
                samples=len(timestamps), median_interval_ns=interval,
                max_interval_ns=max(b - a for a, b in zip(timestamps, timestamps[1:])),
                metrics=list(METRICS.values())))
            connection.close()
    except Exception:
        for connection, *_ in cache.values():
            try:
                connection.close()
            except Exception:
                pass
        raise

    if len(forward_rows) != 120 or len(layer_rows) != 3360 or len(provenance) != 90:
        raise ValueError(f"unexpected coverage: {len(forward_rows)} forwards, "
                         f"{len(layer_rows)} layers, {len(provenance)} databases")

    forward_fields = list(forward_rows[0])
    layer_fields = list(layer_rows[0])
    write_csv(args.output / "forward-compute-activity.csv", forward_rows, forward_fields)
    write_csv(args.output / "layer-compute-activity.csv", layer_rows, layer_fields)
    summary_fields = ["execute_sm_issue_pct", "execute_tensor_active_pct",
                      "execute_compute_warps_avg", "body_sm_issue_pct",
                      "body_tensor_active_pct", "body_compute_warps_avg"]
    grouped = summarize(forward_rows, summary_fields, ("batch", "case"))
    write_csv(args.output / "condition-summary.csv", grouped,
              ["batch", "case", "n"] + [x + suffix for x in summary_fields for suffix in ("_mean", "_sd")])
    (args.output / "provenance.json").write_text(json.dumps({
        "source_mapping": str(MAPPING.relative_to(ROOT)),
        "source_dbs": provenance,
        "forward_ranges": len(forward_rows),
        "inferred_layer_ranges": len(layer_rows),
        "metric_definitions": METRICS,
        "method": "Time weighted GPU metric samples over existing Phase11 execute, model body, and inferred layer intervals. These are hardware activity indicators, not FLOP/s or peak arithmetic utilization.",
        "passed": True,
    }, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "traces": len(provenance),
                      "forward_ranges": len(forward_rows), "layer_ranges": len(layer_rows),
                      "condition_rows": len(grouped), "passed": True}, indent=2))


if __name__ == "__main__":
    main()
