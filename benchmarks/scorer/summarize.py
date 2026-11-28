#!/usr/bin/env python3
"""Paired scorer timings, keeping each confirmation process separate."""

import csv
import statistics
import sys
from collections import defaultdict


MODES = ("V0", "V1", "V2", "V3-P1", "V3-P2", "V3-P3")
RATIOS = (("V1", "V0"), ("V2", "V1"), ("V2", "V0"), ("V3-P1", "V2"), ("V3-P2", "V2"), ("V3-P2", "V0"))


def read_runs(path):
    with open(path, newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if None in row or None in row.values():
                raise ValueError(f"{path}: malformed sample")
            yield row


def summarize(paths):
    runs = defaultdict(list)
    identities = {}
    for path in paths:
        for row in read_runs(path):
            cell = row["cell"]
            fingerprint = tuple(row[key] for key in ("data_fingerprint", "window_fingerprint", "result_fingerprint"))
            if identities.setdefault(cell, fingerprint) != fingerprint:
                raise ValueError(f"{path}: {cell} reference/input fingerprint changed across runs")
            runs[path, cell, row["run"]].append(row)
    if not runs:
        raise ValueError("no scorer samples")

    sample_fields = {"round", "position", "mode", "elapsed_ns"}
    for (path, _, _), rows in runs.items():
        meta = {key: value for key, value in rows[0].items() if key not in sample_fields}
        rounds = defaultdict(dict)
        for row in rows:
            if any(row[key] != value for key, value in meta.items()):
                raise ValueError(f"{path}: inconsistent metadata")
            current = rounds[int(row["round"])]
            if row["mode"] not in MODES or row["mode"] in current or int(row["elapsed_ns"]) <= 0:
                raise ValueError(f"{path}: invalid or duplicate measurement")
            current[row["mode"]] = (int(row["position"]), int(row["elapsed_ns"]))
        if sorted(rounds) != list(range(int(meta["iterations"]))) or any(
            set(samples) != set(MODES) or {sample[0] for sample in samples.values()} != set(range(len(MODES)))
            for samples in rounds.values()
        ):
            raise ValueError(f"{path}: incomplete paired rounds")

        times = {mode: [samples[mode][1] for samples in rounds.values()] for mode in MODES}
        ratios = {}
        for mode, baseline in RATIOS:
            values = [new / old for new, old in zip(times[mode], times[baseline])]
            ratios[f"{mode}/{baseline}_median"] = statistics.median(values)
            ratios[f"{mode}/{baseline}_min"] = min(values)
            ratios[f"{mode}/{baseline}_max"] = max(values)
        for mode, samples in times.items():
            count = int(meta["packed_candidates"] if mode == "V3-P3" else meta["candidates"]) * int(meta["repeats"])
            median = statistics.median(samples)
            yield {
                "file": path, **meta, "mode": mode, "records_per_sample": count,
                "median_ms": median / 1e6, "min_ms": min(samples) / 1e6, "max_ms": max(samples) / 1e6,
                "ns_per_record": median / count, "records_per_second": count * 1e9 / median, **ratios,
            }


if __name__ == "__main__":
    try:
        summaries = list(summarize(sys.argv[1:]))
        writer = csv.DictWriter(sys.stdout, fieldnames=summaries[0])
        writer.writeheader()
        writer.writerows(summaries)
    except (ValueError, KeyError, ZeroDivisionError) as error:
        sys.exit(f"scorer summary: {error}")
