#!/usr/bin/env python3
"""Summarize the trusted Q1 stage study, keeping each process separate."""

import csv
import statistics
import sys
from collections import defaultdict


STAGES = ("validation", "filtering", "scoring", "heap", "sorting", "residual")
MODES = ("T0", "T1", "T2")
META = (
    "cell", "run", "n", "d", "k", "batch", "window", "matches",
    "predicate_evaluations_derived", "expected_windows", "seed", "fixture_fingerprint",
    "result_fingerprint", "warmups", "iterations", "clock_gap_ns", "trace_pair_ns",
    "provider", "clock", "fp", "compiler", "build", "flags", "cpu", "os", "environment", "utc",
)


def summarize(path):
    with open(path, newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    meta = {key: rows[0][key] for key in META}
    matcher = rows[0].get("matcher", "legacy")
    rounds = defaultdict(dict)
    for row in rows:
        if None in row or row.get("matcher", "legacy") != matcher or any(row[key] != value for key, value in meta.items()):
            raise ValueError(f"{path}: malformed row or inconsistent metadata")
        timings = rounds[int(row["round"])]
        if row["mode"] not in MODES or row["mode"] in timings or int(row["total_ns"]) <= 0:
            raise ValueError(f"{path}: invalid or duplicate sample")
        timings[row["mode"]] = row

    if sorted(rounds) != list(range(int(meta["iterations"]))):
        raise ValueError(f"{path}: missing or unexpected round")
    for timings in rounds.values():
        if set(timings) != set(MODES) or {int(row["position"]) for row in timings.values()} != {0, 1, 2}:
            raise ValueError(f"{path}: incomplete round")
        fields = [f"{stage}_ns" for stage in STAGES] + ["regions", "timer_calls", "classified_ns", "observed_windows"]
        if any(timings[mode][field] != "" for mode in ("T0", "T1") for field in fields):
            raise ValueError(f"{path}: unexpected control timings")
        active = timings["T2"]
        regions = int(active["regions"])
        windows = int(meta["expected_windows"])
        stage_values = [int(active[f"{stage}_ns"]) for stage in STAGES]
        if (min(stage_values) < 0 or sum(stage_values[:-1]) != int(active["classified_ns"]) or
                sum(stage_values) != int(active["total_ns"]) or int(active["observed_windows"]) != windows or
                regions != 3 * windows + 3 or int(active["timer_calls"]) != regions + 1):
            raise ValueError(f"{path}: inconsistent interval or window accounting")

    result = {"file": path, **meta, "matcher": matcher, "observed_windows": windows, "timer_calls": regions + 1}
    for mode in MODES:
        totals = [int(timings[mode]["total_ns"]) / 1000 for timings in rounds.values()]
        result[f"{mode}_median_us"] = statistics.median(totals)
        result[f"{mode}_min_us"] = min(totals)
        result[f"{mode}_max_us"] = max(totals)
    for test, baseline in [("T1", "T0"), ("T2", "T0"), ("T2", "T1")]:
        paired = [100 * (int(t[test]["total_ns"]) / int(t[baseline]["total_ns"]) - 1) for t in rounds.values()]
        result[f"{test}_vs_{baseline}_median_pct"] = statistics.median(paired)
        result[f"{test}_vs_{baseline}_min_pct"] = min(paired)
        result[f"{test}_vs_{baseline}_max_pct"] = max(paired)
    active = [t["T2"] for t in rounds.values()]
    for stage in STAGES:
        result[f"{stage}_median_us"] = statistics.median(int(row[f"{stage}_ns"]) / 1000 for row in active)
        result[f"{stage}_median_pct"] = statistics.median(
            100 * int(row[f"{stage}_ns"]) / int(row["total_ns"]) for row in active
        )
    result["classified_median_us"] = statistics.median(int(row["classified_ns"]) / 1000 for row in active)
    return result


def main(paths):
    if not paths:
        raise ValueError("pass one or more raw stage-study CSV files")
    summaries = [summarize(path) for path in paths]
    writer = csv.DictWriter(sys.stdout, fieldnames=summaries[0])
    writer.writeheader()
    writer.writerows(summaries)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (IndexError, KeyError, TypeError, ValueError) as error:
        sys.exit(f"stage summary: {error}")
