#!/usr/bin/env python3
"""Summarize each complete-query run using within-round elapsed-time ratios."""

import csv
import statistics
import sys
from collections import defaultdict


CURRENT_MODES = ("production", "legacy")
HISTORICAL_MODES = ("F0", "F1", "F2")


def summarize(paths):
    runs = defaultdict(list)
    identities = {}
    modes = None
    for path in paths:
        with open(path, newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if not rows:
            raise ValueError(f"{path}: no query samples")
        observed = {row["mode"] for row in rows}
        if observed == set(CURRENT_MODES):
            file_modes = CURRENT_MODES
        elif observed == set(HISTORICAL_MODES):
            file_modes = HISTORICAL_MODES
        else:
            raise ValueError(f"{path}: incomplete or unknown set of execution modes")
        if modes is not None and modes != file_modes:
            raise ValueError("summarize M2.2 and post-integration predicate runs separately")
        modes = file_modes
        for row in rows:
            if None in row or None in row.values():
                raise ValueError(f"{path}: malformed query sample")
            settings = row["cell"], row["shape"]
            identity = tuple(row[key] for key in ("data_fingerprint", "result_fingerprint", "matches", "predicates"))
            if identities.setdefault(settings, identity) != identity:
                raise ValueError(f"{path}: dataset or result changed across processes")
            runs[(path, *settings, row["run"])].append(row)

    for (path, _, _, _), rows in runs.items():
        meta = {key: value for key, value in rows[0].items() if key not in {"round", "position", "mode", "elapsed_ns"}}
        rounds = defaultdict(dict)
        for row in rows:
            if any(row[key] != value for key, value in meta.items()):
                raise ValueError(f"{path}: inconsistent workload metadata")
            current = rounds[int(row["round"])]
            if row["mode"] not in modes or row["mode"] in current or int(row["elapsed_ns"]) <= 0:
                raise ValueError(f"{path}: invalid or duplicate sample")
            current[row["mode"]] = (int(row["position"]), int(row["elapsed_ns"]))
        if sorted(rounds) != list(range(int(meta["iterations"]))) or any(
            set(samples) != set(modes) or {value[0] for value in samples.values()} != set(range(len(modes)))
            for samples in rounds.values()
        ):
            raise ValueError(f"{path}: incomplete paired rounds")

        result = {"file": path, **meta}
        for mode in modes:
            values = [sample[mode][1] / 1000 for sample in rounds.values()]
            result[f"{mode}_median_us"] = statistics.median(values)
            result[f"{mode}_min_us"] = min(values)
            result[f"{mode}_max_us"] = max(values)
        ratios = (("production", "legacy"),) if modes == CURRENT_MODES else (("F1", "F0"), ("F2", "F1"), ("F2", "F0"))
        for new, old in ratios:
            values = [sample[new][1] / sample[old][1] for sample in rounds.values()]
            result[f"{new}/{old}_median"] = statistics.median(values)
            result[f"{new}/{old}_min"] = min(values)
            result[f"{new}/{old}_max"] = max(values)
        yield result


if __name__ == "__main__":
    try:
        summaries = list(summarize(sys.argv[1:]))
        if not summaries:
            raise ValueError("pass a primary or confirmation CSV")
        writer = csv.DictWriter(sys.stdout, fieldnames=summaries[0])
        writer.writeheader()
        writer.writerows(summaries)
    except (ValueError, KeyError) as error:
        sys.exit(f"predicate summary: {error}")
