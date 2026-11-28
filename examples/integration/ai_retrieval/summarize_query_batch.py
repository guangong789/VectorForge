"""Summarize raw JSONL from workload CELL --query-batch as CSV."""

import argparse
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path


SERIAL_MODES = {"serial_a", "serial_b"}
WORKER_PREFIXES = {"s0": "workers_", "s1": "s1_workers_", "s2": "s2_workers_"}


def percentile(values, fraction):
    return sorted(values)[math.ceil(fraction * len(values)) - 1]


def integer(row, field, minimum=0):
    value = row.get(field)
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}")
    return value


def mode_policy(mode):
    if mode in SERIAL_MODES:
        return "serial"
    for policy, prefix in WORKER_PREFIXES.items():
        if mode.startswith(prefix):
            return policy
    raise ValueError(f"invalid benchmark mode {mode!r}")


def mode_budget(mode):
    policy = mode_policy(mode)
    if policy == "serial":
        return 1
    suffix = mode.removeprefix(WORKER_PREFIXES[policy])
    if not suffix.isascii() or not suffix.isdecimal() or suffix.startswith("0"):
        raise ValueError(f"invalid benchmark mode {mode!r}")
    return int(suffix)


def validate_sample(row, requests, budget, effective, started, request_order):
    duration = integer(row, "duration_ns", 1)
    integer(row, "result_capacity_bytes")
    if integer(row, "request_count", 1) != requests:
        raise ValueError("request_count differs from the configuration")
    if (integer(row, "requested_workers", 1), integer(row, "effective_workers", 1),
            integer(row, "started_workers")) != (budget, effective, started):
        raise ValueError("inconsistent worker metadata")
    queries = row.get("queries")
    if not isinstance(queries, list) or len(queries) != requests:
        raise ValueError("query sample count differs from the configuration")
    indices = set()
    for query in queries:
        if not isinstance(query, dict):
            raise ValueError("query sample must be an object")
        index = integer(query, "index")
        if index >= requests or index in indices:
            raise ValueError("invalid or duplicate request index")
        indices.add(index)
        if request_order is not None and integer(query, "request_id") != request_order[index]:
            raise ValueError(f"request_id differs from workload order at index {index}")
        assignment = integer(query, "assignment_ns")
        service = integer(query, "service_ns")
        completion = integer(query, "completion_ns")
        # Separate casts to nanoseconds can truncate each component on a finer clock.
        if completion > duration or completion - assignment - service not in (0, 1):
            raise ValueError(f"inconsistent query timing at request {index}")


def validate_order(config, requests):
    order = config.get("request_order")
    name = config.get("workload_order")
    if (not isinstance(order, list) or len(order) != requests or
            any(type(index) is not int or not 0 <= index < requests for index in order) or
            len(set(order)) != requests):
        raise ValueError("request_order must be a complete permutation")
    if config["mixed"]:
        if requests % 2 or name not in ("light-first", "heavy-first", "alternating", "shuffled"):
            raise ValueError("invalid mixed workload_order")
    elif name != "original":
        raise ValueError("invalid uniform workload_order")
    original = list(range(requests))
    half = requests // 2
    if name in ("original", "light-first") and order != original:
        raise ValueError("request_order differs from workload_order")
    if name == "heavy-first" and order != original[half:] + original[:half]:
        raise ValueError("request_order differs from workload_order")
    if name == "alternating" and order != [index for pair in zip(original[:half], original[half:]) for index in pair]:
        raise ValueError("request_order differs from workload_order")
    return order


def validate_diagnostic(row, requests, effective, policy):
    assignments = row.get("worker_by_request")
    service = row.get("worker_service_ns")
    if (not isinstance(assignments, list) or len(assignments) != requests or
            any(type(worker) is not int or not 0 <= worker < effective for worker in assignments)):
        raise ValueError("invalid diagnostic worker assignment")
    if not isinstance(service, list) or len(service) != effective or any(type(ns) is not int or ns < 0 for ns in service):
        raise ValueError("invalid diagnostic worker service time")
    if policy in ("serial", "s0"):
        width, remainder = divmod(requests, effective)
        expected = [worker for worker in range(effective) for _ in range(width + (worker < remainder))]
        if assignments != expected:
            raise ValueError("diagnostic assignment violates contiguous partitioning")
    if policy == "s1" and assignments != [index % effective for index in range(requests)]:
        raise ValueError("diagnostic assignment violates cyclic partitioning")


def validate_records(records):
    config = None
    diagnostics = {}
    modes = defaultdict(list)
    for row in records:
        if not isinstance(row, dict):
            raise ValueError("benchmark record must be an object")
        kind = row.get("record")
        if kind == "batch_config":
            if config is not None:
                raise ValueError("duplicate batch configuration")
            config = row
        elif kind in ("batch_sample", "batch_diagnostic"):
            mode = row.get("mode")
            if not isinstance(mode, str):
                raise ValueError("benchmark mode must be a string")
            if kind == "batch_sample":
                modes[mode].append(row)
            else:
                if mode in diagnostics:
                    raise ValueError(f"{mode} has duplicate diagnostics")
                diagnostics[mode] = row
        elif kind != "batch_phases":
            raise ValueError(f"unknown benchmark record {kind!r}")

    if config is None or not isinstance(config.get("cell"), str) or type(config.get("mixed")) is not bool:
        raise ValueError("missing or invalid batch configuration")
    requests = integer(config, "requests", 1)
    measured_rounds = integer(config, "measured_rounds", 1)
    policies = config.get("policies", ["s0"])
    request_order = None
    if "policies" in config:
        if (not isinstance(policies, list) or any(not isinstance(policy, str) or policy not in WORKER_PREFIXES for policy in policies)
                or len(set(policies)) != len(policies) or "s0" not in policies or "worker_budgets" not in config):
            raise ValueError("invalid or incomplete scheduling policy manifest")
        request_order = validate_order(config, requests)
    expected_modes = SERIAL_MODES
    if "worker_budgets" in config:
        budgets = config["worker_budgets"]
        if (not isinstance(budgets, list) or any(type(budget) is not int or budget <= 0 for budget in budgets)
                or len(set(budgets)) != len(budgets)):
            raise ValueError("worker_budgets must contain unique positive integers")
        expected_modes = SERIAL_MODES | {f"{WORKER_PREFIXES[policy]}{budget}" for policy in policies for budget in budgets}
    if modes.keys() != diagnostics.keys() or not expected_modes <= modes.keys():
        raise ValueError("benchmark modes or diagnostics are incomplete")
    if "worker_budgets" in config and modes.keys() != expected_modes:
        raise ValueError("unexpected mode outside the configured worker budgets")

    peaks = {}
    for mode, samples in modes.items():
        policy = mode_policy(mode)
        if policy != "serial" and policy not in policies:
            raise ValueError(f"{mode} policy is missing from the manifest")
        budget = mode_budget(mode)
        effective = min(requests, budget)
        started = 0 if mode in SERIAL_MODES else effective
        diagnostic = diagnostics[mode]
        peaks[mode] = integer(diagnostic, "observed_peak_queries", 1)
        if peaks[mode] > effective:
            raise ValueError(f"{mode} diagnostic peak exceeds effective workers")
        if request_order is not None:
            if diagnostic.get("policy") != policy:
                raise ValueError(f"{mode} diagnostic has inconsistent policy")
            validate_diagnostic(diagnostic, requests, effective, policy)
        rounds = {integer(row, "round") for row in samples}
        if len(samples) != measured_rounds or len(rounds) != measured_rounds or max(rounds) >= measured_rounds:
            raise ValueError(f"{mode} has missing, duplicate or out-of-range rounds")
        for row in samples:
            try:
                if request_order is not None and row.get("policy") != policy:
                    raise ValueError("inconsistent scheduling policy")
                validate_sample(row, requests, budget, effective, started, request_order)
            except ValueError as error:
                raise ValueError(f"{mode} round {row['round']}: {error}") from error
    return config, modes, peaks


def summarize(path):
    try:
        with path.open(encoding="utf-8") as stream:
            config, modes, peaks = validate_records(json.loads(line) for line in stream)
    except (OSError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error

    ordered_modes = ["serial_a", "serial_b"] + sorted(
        peaks.keys() - SERIAL_MODES, key=lambda mode: (mode_budget(mode), mode_policy(mode))
    )
    baseline = {row["round"]: row["duration_ns"] for row in modes["serial_a"]}
    serial_median = statistics.median(baseline.values())
    medians = {mode: statistics.median(row["duration_ns"] for row in samples) for mode, samples in modes.items()}
    for mode in ordered_modes:
        samples = modes[mode]
        batch_median = medians[mode]
        ratios = [row["duration_ns"] / baseline[row["round"]] for row in samples]
        queries = [query for row in samples for query in row["queries"]]
        completion = [query["completion_ns"] for query in queries]
        service = [query["service_ns"] for query in queries]
        assignment = [query["assignment_ns"] for query in queries]
        effective = samples[0]["effective_workers"]
        scaling = serial_median / batch_median
        summary = {
            "file": path.name, "cell": config["cell"], "mixed": config["mixed"], "mode": mode,
            "batches": len(samples), "queries": len(queries), "effective_workers": effective,
            "started_workers": samples[0]["started_workers"], "peak_diagnostic": peaks[mode],
            "median_batch_ms": batch_median / 1e6, "queries_per_s": config["requests"] * 1e9 / batch_median,
            "scaling": scaling, "efficiency": scaling / effective,
            "paired_duration_ratio_median": statistics.median(ratios),
            "paired_duration_ratio_min": min(ratios), "paired_duration_ratio_max": max(ratios),
            "completion_p50_ms": percentile(completion, 0.50) / 1e6,
            "completion_p95_ms": percentile(completion, 0.95) / 1e6,
            "service_p50_ms": percentile(service, 0.50) / 1e6,
            "service_p95_ms": percentile(service, 0.95) / 1e6,
            "assignment_p95_ms": percentile(assignment, 0.95) / 1e6,
            "max_result_capacity_bytes": max(row["result_capacity_bytes"] for row in samples),
        }
        if "policies" in config:
            policy = mode_policy(mode)
            s0_median = medians[f"workers_{mode_budget(mode)}"] if policy != "serial" else None
            summary.update(policy=policy, workload_order=config["workload_order"], requests=config["requests"],
                           requested_workers=samples[0]["requested_workers"],
                           assignment_p50_ms=percentile(assignment, 0.50) / 1e6,
                           speedup_vs_s0=None if s0_median is None else s0_median / batch_median,
                           improvement_vs_s0_pct=None if s0_median is None else 100 * (1 - batch_median / s0_median))
        yield summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", nargs="+", type=Path)
    try:
        rows = [row for path in parser.parse_args().samples for row in summarize(path)]
    except ValueError as error:
        parser.error(str(error))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
