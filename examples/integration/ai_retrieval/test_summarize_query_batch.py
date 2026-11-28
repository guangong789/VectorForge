import json
from copy import deepcopy
import tempfile
import unittest
from pathlib import Path

from summarize_query_batch import summarize, validate_records


def evidence():
    rows = [{"record": "batch_config", "cell": "fixture", "mixed": False, "requests": 2,
             "measured_rounds": 2, "worker_budgets": [4]}]
    for mode, budget, effective, started in (("serial_a", 1, 1, 0), ("serial_b", 1, 1, 0), ("workers_4", 4, 2, 2)):
        for round_index in range(2):
            rows.append({"record": "batch_sample", "mode": mode, "round": round_index,
                         "duration_ns": (round_index + 1) * (50 if started else 100),
                         "request_count": 2, "requested_workers": budget, "effective_workers": effective,
                         "started_workers": started, "result_capacity_bytes": 128,
                         "queries": [{"index": 0, "assignment_ns": 10, "service_ns": 15, "completion_ns": 25},
                                     {"index": 1, "assignment_ns": 20, "service_ns": 15, "completion_ns": 35}]})
        rows.append({"record": "batch_diagnostic", "mode": mode, "observed_peak_queries": effective})
    return rows


def policy_evidence():
    rows = evidence()
    rows[0].update(policies=["s0", "s1", "s2"], mixed=True, workload_order="heavy-first", request_order=[1, 0])
    alternatives = []
    for row in rows[1:]:
        baseline = row["mode"] == "workers_4"
        row["policy"] = "s0" if baseline else "serial"
        if row["record"] == "batch_sample":
            for query in row["queries"]:
                query["request_id"] = 1 - query["index"]
        else:
            row.update(worker_by_request=[0, 1] if baseline else [0, 0], worker_service_ns=[15, 15] if baseline else [30])
        if baseline:
            for policy in ("s1", "s2"):
                alternative = deepcopy(row)
                alternative.update(mode=f"{policy}_workers_4", policy=policy)
                if alternative["record"] == "batch_sample" and policy == "s1":
                    alternative["duration_ns"] = alternative["duration_ns"] * 4 // 5
                if alternative["record"] == "batch_diagnostic" and policy == "s2":
                    alternative.update(worker_by_request=[1, 1], worker_service_ns=[0, 30], observed_peak_queries=1)
                alternatives.append(alternative)
    return rows + alternatives


class SummaryValidation(unittest.TestCase):
    def test_policy_summary_keeps_serial_and_same_budget_references_distinct(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "policies.jsonl"
            path.write_text("\n".join(map(json.dumps, policy_evidence())), encoding="utf-8")
            summary = {row["mode"]: row for row in summarize(path)}
        cyclic = summary["s1_workers_4"]
        self.assertEqual(cyclic["policy"], "s1")
        self.assertEqual(cyclic["workload_order"], "heavy-first")
        self.assertEqual(cyclic["scaling"], 2.5)
        self.assertEqual(cyclic["speedup_vs_s0"], 1.25)
        self.assertAlmostEqual(cyclic["improvement_vs_s0_pct"], 20)
        self.assertIsNone(summary["serial_a"]["speedup_vs_s0"])

    def test_entire_policy_budget_group_and_duplicate_samples(self):
        rows = policy_evidence()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            validate_records([row for row in rows if row.get("mode") != "s2_workers_4"])
        sample = next(row for row in rows if row.get("mode") == "s2_workers_4" and row["record"] == "batch_sample")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_records(rows + [sample])
        sample["policy"] = "s1"
        with self.assertRaisesRegex(ValueError, "inconsistent scheduling policy"):
            validate_records(rows)

    def test_request_identity_and_worker_diagnostics(self):
        rows = policy_evidence()
        rows[0]["request_order"] = [0, 1]
        with self.assertRaisesRegex(ValueError, "differs from workload_order"):
            validate_records(rows)
        rows = policy_evidence()
        rows[1]["queries"][0]["request_id"] = 0
        with self.assertRaisesRegex(ValueError, "request_id differs"):
            validate_records(rows)
        rows = policy_evidence()
        diagnostic = next(row for row in rows if row.get("mode") == "s1_workers_4" and row["record"] == "batch_diagnostic")
        diagnostic["worker_by_request"] = [1, 0]
        with self.assertRaisesRegex(ValueError, "violates cyclic partitioning"):
            validate_records(rows)

    def test_observed_and_manifest_modes_produce_same_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.jsonl"
            rows = evidence()
            path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            result = list(summarize(path))
            self.assertEqual([row["mode"] for row in result], ["serial_a", "serial_b", "workers_4"])
            self.assertEqual(result[2]["scaling"], 2.0)
            self.assertEqual(result[2]["efficiency"], 1.0)
            self.assertEqual(result[2]["completion_p95_ms"], 35 / 1e6)
            self.assertEqual(result[2]["queries"], 4)
            del rows[0]["worker_budgets"]
            path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            self.assertEqual(list(summarize(path)), result)

    def test_malformed_batch_metadata(self):
        for field, value, message in (
            ("round", 0, "duplicate"),
            ("round", 2, "out-of-range"),
            ("duration_ns", 0, "duration_ns"),
            ("duration_ns", True, "duration_ns"),
            ("request_count", 1, "request_count"),
            ("requested_workers", 2, "worker metadata"),
            ("effective_workers", 2, "worker metadata"),
            ("started_workers", 1, "worker metadata"),
            ("queries", [], "query sample count"),
        ):
            with self.subTest(field=field, value=value):
                rows = evidence()
                rows[2][field] = value
                with self.assertRaisesRegex(ValueError, message):
                    validate_records(rows)

    def test_malformed_query_samples(self):
        for index, field, value, message in (
            (1, "index", 0, "duplicate request index"),
            (1, "index", 2, "invalid or duplicate request index"),
            (0, "assignment_ns", -1, "assignment_ns"),
            (0, "service_ns", -1, "service_ns"),
            (0, "completion_ns", -1, "completion_ns"),
            (0, "completion_ns", 27, "inconsistent query timing"),
        ):
            with self.subTest(field=field, value=value):
                rows = evidence()
                rows[1]["queries"][index][field] = value
                with self.assertRaisesRegex(ValueError, message):
                    validate_records(rows)
        rows = evidence()
        rows[1]["queries"][0].update(service_ns=100, completion_ns=110)
        with self.assertRaisesRegex(ValueError, "inconsistent query timing"):
            validate_records(rows)

    def test_missing_modes_and_diagnostics(self):
        rows = evidence()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            validate_records([row for row in rows if row.get("mode") != "workers_4"])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            validate_records(rows[:-1])
        with self.assertRaisesRegex(ValueError, "duplicate diagnostics"):
            validate_records(rows + [rows[-1]])
        for peak, message in ((0, "observed_peak_queries"), (3, "exceeds effective workers")):
            rows[-1]["observed_peak_queries"] = peak
            with self.assertRaisesRegex(ValueError, message):
                validate_records(rows)


if __name__ == "__main__":
    unittest.main()
