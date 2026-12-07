"""Offline analysis tests with synthetic cases and saved benchmark regression checks."""
import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest

from src.error_analysis import (
    analyze_record, analyze_saved_runs, compare_cases, fingerprint, write_analysis,
)

ROOT = Path(__file__).resolve().parents[1]


class ErrorAnalysisTests(unittest.TestCase):
    def test_fingerprints_ignore_checkout_line_endings_but_not_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            lf, crlf, changed = (Path(tmp) / name for name in ("lf.txt", "crlf.txt", "changed.txt"))
            lf.write_bytes(b"one\ntwo\n")
            crlf.write_bytes(b"\xef\xbb\xbfone\r\ntwo\r\n")
            changed.write_bytes(b"one\nthree\n")
            self.assertEqual(fingerprint(lf), fingerprint(crlf))
            self.assertNotEqual(fingerprint(lf), fingerprint(changed))

    def setUp(self):
        self.gold = dict(requirement_id="1", requirement_text="Record risks", clause_id="1.1",
                         label="Partial", rationale="Reporting is missing")
        self.corpus = {"1.1": {"requirement": "Record and report risks."},
                       "1.2": {"requirement": "Record risks."}}
        self.config = {"pipeline": "baseline", "model": "test"}
        self.record = dict(requirement_id="1", requirement_text="Record risks",
                           retrieved_clause_ids=["1.1", "1.2"], error=None,
                           verdict=dict(verdict="Meets", clause_id="1.1", evidence="Record and report risks.",
                                        rationale="Records are sufficient", missing_elements=[]))

    def analyze(self, record=None):
        return analyze_record("run_001", self.config, self.gold, record or self.record, self.corpus)

    def test_grounded_false_approval_is_not_evidence_failure(self):
        case = self.analyze()
        self.assertIn("false_approval", case["flags"])
        self.assertTrue(case["retrieval_success"])
        self.assertTrue(case["citation_in_retrieved"])
        self.assertEqual(case["evidence_check"], "source_text_match")
        self.assertNotIn("missing_evidence", case["flags"])

    def test_correct_verdict_can_still_have_reference_mismatch(self):
        self.record["verdict"].update(verdict="Partial", clause_id="1.2", evidence="Record risks.")
        case = self.analyze()
        self.assertNotIn("verdict_disagreement", case["flags"])
        self.assertIn("reference_clause_mismatch", case["flags"])
        self.assertNotIn("ungrounded_citation", case["flags"])

    def test_invalid_is_not_accepted_missing_evidence_or_a_fabricated_verdict(self):
        self.record.update(verdict=None, retrieved_clause_ids=[], error="Agent finished without a validated assessment")
        case = self.analyze()
        self.assertEqual(case["model_verdict"], "INVALID")
        self.assertIn("invalid_output", case["flags"])
        self.assertIn("empty_retrieval", case["flags"])
        self.assertNotIn("missing_evidence", case["flags"])
        self.assertNotIn("reference_clause_mismatch", case["flags"])

    def test_evidence_and_citation_checks_are_independent(self):
        for changes, expected in [({"evidence": ""}, "missing_evidence"),
                                  ({"evidence": "The requirement seems fine"}, "evidence_text_mismatch"),
                                  ({"clause_id": "9.9"}, "unknown_citation"),
                                  ({"clause_id": ""}, "missing_citation")]:
            with self.subTest(changes=changes):
                record = copy.deepcopy(self.record)
                record["verdict"].update(changes)
                self.assertIn(expected, self.analyze(record)["flags"])
        self.record["retrieved_clause_ids"] = ["1.2"]
        self.assertIn("ungrounded_citation", self.analyze()["flags"])

    def test_whitespace_and_case_normalization(self):
        self.record["verdict"]["evidence"] = " RECORD  AND\nREPORT RISKS. "
        self.assertEqual(self.analyze()["evidence_check"], "source_text_match")

    def test_mismatched_text_unknown_labels_and_malformed_retrieval_rejected(self):
        for changes in [dict(requirement_text="Another requirement"), dict(retrieved_clause_ids="1.1"),
                        dict(verdict={"verdict": "Maybe"})]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.analyze({**self.record, **changes})

    def test_pairing_and_duplicate_configs(self):
        baseline = self.analyze()
        agent = {**baseline, "run": "run_002", "pipeline": "agent", "model_verdict": "Partial"}
        result = compare_cases([agent, baseline])
        self.assertEqual(result[0]["outcome"], "agent_corrects_baseline")
        self.assertEqual(compare_cases([baseline]), [])
        with self.assertRaises(ValueError):
            compare_cases([baseline, baseline, agent])

    def make_fixture(self, tmp):
        root = Path(tmp)
        bench, corpus = root / "benchmark.csv", root / "corpus.csv"
        for path, rows in [(bench, [self.gold]), (corpus, [dict(clause=k, **v) for k, v in self.corpus.items()])]:
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        runs = root / "runs"
        run = runs / "run_001"
        run.mkdir(parents=True)
        (run / "config.json").write_text(json.dumps(self.config), encoding="utf-8")
        (run / "audit_records.json").write_text(json.dumps([self.record]), encoding="utf-8")
        return runs, bench, corpus

    def test_duplicate_ids_and_partial_runs_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs, bench, corpus = self.make_fixture(tmp)
            audits = runs / "run_001/audit_records.json"
            for records in [[self.record, self.record], [{**self.record, "requirement_id": "2"}]]:
                audits.write_text(json.dumps(records), encoding="utf-8")
                with self.assertRaises(ValueError):
                    analyze_saved_runs(runs, bench, corpus)

    def test_saved_prediction_csv_is_cross_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs, bench, corpus = self.make_fixture(tmp)
            path = runs / "run_001/predictions.csv"
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=[
                    "requirement_id", "requirement_text", "pred_verdict", "pred_clause"])
                writer.writeheader()
                writer.writerow(dict(requirement_id="1", requirement_text="Record risks",
                                     pred_verdict="Gap", pred_clause="1.1"))
            with self.assertRaisesRegex(ValueError, "prediction/audit mismatch"):
                analyze_saved_runs(runs, bench, corpus)

    def test_notes_hashes_output_safety_and_csv_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs, bench, corpus = self.make_fixture(tmp)
            cases, comparison, summary = analyze_saved_runs(runs, bench, corpus)
            notes = Path(tmp) / "notes.json"
            entry = dict(run="run_001", requirement_id="1", review_tags="compound_obligation",
                         observation="Reporting omitted", hypothesis="Topic overlap", improvement="Check each element")
            notes.write_text(json.dumps(dict(source_sha256=summary["input_sha256"], cases=[entry])), encoding="utf-8")
            cases, comparison, summary = analyze_saved_runs(runs, bench, corpus, notes)
            self.assertEqual(summary["reviewed_examples"], 1)
            out = Path(tmp) / "new"
            write_analysis(out, cases, comparison, summary)
            with (out / "review_queue.csv").open(encoding="utf-8", newline="") as handle:
                row = next(csv.DictReader(handle))
            self.assertEqual(row["observation"], "Reporting omitted")
            self.assertIn("Possible explanation: Topic overlap", (out / "report.md").read_text(encoding="utf-8"))
            original = fingerprint(out / "report.md")
            with self.assertRaises(FileExistsError):
                write_analysis(out, cases, comparison, summary)
            self.assertEqual(fingerprint(out / "report.md"), original)
            for protected in [ROOT / "results/october/new-analysis", ROOT / "data/new-analysis"]:
                with self.assertRaises(ValueError):
                    write_analysis(protected, cases, comparison, summary)
            self.record["verdict"]["rationale"] = "Changed source"
            (runs / "run_001/audit_records.json").write_text(json.dumps([self.record]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Review notes do not match"):
                analyze_saved_runs(runs, bench, corpus, notes)

    def test_saved_model_comparison_regression(self):
        cases, comparison, summary = analyze_saved_runs(
            ROOT / "results/runs/model-comparison-20261205", ROOT / "data/npr7150_ground_truth_benchmark.csv",
            ROOT / "data/npr-7150-2d-requirements_fixed.csv")
        self.assertEqual(len(cases), 400)
        self.assertEqual(len(comparison), 200)
        self.assertEqual([v["incorrect"] for v in summary["runs"].values()], [14, 29, 13, 13, 11, 16, 16, 19])
        self.assertEqual(summary["runs"]["run_002"]["flags"]["invalid_output"], 23)
        self.assertEqual(summary["runs"]["run_006"]["flags"]["invalid_output"], 5)
        self.assertEqual(summary["comparison"]["qwen3.5:4b"]["agent_corrects_baseline"], 3)
        self.assertTrue(all(v["flags"]["missing_evidence"] == 0 for v in summary["runs"].values()))
        self.assertEqual(sum(bool(c["flags"]) for c in cases), 173)
        for run, values in summary["runs"].items():
            path = ROOT / "results/runs/model-comparison-20261205" / run / "metrics.json"
            published = json.loads(path.read_text(encoding="utf-8"))
            self.assertAlmostEqual(1 - values["incorrect"] / values["n"], published["verdict_accuracy"])
            self.assertAlmostEqual(values["accepted"] / values["n"], published["schema_valid_rate"])


if __name__ == "__main__":
    unittest.main()
