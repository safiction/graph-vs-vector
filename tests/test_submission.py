"""Offline submission reconstruction and input-integrity contracts."""
import copy
import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_final_report as report


class SubmissionContracts(unittest.TestCase):
    def inputs(self):
        import csv
        evidence = ROOT / "reports/final/evidence"
        labels = report.read_jsonl(evidence / "fact_labels.jsonl.gz")
        index = report.read_jsonl(evidence / "answer_index.jsonl")
        with (evidence / "measurements.csv").open(encoding="utf-8", newline="") as handle:
            measurements = list(csv.DictReader(handle))
        return labels, index, measurements

    def test_frozen_inputs_are_complete_and_balanced(self):
        facts, measurements = report.validate_inputs(*self.inputs())
        self.assertEqual(len(facts), 160)
        self.assertEqual(sum(map(len, facts.values())), 1296)
        self.assertEqual(set(facts), set(measurements))

    def test_duplicate_and_missing_fact_rows_are_rejected(self):
        labels, index, measurements = self.inputs()
        with self.assertRaisesRegex(ValueError, "Duplicate fact"):
            report.validate_inputs(labels + [labels[0]], index, measurements)
        with self.assertRaisesRegex(ValueError, "fact|Fact"):
            report.validate_inputs(labels[1:], index, measurements)

    def test_non_binary_and_unknown_labels_are_rejected(self):
        labels, index, measurements = self.inputs()
        changed = copy.deepcopy(labels)
        changed[0]["label"] = True
        with self.assertRaisesRegex(ValueError, "binary"):
            report.validate_inputs(changed, index, measurements)
        changed[0]["anonymous_answer_id"] = "unknown"
        with self.assertRaisesRegex(ValueError, "Unknown"):
            report.validate_inputs(changed, index, measurements)

    def test_duplicate_mapping_or_unpaired_measurements_are_rejected(self):
        labels, index, measurements = self.inputs()
        with self.assertRaisesRegex(ValueError, "Duplicate answer"):
            report.validate_inputs(labels, index + [index[0]], measurements)
        with self.assertRaisesRegex(ValueError, "160|pair|system"):
            report.validate_inputs(labels, index, measurements[:-1])

    def test_swapped_question_binding_is_rejected(self):
        labels, index, measurements = self.inputs()
        changed = copy.deepcopy(index)
        swaps = {"qst_0358": "qst_0365", "qst_0365": "qst_0358"}
        for row in changed:
            row["question_id"] = swaps.get(row["question_id"], row["question_id"])
        with self.assertRaisesRegex(ValueError, "binding"):
            report.validate_inputs(labels, changed, measurements)

    def test_evidence_hash_corruption_is_rejected(self):
        spec = importlib.util.spec_from_file_location("reproduce_results", ROOT / "scripts/reproduce_results.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "example").write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                module.verify_evidence(root, {"files": {"example": {"sha256": "0" * 64}}})

    def test_both_entry_points_refuse_to_overwrite_frozen_reports(self):
        reference = ROOT / "reports/final/per_question.csv"
        original = reference.read_bytes()
        for script in ("build_final_report.py", "reproduce_results.py"):
            for protected in (reference.parent, ROOT / "data/archive"):
                result = subprocess.run(
                    [sys.executable, str(ROOT / "scripts" / script), "--output", str(protected)],
                    cwd=ROOT, text=True, capture_output=True,
                )
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertIn("outside reports/", result.stderr)
                self.assertEqual(reference.read_bytes(), original)

    def test_symlink_outputs_cannot_overwrite_existing_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            sentinel = directory / "original.csv"
            sentinel.write_text("preserve original", encoding="utf-8")
            output = directory / "generated"
            output.mkdir()
            try:
                (output / "per_question.csv").symlink_to(sentinel)
            except (OSError, NotImplementedError):
                self.skipTest("OS does not allow symlink creation")
            for script in ("build_final_report.py", "reproduce_results.py"):
                result = subprocess.run(
                    [sys.executable, str(ROOT / "scripts" / script), "--output", str(output)],
                    cwd=ROOT, text=True, capture_output=True,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("symlink output", result.stderr)
                self.assertEqual(sentinel.read_text(encoding="utf-8"), "preserve original")

    def test_one_command_reproduces_the_committed_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run(
                [sys.executable, str(ROOT / "scripts/reproduce_results.py"), "--output", tmp],
                cwd=ROOT, text=True, capture_output=True,
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("MATCH", result.stdout)
        self.assertIn("160 answers / 1296 facts", result.stdout)


if __name__ == "__main__":
    unittest.main()
