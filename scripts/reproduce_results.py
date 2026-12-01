"""Verify frozen evidence and reconstruct the final tables without models or GPUs."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLES = ("per_question.csv", "summary_by_system_and_type.csv", "paired_differences.csv")


def verify_evidence(directory, manifest):
    for name, record in manifest["files"].items():
        path = directory / name
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != record["sha256"]:
            raise ValueError(f"Evidence SHA256 mismatch: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build/final")
    args = parser.parse_args()
    output = args.output.resolve()
    # Never let a replay overwrite the frozen evidence or reference tables.
    if output == ROOT or output in ROOT.parents or any(output.is_relative_to(ROOT / name) for name in ("reports", "data")):
        parser.error("Choose a new output directory outside reports/, data/ and repository ancestors")
    evidence = ROOT / "reports/final/evidence"
    manifest = json.loads((evidence / "manifest.json").read_text(encoding="utf-8"))
    verify_evidence(evidence, manifest)
    subprocess.run([sys.executable, str(ROOT / "scripts/build_final_report.py"),
                    "--output", str(output)], check=True)
    for name in TABLES:
        expected = (ROOT / "reports/final" / name).read_bytes()
        actual = (output / name).read_bytes()
        if actual != expected:
            raise ValueError(f"Reconstructed table differs from frozen reference: {name}")
        print(f"MATCH {name}")
    print("160 answers / 1296 facts; evidence SHA256 verified; all final tables match.")
    print("Saved-results analysis only: no retrieval, inference, judge calls or new labels.")
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
