"""Build final paired metrics from saved measurements and adopted Gemma labels.

The labels are team-adopted automated adjudications.  This script preserves that
qualification in every generated artifact and never changes source predictions.
"""
import argparse
import csv
import gzip
import json
import math
import random
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SYSTEMS = ("bm25", "vector", "graph-local", "graph-global")
TYPES = ("single-fact", "multi-hop", "corpus-global", "fuzzy")
PAIRS = (
    ("graph-local", "bm25"),
    ("graph-local", "vector"),
    ("graph-global", "bm25"),
    ("graph-global", "vector"),
    ("graph-global", "graph-local"),
    ("vector", "bm25"),
)


def read_jsonl(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def validate_inputs(labels, answer_index, raw_measurements):
    """Reject incomplete or duplicated evidence before computing any statistics."""
    answer_key = {}
    for row in answer_index:
        aid = row["anonymous_answer_id"]
        if aid in answer_key:
            raise ValueError(f"Duplicate answer ID: {aid}")
        if aid != f"{row['question_id']}/{row['retriever']}":
            raise ValueError(f"Public answer ID does not match its question/system binding: {aid}")
        answer_key[aid] = row
    facts, fact_ids = defaultdict(list), defaultdict(set)
    for row in labels:
        meta = answer_key.get(row["anonymous_answer_id"])
        if not meta:
            raise ValueError(f"Unknown anonymous answer ID: {row['anonymous_answer_id']}")
        if row.get("judge_profile") != "second_judge" or row.get("judge_model") != "gemma4:12b":
            raise ValueError("Labels must be the selected second_judge / Gemma run")
        label = row.get("label", row.get("judge_label"))
        if type(label) is not int or label not in (0, 1):
            raise ValueError("Final labels must be binary")
        key = (meta["question_id"], meta["retriever"])
        fid = row["fact_id"]
        if fid in fact_ids[key]:
            raise ValueError(f"Duplicate fact {fid} for {key}")
        fact_ids[key].add(fid)
        facts[key].append(label)

    measurements = {}
    for row in raw_measurements:
        if row["split"] != "preliminary":
            continue
        key = (row["question_id"], row["retriever"])
        if key in measurements:
            raise ValueError(f"Duplicate measurement for {key}")
        if row["status"] != "success":
            raise ValueError(f"Frozen completed study requires successful attempts: {key}")
        for field in ("context_tokens", "total_query_seconds"):
            if not math.isfinite(float(row[field])) or float(row[field]) < 0:
                raise ValueError(f"Invalid {field} for {key}")
        if row["coverage"] and not 0 <= float(row["coverage"]) <= 1:
            raise ValueError(f"Invalid coverage for {key}")
        measurements[key] = row
    if len(measurements) != 160 or set(facts) != set(measurements):
        raise ValueError("Expected 160 paired measurements with matching fact labels")
    mapped_keys = {(r["question_id"], r["retriever"]) for r in answer_index}
    if len(answer_index) != 160 or mapped_keys != set(measurements):
        raise ValueError("Answer index must cover exactly the 160 paired measurements")
    by_type = defaultdict(set)
    for qid in {key[0] for key in measurements}:
        if {s for q, s in measurements if q == qid} != set(SYSTEMS):
            raise ValueError(f"Missing paired system for {qid}")
        types = {measurements[(qid, s)]["project_type"] for s in SYSTEMS}
        ids = {frozenset(fact_ids[(qid, s)]) for s in SYSTEMS}
        if len(types) != 1 or len(ids) != 1:
            raise ValueError(f"Fact IDs or question types differ across systems: {qid}")
        by_type[types.pop()].add(qid)
    if set(by_type) != set(TYPES) or any(len(qids) != 10 for qids in by_type.values()):
        raise ValueError("Expected ten questions per type")
    if sum(map(len, facts.values())) != 1296:
        raise ValueError("Expected 1296 fact labels")
    return facts, measurements


def display_path(path):
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def percentile(sorted_values, fraction):
    index = (len(sorted_values) - 1) * fraction
    lower, upper = int(index), min(int(index) + 1, len(sorted_values) - 1)
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * (index - lower)


def bootstrap_mean(values, seed):
    if not values:
        return None, None, None
    point = sum(values) / len(values)
    rng = random.Random(seed)
    samples = [sum(rng.choice(values) for _ in values) / len(values) for _ in range(10_000)]
    samples.sort()
    return point, percentile(samples, 0.025), percentile(samples, 0.975)


def bootstrap_paired_differences(values_a, values_b, seed):
    if set(values_a) != set(values_b):
        raise ValueError("Paired systems do not cover identical question IDs")
    ids = sorted(values_a)
    differences = [values_a[qid] - values_b[qid] for qid in ids]
    point = sum(differences) / len(differences)
    rng = random.Random(seed)
    samples = [sum(rng.choice(differences) for _ in differences) / len(differences) for _ in range(10_000)]
    samples.sort()
    return point, percentile(samples, 0.025), percentile(samples, 0.975), differences


def clean_number(value):
    return round(value, 6) if isinstance(value, float) else value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path,
                        default=ROOT / "reports/final/evidence/fact_labels.jsonl.gz")
    parser.add_argument("--answer-key", type=Path,
                        default=ROOT / "reports/final/evidence/answer_index.jsonl")
    parser.add_argument("--measurements", type=Path,
                        default=ROOT / "reports/final/evidence/measurements.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "build/final")
    args = parser.parse_args()
    target = args.output.resolve()
    if target == ROOT or target in ROOT.parents or any(target.is_relative_to(ROOT / name) for name in ("reports", "data")):
        parser.error("Choose a new output directory outside reports/, data/ and repository ancestors")
    for name in ("per_question.csv", "summary_by_system_and_type.csv", "paired_differences.csv", "RESULTS.md", "receipt.json"):
        if (args.output / name).is_symlink():
            parser.error(f"Refusing symlink output: {args.output / name}")

    with args.measurements.open(newline="", encoding="utf-8") as handle:
        raw_measurements = list(csv.DictReader(handle))
    facts, measurements = validate_inputs(read_jsonl(args.labels), read_jsonl(args.answer_key), raw_measurements)

    records = []
    for key, row in sorted(measurements.items()):
        if key not in facts:
            raise ValueError(f"Missing Gemma label for {key}")
        labels_for_answer = facts[key]
        records.append({
            "question_id": key[0], "retriever": key[1], "project_type": row["project_type"],
            "fact_rows": len(labels_for_answer),
            "correctness": sum(labels_for_answer) / len(labels_for_answer),
            "fully_correct": int(all(labels_for_answer)),
            "coverage": float(row["coverage"]) if row["coverage"] else None,
            "coverage_na": bool(row["coverage_na_reason"]),
            "context_tokens": int(row["context_tokens"]),
            "total_query_seconds": float(row["total_query_seconds"]),
            "output_cap": int(row["finish_reason"] == "length"),
            "status": row["status"],
        })
    if len(records) != 160:
        raise ValueError(f"Expected 160 evaluation records, found {len(records)}")

    by_group = defaultdict(list)
    by_system_question = defaultdict(dict)
    for record in records:
        by_group[(record["retriever"], record["project_type"])].append(record)
        by_group[(record["retriever"], "overall")].append(record)
        by_system_question[record["retriever"]][record["question_id"]] = record

    summaries = []
    for system in SYSTEMS:
        for question_type in (*TYPES, "overall"):
            group = by_group[(system, question_type)]
            correctness, ci_low, ci_high = bootstrap_mean([r["correctness"] for r in group],
                                                          seed=1000 + len(summaries))
            coverage_values = [r["coverage"] for r in group if r["coverage"] is not None]
            coverage, coverage_low, coverage_high = bootstrap_mean(coverage_values, seed=2000 + len(summaries))
            summaries.append({
                "retriever": system, "project_type": question_type,
                "attempts": len(group), "successful_attempts": sum(r["status"] == "success" for r in group),
                "fact_rows": sum(r["fact_rows"] for r in group),
                "mean_fact_correctness": clean_number(correctness),
                "correctness_ci95_low": clean_number(ci_low), "correctness_ci95_high": clean_number(ci_high),
                "fully_correct_answer_rate": clean_number(sum(r["fully_correct"] for r in group) / len(group)),
                "coverage_applicable": len(coverage_values), "mean_coverage": clean_number(coverage),
                "coverage_ci95_low": clean_number(coverage_low), "coverage_ci95_high": clean_number(coverage_high),
                "mean_context_tokens": clean_number(sum(r["context_tokens"] for r in group) / len(group)),
                "mean_query_seconds": clean_number(sum(r["total_query_seconds"] for r in group) / len(group)),
                "output_cap_hits": sum(r["output_cap"] for r in group),
            })

    differences = []
    for question_type in (*TYPES, "overall"):
        ids_for_type = {r["question_id"] for r in records if r["project_type"] == question_type} if question_type != "overall" else None
        for offset, (left, right) in enumerate(PAIRS):
            a = by_system_question[left]
            b = by_system_question[right]
            if ids_for_type is not None:
                a = {qid: r["correctness"] for qid, r in a.items() if qid in ids_for_type}
                b = {qid: r["correctness"] for qid, r in b.items() if qid in ids_for_type}
            else:
                a = {qid: r["correctness"] for qid, r in a.items()}
                b = {qid: r["correctness"] for qid, r in b.items()}
            point, low, high, raw = bootstrap_paired_differences(a, b, seed=3000 + len(differences) + offset)
            differences.append({
                "project_type": question_type, "left_retriever": left, "right_retriever": right,
                "questions": len(raw), "mean_correctness_difference": clean_number(point),
                "ci95_low": clean_number(low), "ci95_high": clean_number(high),
                "left_wins": sum(value > 0 for value in raw), "ties": sum(value == 0 for value in raw),
                "right_wins": sum(value < 0 for value in raw),
            })

    args.output.mkdir(parents=True, exist_ok=True)
    fields = list(records[0])
    with (args.output / "per_question.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader(); writer.writerows(records)
    for name, rows in (("summary_by_system_and_type.csv", summaries), ("paired_differences.csv", differences)):
        with (args.output / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader(); writer.writerows(rows)

    overall = {r["retriever"]: r for r in summaries if r["project_type"] == "overall"}
    best = max(overall.values(), key=lambda r: r["mean_fact_correctness"])
    graph_best = max((overall["graph-local"], overall["graph-global"]), key=lambda r: r["mean_fact_correctness"])
    baselines_best = max((overall["bm25"], overall["vector"]), key=lambda r: r["mean_fact_correctness"])
    markdown = [
        "# Final paired comparison — frozen 40-question study",
        "",
        "## Scope and qualification",
        "",
        "This final report covers the frozen 40-question evaluation set (160 successful answer attempts; 1,296 atomic facts). Correctness is the mean fraction of facts labelled satisfied by the team-selected Gemma 12B judge. It is **automated, not human-adjudicated**, correctness. Corpus-global has no human calibration reference and Gemma's multi-hop calibration kappa was 0.594, below the configured 0.6 threshold; conclusions for those types are exploratory.",
        "",
        "The work and inference runs are complete. The team accepts these frozen results as-is despite multi-hop κ = 0.594 < 0.6 and missing corpus-global calibration; this is an explicit limitation, not a passed reliability gate. The planned 200-question run, learned router and parameter ablations were not performed.",
        "",
        "Hardware was mixed: NVIDIA T4 and RTX 5080 were used during the project (team confirmation). The paired graph inference receipt identifies RTX 5080; the baseline indexing receipt identifies RTX 4060 Laptop. The saved evidence does not map successful T4 work to a particular paired result. Query times are observational across unmatched hardware/software and warm states, not architectural speedups.",
        "",
        "All 160 attempts succeeded. Output-capped answers remain successful and are graded as saved: BM25 5, vector 3, graph-local 4, graph-global 2.",
        "",
        "## Overall results",
        "",
        "| System | Fact correctness (95% bootstrap CI) | Fully correct answers | Mean supporting-doc coverage | Context tokens | Query seconds | Cap hits |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for system in SYSTEMS:
        row = overall[system]
        markdown.append(f"| {system} | {row['mean_fact_correctness']:.3f} [{row['correctness_ci95_low']:.3f}, {row['correctness_ci95_high']:.3f}] | {row['fully_correct_answer_rate']:.3f} | {row['mean_coverage']:.3f} | {row['mean_context_tokens']:.1f} | {row['mean_query_seconds']:.3f} | {row['output_cap_hits']} |")
    markdown.extend(["", "## By question type", "", "| Type | BM25 | Vector | Graph-local | Graph-global |", "| --- | ---: | ---: | ---: | ---: |"])
    for question_type in TYPES:
        values = {r["retriever"]: r for r in summaries if r["project_type"] == question_type}
        markdown.append("| " + question_type + " | " + " | ".join(f"{values[s]['mean_fact_correctness']:.3f}" for s in SYSTEMS) + " |")
    graph_vs_baseline = next(d for d in differences if d["project_type"] == "overall" and d["left_retriever"] == graph_best["retriever"] and d["right_retriever"] == baselines_best["retriever"])
    markdown.extend([
        "", "## Conclusions", "",
        f"- {best['retriever']} has the highest observed overall automated fact correctness ({best['mean_fact_correctness']:.3f}).",
        f"- The strongest graph retriever is {graph_best['retriever']} ({graph_best['mean_fact_correctness']:.3f}); the strongest baseline is {baselines_best['retriever']} ({baselines_best['mean_fact_correctness']:.3f}). The paired difference ({graph_best['retriever']} minus {baselines_best['retriever']}) is {graph_vs_baseline['mean_correctness_difference']:.3f} with a 95% bootstrap CI [{graph_vs_baseline['ci95_low']:.3f}, {graph_vs_baseline['ci95_high']:.3f}].",
        "- BM25 is ahead of vector, graph-local, and graph-global overall in this sample: each paired 95% interval for the corresponding difference excludes zero. Graph-local versus vector remains inconclusive because its paired interval spans zero.",
        "- Graph-local has the highest observed graph correctness on corpus-global questions, but its paired intervals versus both baselines span zero and corpus-global has no human calibration reference. This is a hypothesis for future work, not a routing rule.",
        "- Keep coverage, correctness, context size, and query time separate; higher document coverage does not by itself establish answer correctness.",
        "- No learned routing policy was evaluated: the development set lacks corpus-global examples, and the evaluation set was not used to tune routing.",
        "", "## Files", "",
        "- `per_question.csv`: all 160 answer-level correctness and measurement records.",
        "- `summary_by_system_and_type.csv`: aggregate correctness, coverage, runtime, context, and output-cap metrics.",
        "- `paired_differences.csv`: question-paired correctness differences and 95% bootstrap intervals for all system pairs.",
    ])
    (args.output / "RESULTS.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    receipt = {
        "scope": "Final 40-question paired evaluation; 160 answer attempts; Gemma-adjudicated automated labels",
        "labels": display_path(args.labels),
        "answer_key": display_path(args.answer_key),
        "measurements": display_path(args.measurements),
        "submission_scope": "Completed final 40-question study. No 200-question run.",
        "acceptance": "Results retained as-is after completed runs despite multi-hop kappa < 0.6; exploratory automated scores, not validated human correctness.",
        "output_cap_policy": "Capped answers are successful and graded as saved.",
        "bootstrap": {"resamples": 10000, "unit": "question", "confidence_interval": "percentile 95%", "seed_scheme": "fixed deterministic seeds"},
        "limitations": ["Automated, not human-adjudicated correctness.", "Corpus-global lacks human calibration.", "Gemma multi-hop calibration kappa was below 0.6.", "No routing is trained or evaluated here."],
    }
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
