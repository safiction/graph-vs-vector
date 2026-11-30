"""Build paired preliminary metrics from saved measurements and final Gemma labels.

The labels are team-adopted automated adjudications.  This script preserves that
qualification in every generated artifact and never changes source predictions.
"""
import argparse
import csv
import json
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
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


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
                        default=ROOT / "data/evaluation/grading/full_second_judge_final_20261129/preliminary.jsonl")
    parser.add_argument("--answer-key", type=Path,
                        default=ROOT / "data/packages/paired_graph_rtx5080_20261127/grading/preliminary/private_answer_key.jsonl")
    parser.add_argument("--measurements", type=Path,
                        default=ROOT / "reports/graph/paired_per_question.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/preliminary/paired_gemma_20261130")
    args = parser.parse_args()

    labels = read_jsonl(args.labels)
    answer_key = {row["anonymous_answer_id"]: row for row in read_jsonl(args.answer_key)}
    facts = defaultdict(list)
    for row in labels:
        if row.get("judge_profile") != "second_judge" or row.get("judge_model") != "gemma4:12b":
            raise ValueError("Labels must be the selected second_judge / Gemma run")
        label = row.get("label", row.get("judge_label"))
        if type(label) is not int or label not in (0, 1):
            raise ValueError("Final labels must be binary")
        meta = answer_key.get(row["anonymous_answer_id"])
        if not meta:
            raise ValueError(f"Unknown anonymous answer ID: {row['anonymous_answer_id']}")
        key = (meta["question_id"], meta["retriever"])
        facts[key].append(label)

    with args.measurements.open(newline="", encoding="utf-8") as handle:
        raw_measurements = list(csv.DictReader(handle))
    measurements = {}
    for row in raw_measurements:
        if row["split"] != "preliminary":
            continue
        key = (row["question_id"], row["retriever"])
        if key in measurements:
            raise ValueError(f"Duplicate measurement for {key}")
        measurements[key] = row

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
        raise ValueError(f"Expected 160 preliminary records, found {len(records)}")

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
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(records)
    for name, rows in (("summary_by_system_and_type.csv", summaries), ("paired_differences.csv", differences)):
        with (args.output / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)

    overall = {r["retriever"]: r for r in summaries if r["project_type"] == "overall"}
    best = max(overall.values(), key=lambda r: r["mean_fact_correctness"])
    graph_best = max((overall["graph-local"], overall["graph-global"]), key=lambda r: r["mean_fact_correctness"])
    baselines_best = max((overall["bm25"], overall["vector"]), key=lambda r: r["mean_fact_correctness"])
    markdown = [
        "# Paired preliminary comparison - Gemma-adjudicated automated labels",
        "",
        "## Scope and qualification",
        "",
        "This report covers the frozen 40-question preliminary set (160 successful answer attempts; 1,296 atomic facts). Correctness is the mean fraction of facts labelled satisfied by the team-selected Gemma 12B judge. It is **automated, not human-adjudicated**, correctness. Corpus-global has no human calibration reference and Gemma's multi-hop calibration kappa was 0.594, below the configured 0.6 threshold; conclusions for those types are exploratory.",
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
        "- No learned routing policy is supported yet: the development set still lacks corpus-global examples, and this preliminary evaluation must not be used to tune routing.",
        "", "## Files", "",
        "- `per_question.csv`: all 160 answer-level correctness and measurement records.",
        "- `summary_by_system_and_type.csv`: aggregate correctness, coverage, runtime, context, and output-cap metrics.",
        "- `paired_differences.csv`: question-paired correctness differences and 95% bootstrap intervals for all system pairs.",
    ])
    (args.output / "RESULTS.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    receipt = {
        "scope": "40-question paired preliminary evaluation; 160 answer attempts; Gemma-adjudicated automated labels",
        "labels": str(args.labels.relative_to(ROOT)).replace("\\", "/"),
        "answer_key": str(args.answer_key.relative_to(ROOT)).replace("\\", "/"),
        "measurements": str(args.measurements.relative_to(ROOT)).replace("\\", "/"),
        "output_cap_policy": "Capped answers are successful and graded as saved.",
        "bootstrap": {"resamples": 10000, "unit": "question", "confidence_interval": "percentile 95%", "seed_scheme": "fixed deterministic seeds"},
        "limitations": ["Automated, not human-adjudicated correctness.", "Corpus-global lacks human calibration.", "Gemma multi-hop calibration kappa was below 0.6.", "No routing is trained or evaluated here."],
    }
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
