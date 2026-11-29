"""Run a configurable local Ollama fact judge and calibrate it against human labels."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import warnings

ROOT = Path(__file__).resolve().parents[1]
def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path: Path):
    result = []
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    result.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {path}:{number}: {exc}") from exc
    return result


def write_rows(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def load_config(path: Path, profile: str):
    config = read_json(path)
    profiles = config.get("profiles", {})
    if profile not in profiles:
        raise ValueError(f"Unknown profile {profile!r}; configured profiles: {', '.join(profiles)}")
    profile_config = profiles[profile]
    prompt_path = (path.parent / profile_config.get("prompt_file", config.get("prompt_file", "../docs/judge_prompt.md"))).resolve()
    prompt = prompt_path.read_text(encoding="utf-8").strip()
    if not prompt:
        raise ValueError(f"Judge prompt is empty: {prompt_path}")
    endpoint = profile_config.get("endpoint", config.get("endpoint", "http://localhost:11434")).rstrip("/")
    model = profile_config.get("model")
    if not model or "CHANGE_ME" in model:
        raise ValueError(f"Set a real Ollama model tag in profile {profile!r} in {path}")
    model_identity = profile_config.get("model_identity", "")
    if not model_identity or "Fill in" in model_identity or "Record provider" in model_identity:
        raise ValueError(f"Record the exact model digest/version and quantization in profile {profile!r} before grading")
    options = {"temperature": 0, "seed": 42, **profile_config.get("options", {})}
    return config, profile_config, endpoint, model, options, prompt, prompt_path


def canonical_fact_input(row):
    required = ("anonymous_answer_id", "fact_id", "question", "reference_answer", "candidate_answer", "fact")
    missing = [field for field in required if not isinstance(row.get(field), str) or not row[field].strip()]
    if missing:
        raise ValueError(f"Input row missing nonempty fields: {', '.join(missing)}")
    # Only these fields enter the model prompt; keys, human labels and retriever identity stay out.
    return {field: row[field] for field in required}


def request_judgment(endpoint, model, options, system_prompt, row, timeout):
    schema = {
        "type": "object",
        "properties": {
            "label": {"anyOf": [{"type": "integer", "enum": [0, 1]}, {"type": "string", "enum": ["needs_review"]}]},
            "rationale": {"type": "string"},
        },
        "required": ["label", "rationale"],
        "additionalProperties": False,
    }
    user_prompt = "Grade this single fact using the supplied rubric. Return only the requested JSON.\n\n" + json.dumps(
        {"question": row["question"], "reference_answer": row["reference_answer"],
         "candidate_answer": row["candidate_answer"], "fact": row["fact"]}, ensure_ascii=False)
    payload = {"model": model, "stream": False, "format": schema,
               "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
               "options": options}
    request = Request(endpoint + "/api/chat", data=json.dumps(payload).encode("utf-8"),
                      headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError) as exc:
        raise RuntimeError(f"Ollama request failed: {exc}") from exc
    content = result.get("message", {}).get("content", "")
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Judge returned invalid JSON: {content[:300]!r}") from exc
    label = parsed.get("label")
    if not (type(label) is int and label in (0, 1) or label == "needs_review"):
        raise ValueError(f"Judge returned invalid label: {label!r}")
    rationale = parsed.get("rationale")
    if not isinstance(rationale, str) or not rationale.strip():
        raise ValueError("Judge returned an empty rationale")
    return label, rationale, result.get("done_reason")


def human_calibration_labels(template_rows, reviewer_1_path: Path, reviewer_2_path: Path, adjudicated_path: Path):
    expected = {(r["anonymous_answer_id"], r["fact_id"]): r for r in template_rows}
    if len(expected) != len(template_rows):
        raise ValueError("Calibration template contains duplicate answer/fact IDs")

    def read_review(path):
        rows = read_rows(path)
        found = {}
        for row in rows:
            key = (row.get("anonymous_answer_id"), row.get("fact_id"))
            if key not in expected or key in found:
                raise ValueError(f"Unknown or duplicate reviewer fact in {path}: {key}")
            source = expected[key]
            for field in ("question", "reference_answer", "candidate_answer", "fact"):
                if row.get(field) != source.get(field):
                    raise ValueError(f"Reviewer content differs from frozen template for {key} in {path}")
            label = row.get("label")
            if type(label) is not int or label not in (0, 1):
                raise ValueError(f"Reviewer label must be 0/1 for {key} in {path}")
            found[key] = label
        if set(found) != set(expected):
            raise ValueError(f"Reviewer form {path} is incomplete: expected {len(expected)} facts, found {len(found)}")
        return found

    reviewer_1 = read_review(reviewer_1_path)
    reviewer_2 = read_review(reviewer_2_path)
    adjudication_rows = read_rows(adjudicated_path)
    adjudications = {}
    for row in adjudication_rows:
        key = (row.get("anonymous_answer_id"), row.get("fact_id"))
        if key not in expected or key in adjudications:
            raise ValueError(f"Unknown or duplicate adjudication row: {key}")
        if row.get("reviewer_1_label") != reviewer_1[key] or row.get("reviewer_2_label") != reviewer_2[key]:
            warnings.warn(f"Using current reviewer forms as truth; duplicated reviewer labels in adjudicated.jsonl are stale for {key}")
        final = row.get("label")
        if type(final) is not int or final not in (0, 1):
            raise ValueError(f"Adjudication must resolve to 0/1 for {key}")
        adjudications[key] = final

    labels = {}
    disagreements = set()
    for key in expected:
        if reviewer_1[key] == reviewer_2[key]:
            labels[key] = reviewer_1[key]
        else:
            disagreements.add(key)
            if key not in adjudications:
                raise ValueError(f"Human disagreement has no adjudication: {key}")
            labels[key] = adjudications[key]
    if set(adjudications) != disagreements:
        extra = set(adjudications) - disagreements
        raise ValueError(f"Adjudication rows do not exactly match disagreements: {sorted(extra)}")
    return labels


def load_calibration_rows(template_path: Path, key_path: Path, reviewer_1_path: Path,
                          reviewer_2_path: Path, adjudicated_path: Path):
    template = read_rows(template_path)
    keys = {r["anonymous_answer_id"]: r for r in read_rows(key_path)}
    human = human_calibration_labels(template, reviewer_1_path, reviewer_2_path, adjudicated_path)
    if not template or not keys or not human:
        raise ValueError("Calibration template, answer key, or adjudicated labels are empty")
    merged = []
    seen = set()
    for source in template:
        row = canonical_fact_input(source)
        key = (row["anonymous_answer_id"], row["fact_id"])
        if key in seen or key not in human or row["anonymous_answer_id"] not in keys:
            raise ValueError(f"Missing or duplicate calibration identity: {key}")
        seen.add(key)
        label = human[key]
        meta = keys[row["anonymous_answer_id"]]
        row.update(project_type=meta["project_type"], reference_label=label)
        merged.append(row)
    if seen != set(human):
        raise ValueError("Adjudicated label rows do not exactly match the calibration template")
    return merged


def run(args):
    config_path = args.config.resolve()
    config, profile_config, endpoint, model, options, prompt, prompt_path = load_config(config_path, args.profile)
    calibration_key = Path(args.answer_key) if args.answer_key else ROOT / "data/evaluation/preliminary/baseline_development/reviews/private_answer_key.jsonl"
    rows = (load_calibration_rows(Path(args.template), calibration_key, Path(args.reviewer_1),
                                  Path(args.reviewer_2), Path(args.adjudicated))
            if args.stage == "calibration" else read_rows(Path(args.input)))
    if not rows:
        raise ValueError("No grading rows found")
    input_keys = [(r.get("anonymous_answer_id"), r.get("fact_id")) for r in rows]
    if len(input_keys) != len(set(input_keys)):
        raise ValueError("Input contains duplicate answer/fact IDs")
    if args.stage == "full":
        if not args.answer_key:
            raise ValueError("Full grading requires coordinator-only --answer-key to enforce per-type calibration; it is never sent to the model")
        key_rows = read_rows(Path(args.answer_key))
        answer_types = {r["anonymous_answer_id"]: r["project_type"] for r in key_rows}
        if len(answer_types) != len(key_rows):
            raise ValueError("Private answer key contains duplicate anonymous answer IDs")
        ids = {r.get("anonymous_answer_id") for r in rows}
        if not ids <= set(answer_types):
            raise ValueError("Blinded input contains answer IDs absent from the private answer key")
        for row in rows:
            row["project_type"] = answer_types[row["anonymous_answer_id"]]
    normalized = [canonical_fact_input(row) for row in rows]
    types_in_input = sorted({r.get("project_type", "unknown") for r in rows})
    if args.stage == "full":
        if not args.calibration_report:
            raise ValueError("Full grading requires --calibration-report; calibrate before grading evaluation answers")
        report = read_json(Path(args.calibration_report))
        threshold = float(config.get("calibration", {}).get("minimum_kappa", 0.6))
        by_type = report.get("by_type", {})
        failures = [kind for kind in types_in_input if kind not in by_type or by_type[kind].get("kappa") is None
                    or by_type[kind]["kappa"] < threshold or not by_type[kind].get("eligible_for_automation", False)]
        if failures:
            raise ValueError("Calibration gate failed or missing by type: " + ", ".join(failures) +
                             ". Obtain representative human labels and recalibrate, or grade those types manually.")
    model_identity = profile_config.get("model_identity", model)
    prompt_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    config_sha = hashlib.sha256(config_path.read_bytes()).hexdigest()
    profile_sha = hashlib.sha256(json.dumps(profile_config, sort_keys=True).encode("utf-8")).hexdigest()
    if args.stage == "full":
        if report.get("judge_profile") != args.profile or report.get("judge_model") != model:
            raise ValueError("Calibration report belongs to a different judge profile/model")
        if report.get("judge_prompt_sha256") != prompt_sha or report.get("judge_profile_config_sha256") != profile_sha:
            raise ValueError("Judge prompt or profile settings changed since calibration; recalibrate this profile")
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    completed = {}
    if output_path.exists():
        if not args.resume:
            raise FileExistsError(f"Output exists; choose a new path or pass --resume: {output_path}")
        for item in read_rows(output_path):
            key = (item.get("anonymous_answer_id"), item.get("fact_id"))
            if key in completed:
                raise ValueError(f"Duplicate completed output row: {key}")
            if item.get("judge_profile") != args.profile or item.get("judge_model") != model \
                    or item.get("judge_prompt_sha256") != prompt_sha \
                    or item.get("judge_profile_config_sha256") != profile_sha:
                raise ValueError("Existing output was produced with different judge settings")
            completed[key] = item
        source_map = {(r["anonymous_answer_id"], r["fact_id"]): r for r in rows}
        for key, item in completed.items():
            if key not in source_map or item.get("candidate_answer") != source_map[key].get("candidate_answer") \
                    or item.get("fact") != source_map[key].get("fact") \
                    or item.get("question") != source_map[key].get("question") \
                    or item.get("reference_answer") != source_map[key].get("reference_answer"):
                raise ValueError("Existing output rows do not match this input file")
        mode = "a"
    else:
        mode = "x"
    with output_path.open(mode, encoding="utf-8", newline="\n") as output_stream:
        for index, (source, row) in enumerate(zip(rows, normalized), 1):
            key = (row["anonymous_answer_id"], row["fact_id"])
            if key in completed:
                print(f"[{index}/{len(rows)}] {key[0]} {key[1]}: already saved", flush=True)
                continue
            label, rationale, done_reason = request_judgment(endpoint, model, options, prompt, row, args.timeout)
            result = {k: v for k, v in source.items() if k not in {"label", "notes", "reviewer_1_label", "reviewer_2_label", "reference_label"}}
            result.update(judge_label=label, judge_rationale=rationale, judge_profile=args.profile,
                          judge_model=model, judge_model_identity=model_identity, judge_done_reason=done_reason,
                          judge_prompt_sha256=prompt_sha, judge_config_sha256=config_sha,
                          judge_profile_config_sha256=profile_sha,
                          judged_at_utc=datetime.now(timezone.utc).isoformat())
            # Keep the review-form label/notes fields so existing scorer tooling can consume this JSONL.
            result["label"] = label
            result["notes"] = rationale
            if args.stage == "calibration":
                result["reference_label"] = source["reference_label"]
            output_stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            output_stream.flush()
            print(f"[{index}/{len(rows)}] {row['anonymous_answer_id']} {row['fact_id']}: {label}", flush=True)
    print(f"Saved {len(rows)} judge labels to {args.output}")


def binary_kappa(pairs):
    n = len(pairs)
    if not n:
        return {"n_binary_facts": 0, "excluded_needs_review": 0, "agreement": None, "kappa": None,
                "judge_label_counts": {}, "human_label_counts": {}}
    observed = sum(a == b for a, b in pairs) / n
    ja = sum(a for a, _ in pairs) / n
    hb = sum(b for _, b in pairs) / n
    expected = ja * hb + (1 - ja) * (1 - hb)
    return {"n_binary_facts": n, "excluded_needs_review": None, "agreement": observed,
            "kappa": (observed - expected) / (1 - expected) if expected < 1 else None,
            "judge_label_counts": dict(Counter(str(a) for a, _ in pairs)),
            "human_label_counts": dict(Counter(str(b) for _, b in pairs))}


def calibrate(args):
    judge_rows = read_rows(Path(args.judge_output))
    if not judge_rows:
        raise ValueError("Judge output is empty")
    template_rows = read_rows(Path(args.template))
    template_by_key = {(r["anonymous_answer_id"], r["fact_id"]): r for r in template_rows}
    human_by_key = human_calibration_labels(
        template_rows, Path(args.reviewer_1), Path(args.reviewer_2), Path(args.adjudicated))
    expected = set(template_by_key)
    actual = [(r.get("anonymous_answer_id"), r.get("fact_id")) for r in judge_rows]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError(f"Calibration output must contain every one of the {len(expected)} expected facts exactly once")
    for row in judge_rows:
        key = (row["anonymous_answer_id"], row["fact_id"])
        source, human = template_by_key[key], human_by_key.get(key)
        if human is None or any(row.get(field) != source.get(field) for field in
                                ("question", "reference_answer", "candidate_answer", "fact")):
            raise ValueError(f"Calibration output content does not match the frozen review set: {key}")
        # Judge JSONL may have cached human labels from an earlier review-file revision.
        # The current reviewer forms plus adjudications are authoritative for recalculation.
    pairs_by_type = defaultdict(list)
    all_pairs = []
    excluded_by_type = Counter()
    stale_reference_labels = []
    for row in judge_rows:
        key = (row["anonymous_answer_id"], row["fact_id"])
        human, judged = human_by_key[key], row.get("judge_label")
        if row.get("reference_label") != human:
            stale_reference_labels.append({"anonymous_answer_id": key[0], "fact_id": key[1],
                                          "cached_label": row.get("reference_label"),
                                          "current_human_label": human})
        if type(human) is not int or human not in (0, 1) or not (type(judged) is int and judged in (0, 1) or judged == "needs_review"):
            raise ValueError("Calibration outputs need binary human labels and valid judge labels")
        kind = row.get("project_type", "unknown")
        if judged == "needs_review":
            excluded_by_type[kind] += 1
            continue
        pair = (judged, human)
        pairs_by_type[kind].append(pair)
        all_pairs.append(pair)
    config, _, _, _, _, _, _ = load_config(Path(args.config).resolve(), args.profile)
    policy = config.get("calibration", {})
    threshold = float(policy.get("minimum_kappa", 0.6))
    required_types = policy.get("required_types", ["single-fact", "multi-hop", "corpus-global", "fuzzy"])
    by_type = {}
    for kind in sorted(set(required_types) | set(pairs_by_type)):
        stats = binary_kappa(pairs_by_type[kind])
        stats["excluded_needs_review"] = excluded_by_type[kind]
        stats["minimum_kappa"] = threshold
        stats["eligible_for_automation"] = stats["kappa"] is not None and stats["kappa"] >= threshold
        by_type[kind] = stats
    report = {
        "stage": "development_calibration",
        "judge_profile": args.profile,
        "judge_model": judge_rows[0].get("judge_model"),
        "judge_model_identity": judge_rows[0].get("judge_model_identity"),
        "judge_prompt_sha256": judge_rows[0].get("judge_prompt_sha256"),
        "judge_profile_config_sha256": judge_rows[0].get("judge_profile_config_sha256"),
        "unit": "individual gold-answer fact; Cohen's kappa on binary labels only",
        "needs_review_handling": "excluded from kappa and counted separately; resolve these labels before using them as final scores",
        "human_reference": "current reviewer_1.jsonl and reviewer_2.jsonl labels; adjudication decisions applied to current disagreements",
        "judge_output_cached_reference_label_mismatches": stale_reference_labels,
        "total_fact_rows": len(judge_rows),
        "overall": {**binary_kappa(all_pairs), "excluded_needs_review": sum(excluded_by_type.values())},
        "needs_review_by_type": dict(excluded_by_type),
        "by_type": by_type,
        "required_types": required_types,
        "eligible_types": [k for k, v in by_type.items() if v["eligible_for_automation"]],
        "ineligible_types": [k for k, v in by_type.items() if not v["eligible_for_automation"]],
        "full_automation_ready": all(by_type.get(k, {}).get("eligible_for_automation", False) for k in required_types),
        "limitations": ["Calibration is small; report fact counts and do not treat the threshold as proof of general reliability.",
                        "A question type absent from the human-calibrated development set is ineligible for automation."]
    }
    if any(row.get("judge_profile") != args.profile or row.get("judge_model") != report["judge_model"]
           or row.get("judge_prompt_sha256") != report["judge_prompt_sha256"]
           or row.get("judge_profile_config_sha256") != report["judge_profile_config_sha256"] for row in judge_rows):
        raise ValueError("Calibration rows mix model, prompt, or profile settings")
    write_json(Path(args.output), report)
    print(json.dumps({"overall_kappa": report["overall"]["kappa"], "by_type":
                      {k: {"n": v["n_binary_facts"], "kappa": v["kappa"], "eligible": v["eligible_for_automation"]}
                       for k, v in by_type.items()}, "full_automation_ready": report["full_automation_ready"]}, indent=2))
    print(f"Saved calibration report to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run", help="Run the configured judge on calibration or blinded review rows")
    run_parser.add_argument("--stage", choices=("calibration", "full"), required=True)
    run_parser.add_argument("--profile", required=True, help="Profile name from the JSON config")
    run_parser.add_argument("--config", type=Path, default=ROOT / "configs/grading_judges.json")
    run_parser.add_argument("--input", help="Blinded JSONL input for --stage full")
    run_parser.add_argument("--template", default=str(ROOT / "data/evaluation/preliminary/baseline_development/reviews/review_template.jsonl"))
    run_parser.add_argument("--answer-key", help="Coordinator-only ID/type map; used locally, never sent to the judge")
    run_parser.add_argument("--reviewer-1", default=str(ROOT / "data/evaluation/preliminary/baseline_development/reviews/reviewer_1.jsonl"))
    run_parser.add_argument("--reviewer-2", default=str(ROOT / "data/evaluation/preliminary/baseline_development/reviews/reviewer_2.jsonl"))
    run_parser.add_argument("--adjudicated", default=str(ROOT / "data/evaluation/preliminary/baseline_development/adjudicated.jsonl"))
    run_parser.add_argument("--calibration-report")
    run_parser.add_argument("--output", required=True)
    run_parser.add_argument("--timeout", type=int, default=180)
    run_parser.add_argument("--resume", action="store_true", help="Resume a partial output after verifying its IDs and model/prompt settings")
    run_parser.set_defaults(func=run)
    cal_parser = commands.add_parser("calibrate", help="Compare judge labels with the adjudicated development labels")
    cal_parser.add_argument("--judge-output", required=True)
    cal_parser.add_argument("--template", default=str(ROOT / "data/evaluation/preliminary/baseline_development/reviews/review_template.jsonl"))
    cal_parser.add_argument("--reviewer-1", default=str(ROOT / "data/evaluation/preliminary/baseline_development/reviews/reviewer_1.jsonl"))
    cal_parser.add_argument("--reviewer-2", default=str(ROOT / "data/evaluation/preliminary/baseline_development/reviews/reviewer_2.jsonl"))
    cal_parser.add_argument("--adjudicated", default=str(ROOT / "data/evaluation/preliminary/baseline_development/adjudicated.jsonl"))
    cal_parser.add_argument("--profile", required=True)
    cal_parser.add_argument("--config", type=Path, default=ROOT / "configs/grading_judges.json")
    cal_parser.add_argument("--output", required=True)
    cal_parser.set_defaults(func=calibrate)
    args = parser.parse_args()
    try:
        if args.command == "run" and args.stage == "full" and not args.input:
            parser.error("--input is required for --stage full")
        args.func(args)
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
