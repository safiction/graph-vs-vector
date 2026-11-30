# LLM judge calibration and grading workflow

The judge is a configurable first-pass fact grader. It is not a substitute for the adjudicated human calibration set. The script sends only question, reference answer, candidate answer, and one fact to the local Ollama endpoint. Retriever identity, private keys, existing human labels, and reviewer notes are not sent to the model.

## 1. Configure each judge

Edit `configs/grading_judges.json`:

- Set `model` to the exact local Ollama tag (for example, `qwen2.5:7b`).
- Run `ollama list` and `ollama show <model-tag>`; record the digest plus model/version and quantization details in `model_identity`. The script refuses placeholder identity strings.
- Set the local `endpoint`, context size and decoding options for that profile.
- The `first_judge` profile is the only required profile. A second reviewer can grade manually and needs no model profile. If another reviewer chooses a model, add a profile with their own Ollama model tag and settings; there is no required model name. Calibrate every model profile independently.
- Profiles may point to different Ollama-compatible endpoints; this script currently speaks the Ollama `/api/chat` protocol, so a non-Ollama provider needs an adapter before it can be used.
- The prompt is `docs/judge_prompt.md`; preserve it during calibration and grading. A model or prompt change invalidates the prior calibration for that profile.
- Freeze each profile's `model`, `model_identity`, and `options` before running calibration. The calibration command checks these values and the prompt against the judge JSONL; if they changed, rerun judging into a new directory. `--resume` applies only to `run`, never to `calibrate`.

Install/start Ollama and ensure the configured model is available. The script uses Python's standard library and the Ollama HTTP API; no Python Ollama package is needed.

## 2. Calibrate on the existing human-reviewed development set

The source files are:

- Review facts: `data/evaluation/preliminary/baseline_development/reviews/review_template.jsonl`
- Anonymous ID to type mapping: `data/evaluation/preliminary/baseline_development/reviews/private_answer_key.jsonl`
- Complete Safina labels: `data/evaluation/preliminary/baseline_development/reviews/reviewer_1.jsonl`
- Complete Karina labels: `data/evaluation/preliminary/baseline_development/reviews/reviewer_2.jsonl`
- Four disagreement decisions: `data/evaluation/preliminary/baseline_development/adjudicated.jsonl`

The script combines the two complete review forms, retains agreements, and uses the four decisions in `adjudicated.jsonl` to resolve disagreements. That produces **68 adjudicated facts across 24 answer attempts on 12 questions** (BM25 and vector). It covers single-fact, multi-hop, and fuzzy questions; it has no corpus-global questions. For each judge profile, run from the repository root and choose a new output directory:

```powershell
python scripts/grade_answers.py run --stage calibration --profile first_judge `
  --output data/evaluation/grading/calibration_first_judge_20261129/judge.jsonl

python scripts/grade_answers.py calibrate --profile first_judge `
  --judge-output data/evaluation/grading/calibration_first_judge_20261129/judge.jsonl `
  --output data/evaluation/grading/calibration_first_judge_20261129/calibration.json
```

Repeat with each profile name and a distinct output directory. The report contains Cohen's kappa overall and by question type, counts, and the `needs_review` exclusions. Kappa is calculated at the **fact** level on binary labels; `needs_review` is not coerced to zero. Inspect the counts and label distributions as well as kappa: a small or one-class sample can yield undefined or unstable kappa.

The configured threshold is 0.6. A type is eligible only when its kappa is defined and at least the threshold. **The currently available calibration cannot make the full four-type set eligible**, because it contains no corpus-global questions. Obtain adjudicated human labels on representative corpus-global development answers and rerun calibration, or plan manual grading for that type. Do not use the preliminary evaluation answers as judge-tuning/calibration data.

## 3. Grade a blinded batch after its type passes calibration

The package forms are `data/packages/paired_graph_rtx5080_20261127/grading/preliminary/reviewer_1.jsonl` and `reviewer_2.jsonl` (160 answers, 1,296 fact rows each), and the equivalent `grading/graph_development/` forms (24 graph answers, 68 facts each). For each eligible profile, run a fresh output:

```powershell
python scripts/grade_answers.py run --stage full --profile first_judge `
  --input data/packages/paired_graph_rtx5080_20261127/grading/preliminary/reviewer_1.jsonl `
  --answer-key data/packages/paired_graph_rtx5080_20261127/grading/preliminary/private_answer_key.jsonl `
  --calibration-report data/evaluation/grading/calibration_first_judge_20261129/calibration.json `
  --output data/evaluation/grading/preliminary_first_judge_20261129/reviewer_1.jsonl
```

The `--answer-key` is for Safina/coordinator use only. The script reads it locally to determine which types are present and enforce the per-type gate; it does not pass the key or retriever labels to Ollama or copy retriever identity into the judge output. Keep that key private. By default the full-stage command stops if any type in the blinded batch is missing from the calibration report, has undefined kappa, or is below 0.6.

### Exploratory full-set run

If the team wants preliminary judge-only numbers despite failed calibration, `--exploratory` allows the run and tags every row `exploratory_uncalibrated`. Use this only for clearly labeled exploratory results, not as validated correctness. Current Qwen calibration fails multi-hop (kappa 0.104) and has no corpus-global examples; those two types are not calibrated. Example commands for all 160 preliminary attempts and 24 graph-development attempts:

```powershell
python scripts/grade_answers.py run --stage full --exploratory --profile first_judge `
  --input data/packages/paired_graph_rtx5080_20261127/grading/preliminary/reviewer_1.jsonl `
  --answer-key data/packages/paired_graph_rtx5080_20261127/grading/preliminary/private_answer_key.jsonl `
  --calibration-report data/evaluation/grading/calibration_first_judge_revised_reviewers_20261129/calibration.json `
  --output data/evaluation/grading/full_first_judge_20261129/preliminary.jsonl

python scripts/grade_answers.py run --stage full --exploratory --profile first_judge `
  --input data/packages/paired_graph_rtx5080_20261127/grading/graph_development/reviewer_1.jsonl `
  --answer-key data/packages/paired_graph_rtx5080_20261127/grading/graph_development/private_answer_key.jsonl `
  --calibration-report data/evaluation/grading/calibration_first_judge_revised_reviewers_20261129/calibration.json `
  --output data/evaluation/grading/full_first_judge_20261129/graph_development.jsonl
```

Generate exploratory summaries by retriever and question type (the private key remains local to the coordinator):

```powershell
python scripts/grade_answers.py summarize `
  --labels data/evaluation/grading/full_first_judge_20261129/preliminary.jsonl `
  --answer-key data/packages/paired_graph_rtx5080_20261127/grading/preliminary/private_answer_key.jsonl `
  --output data/evaluation/grading/full_first_judge_20261129/preliminary_summary.json

python scripts/grade_answers.py summarize `
  --labels data/evaluation/grading/full_first_judge_20261129/graph_development.jsonl `
  --answer-key data/packages/paired_graph_rtx5080_20261127/grading/graph_development/private_answer_key.jsonl `
  --output data/evaluation/grading/full_first_judge_20261129/graph_development_summary.json
```

The summaries distinguish micro fact fraction, mean resolved-answer fact fraction, fully-correct fraction, and `needs_review`. They are judge-scored estimates only. Do not combine preliminary and development scores as one evaluation result.

Run the 24 graph development answers through the same gate. Do **not** regrade the existing 24 baseline development answers: they are the human calibration reference. Do not overwrite the blank handoff forms; judge output is saved separately.

## 4. Review, adjudicate, and score

- Keep judge labels (`label`/`judge_label`) and rationale (`notes`/`judge_rationale`) separate from human review forms. Do not present an LLM profile as a human reviewer.
- Default protocol: resolve every `needs_review` label and any disagreements using human review; preserve original judge and human outputs. For this fixed paired-preliminary handoff, the team recorded a narrower exception in `docs/grading_report.md`: Gemma 12B (`second_judge`) is the final **automated** adjudicator, including the seven Qwen `needs_review` labels.
- Judge JSONL is compatible with `scripts/preliminary_grading.py score --judge ...` for agreement analysis alongside human reviewers. The `summarize` command reports exploratory judge scores; neither output replaces human adjudication where calibration fails.
- For final answer correctness, calculate satisfied facts / total gold facts only after all required labels are resolved. Apply `docs/failure_policy.md` to failed, N/A, and unresolved cases.
- Record profile, model digest/quantization, config hash, prompt hash, date, calibration report, and any manual overrides in `docs/grading_report.md`. Do not silently bypass the full-stage gate.

## What current calibration can establish

The 24-answer baseline development reference is useful for an initial calibration check, but it is small and covers only two baseline retrievers and three question types. A pass does not establish equal performance on graph answers or an unrepresented type. The judge run is therefore a scalable first pass; the project still needs the planned human checks, adjudication, and team readiness review before a full 200-question evaluation.
