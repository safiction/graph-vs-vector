# Final grading and calibration record

## Completed scope and adopted decision

The final comparison has **40 evaluation questions, 160 answers and 1,296 atomic fact judgments**. All adopted evaluation labels are automated Gemma 12B judgments, **not new human adjudication**. The separate development reference contains 24 baseline answers to 12 questions and 68 facts, reviewed independently by Safina and Karina with four resolved disagreements. Initial human–human agreement was 94.12%, Cohen's κ = 0.880; it does not validate evaluation labels.

**Explicit final decision:** Gemma's multi-hop **κ = 0.594 < 0.6**, and corpus-global has no human calibration cases. Qwen's overall κ is also below threshold at 0.555. **The work and runs are complete; we accept and report the frozen results as-is**, without rerunning inference or changing labels. This departs from the original manual-grading fallback. It does not make the failed/missing type-level calibration pass: those scores remain exploratory automated estimates, including their contribution to the overall mean.

Gemma's **overall** κ = 0.763 must not be described as below 0.6. Selecting it over Qwen for higher development agreement does not establish reliable correctness for every type. The [calibration safety gate](<../scripts/grade_answers.py>) remains unchanged for any new experiment.

## Frozen judges and protocol

Both configured profiles were run on 29 November 2026 with the [frozen prompt](<judge_prompt.md>), temperature 0, seed 42 and context size 8,192. Prompt SHA256: `42d92abd39f03f2edbcc1e8abb0afccc5aa161f35ed29c73e187304e54bcbcf0` (UTF-8 text stripped as in the judge loader).

| Profile | Model / recorded Ollama ID | Overall κ (68 facts) | Single-fact (10) | Multi-hop (34) | Fuzzy (24) | Corpus-global |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Supporting judge | `qwen2.5:7b` / `845dbda0ea48` | 0.555 | 1.000 | 0.104 | 0.610 | n=0 |
| Adopted judge | `gemma4:12b` / `6114515d63c1` | 0.763 | 1.000 | **0.594** | 0.864 | n=0 |

Model sizes reported by Ollama were 4.7 GB and 8 GB; quantization was not recorded by `ollama list`, so no exact judge quantization claim is made. Settings and recorded identities remain in [judge configuration](<../configs/grading_judges.json>). [Qwen calibration](<../reports/final/evidence/calibration_qwen.json>) and [Gemma calibration](<../reports/final/evidence/calibration_gemma.json>) retain exact counts, hashes, exclusions and the original `full_automation_ready: false` result.

The judge received only question, reference answer, candidate answer and one required fact. Retriever identity, private answer keys, human labels and reviewer notes were not sent. `needs_review` was excluded from κ and counted separately, not coerced to zero. Calibration covers three types, no corpus-global examples, and only 24 answers rather than 24 distinct questions.

## Final labels and unchanged evidence

The team adopted Gemma's binary label on every evaluation fact, including **577** disagreements with Qwen and **seven** Qwen `needs_review` labels. Gemma supplied a binary label for all 1,296 evaluation facts; none is unresolved. The 24 graph-development answers / 68 facts were also scored separately, but are not included in final evaluation means.

[Adoption receipt](<../reports/final/gemma_priority_adjudication.json>) · [Human development grading record](<../reports/final/development_grading.json>) · [Numeric fact-label export](<../reports/final/evidence/fact_labels.jsonl.gz>) · [Source/export hashes](<../reports/final/evidence/manifest.json>)

The compact published export preserves each adopted binary label and fact ID, replaces private blinded-review IDs with public question/system IDs, and omits upstream answer/reference text and rationale. The original judge outputs and private review key remain unchanged in the retained team artifacts. No label, threshold or model setting was revised to improve the final scores.

## Metric and interpretation

For each answer, correctness = satisfied gold facts / all gold facts. Overall correctness is the **macro mean across 40 questions**, not a pooled micro fact fraction. Fully correct means every fact was satisfied. All 14 output-capped answers remain successful and are graded as saved. Coverage N/A for two questions per system does not exclude their correctness labels.

The [main results](<../reports/final/RESULTS.md>) include deterministic 10,000-resample question-bootstrap and paired intervals. These condition on frozen automated labels; they do **not** quantify judge disagreement, missing human validation or uncertainty across independent model runs. See [grading rubric](<grading_rubric.md>), [failure policy](<failure_policy.md>) and [archived judgment workflow](<grading_workflow.md>).
