# Grading workflow and frozen final evidence

The evaluation and grading are complete. Use [offline reconstruction](<reproducibility.md>) to inspect the adopted results; it performs no judge calls. The [final grading record](<grading_report.md>) documents the explicit acceptance of multi-hop κ < 0.6 and missing corpus-global calibration after completed runs. Do not treat that final reporting decision as permission to bypass calibration silently in new experiments.

## Recorded procedure

1. Freeze the [rubric](<grading_rubric.md>), [judge prompt](<judge_prompt.md>) and [judge profiles](<../configs/grading_judges.json>) before judging. A different prompt/model/options requires a new calibration and output directory.
2. Export blinded fact-review inputs. Keep the private reviewer answer key local; never send system identities, human labels or reviewer notes to the judge.
3. Compare each judge with the independently human-reviewed development reference: 24 baseline answers, 68 facts. Report Cohen's κ overall and by type, included binary facts and excluded `needs_review` facts. Corpus-global has zero development calibration examples.
4. The ordinary full-stage safety gate rejects missing/undefined/below-0.6 type calibration. The existing `--exploratory` option explicitly marks exceptions; it does not make them validated accuracy. This gate has not been weakened for final submission.
5. The team adopted Gemma 12B binary labels as final automated scores, including all 577 evaluation disagreements and seven Qwen unresolved labels. No additional evaluation human review is claimed. Original judge files, human reviews and the private key remain immutable in the archived team artifacts.
6. Grade saved capped answers normally, keep failures/N/A explicit, compute per-question fact fractions and reconstruct paired statistics without regrading.

## Tools and outputs

[grade_answers.py](<../scripts/grade_answers.py>) uses Python standard library and the Ollama chat API; its `run`, `calibrate` and `summarize` commands operate on separately supplied archived review inputs. Help is available without calling a model:

```bash
python scripts/grade_answers.py --help
python scripts/grade_answers.py run --help
python scripts/grade_answers.py calibrate --help
```

Use new output paths for any new judgment experiment; `run --resume` is not permission to change the profile or prompt. The published [Gemma calibration](<../reports/final/evidence/calibration_gemma.json>) preserves the failed four-type eligibility result, and [Qwen calibration](<../reports/final/evidence/calibration_qwen.json>) preserves the supporting judge's lower agreement.

The public [answer index](<../reports/final/evidence/answer_index.jsonl>) and [numeric labels](<../reports/final/evidence/fact_labels.jsonl.gz>) are **post-evaluation analysis exports**, not blinded-review inputs or the original private key. They contain no question/reference/candidate text and cannot rerun a judge. Their exact transformation and original hashes are in the [evidence manifest](<../reports/final/evidence/manifest.json>).
