# LLM judge configuration and calibration record

This document records how judge labels were produced. The executable settings live in `configs/grading_judges.json`; the frozen grading prompt is `docs/judge_prompt.md`. Do not edit the prompt or model settings between calibration and evaluation. A changed prompt, model, quantization, or decoding setting requires a new calibration.

## Configured profiles

Only the `first_judge` profile is required. A second reviewer may grade manually and does not need a model profile. If a reviewer chooses a different model, add a separate profile with its exact Ollama model tag, identity, endpoint, and decoding options, then calibrate it separately. Never place private answer keys or retriever identities in judge inputs.

| Profile | Current model | Identity / status |
| --- | --- | --- |
| `first_judge` | `qwen2.5:7b` | Ollama ID `845dbda0ea48`; 4.7 GB.|
| `second_judge` | `mistral-nemo:12b` | Ollama ID `e7e06d107c6c`; 7.1 GB. |


## Calibration protocol

The calibration reference is formed from both complete baseline development review files plus the four resolved disagreements in `adjudicated.jsonl`: 24 answer attempts (12 development questions answered by BM25 and vector), 68 fact rows. It contains single-fact, multi-hop, and fuzzy questions; it has no corpus-global questions. This is 24 answers, not 24 distinct questions.

For each configured judge profile, the script grades those rows without sending human labels, retriever identity, reviewer notes, or private keys to the model. It compares the judge's binary labels to the adjudicated human labels. `needs_review` judgments are excluded from kappa and counted separately. The report gives Cohen's kappa and fact counts overall and by type. The automation threshold is configured as 0.6, matching the project rubric; it is not proof of reliability, especially on this small sample.

**No calibration run has been recorded yet.** Add the generated calibration report path, model digest, and run date here after running. Do not claim the full grading set is ready until every question type in that set has human-backed calibration at or above the configured threshold. In particular, corpus-global requires representative human calibration first or manual grading; this development set cannot calibrate it.

## Run record

| Profile | Model digest/version | Prompt SHA256 | Overall kappa | By-type kappa and n | Run date | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| Pending | Pending | Generated in calibration report | Pending | Pending | Pending | Not yet eligible |

Store machine-readable outputs in a new, dated directory under `data/evaluation/grading/`. Keep each run's judge JSONL, calibration report, and a copy of its config together. Do not overwrite prior runs.
