# LLM judge configuration and calibration record

This document records how judge labels were produced. The executable settings live in `configs/grading_judges.json`; the frozen grading prompt is `docs/judge_prompt.md`. Do not edit the prompt or model settings between calibration and evaluation. A changed prompt, model, quantization, or decoding setting requires a new calibration.

## Configured profiles

Both configured profiles were run. Never place private answer keys or retriever identities in judge inputs.

| Profile | Current model | Identity / status |
| --- | --- | --- |
| `first_judge` | `qwen2.5:7b` | Ollama ID `845dbda0ea48`; 4.7 GB.|
| `second_judge` | `gemma4:12b` | Ollama ID ` 6114515d63c1`; 8 GB. |


## Calibration protocol

The calibration reference is formed from both complete baseline development review files plus the four resolved disagreements in `adjudicated.jsonl`: 24 answer attempts (12 development questions answered by BM25 and vector), 68 fact rows. It contains single-fact, multi-hop, and fuzzy questions; it has no corpus-global questions. This is 24 answers, not 24 distinct questions.

For each configured judge profile, the script grades those rows without sending human labels, retriever identity, reviewer notes, or private keys to the model. It compares the judge's binary labels to the adjudicated human labels. `needs_review` judgments are excluded from kappa and counted separately. The report gives Cohen's kappa and fact counts overall and by type. The automation threshold is configured as 0.6, matching the project rubric; it is not proof of reliability, especially on this small sample.

## Recorded calibration and team decision

Two runs were calibrated on the adjudicated 68-fact development reference on 29 November 2026. Both used the frozen prompt SHA256 `42d92abd39f03f2edbcc1e8abb0afccc5aa161f35ed29c73e187304e54bcbcf0`, temperature 0, seed 42, and `num_ctx` 8192.

| Profile | Calibration record | Overall kappa | Eligible types | Ineligible types |
| --- | --- | ---: | --- | --- |
| `first_judge` / Qwen 7B | `data/evaluation/grading/calibration_first_judge_revised_reviewers_20261129/calibration.json` (`8cda98…2b6ce`) | 0.555 | fuzzy, single-fact | multi-hop; corpus-global absent from calibration |
| `second_judge` / Gemma 12B | `data/evaluation/grading/calibration_second_judge_final_20261129/calibration.json` (`eb2723…f4be`) | 0.763 | fuzzy, single-fact | multi-hop; corpus-global absent from calibration |

The team chose `second_judge` (Gemma 12B) as the final automated adjudicator for this fixed preliminary evaluation because its overall agreement with the existing human-adjudicated development reference was higher. Its binary label is the adopted final label for every fact, including the 577 preliminary and 21 graph-development facts on which the two judges disagree. It also resolves the seven Qwen `needs_review` preliminary labels: Gemma supplied a binary label for all seven.

## Run record

| Profile | Model digest/version | Prompt SHA256 | Overall kappa | By-type kappa and n | Run date | Decision |
| --- | --- | --- | ---: | --- | --- | --- |
| `first_judge` | Qwen `qwen2.5:7b`, Ollama ID `845dbda0ea48` | `42d92…bcf0` | 0.555 | fuzzy 0.610 / 24; multi-hop 0.104 / 34; single-fact 1.000 / 10; corpus-global n=0 | 2026-11-29 | Supporting first pass only |
| `second_judge` | Gemma `gemma4:12b`, Ollama ID `6114515d63c1` | `42d92…bcf0` | 0.763 | fuzzy 0.864 / 24; multi-hop 0.594 / 34; single-fact 1.000 / 10; corpus-global n=0 | 2026-11-29 | Team-selected final automated adjudicator |

## Final label sources

- Preliminary: `data/evaluation/grading/full_second_judge_final_20261129/preliminary.jsonl` — 160 answers / 1,296 facts / 0 `needs_review`; SHA256 `ed61a1…5d90f`.
- Graph development: `data/evaluation/grading/full_second_judge_final_20261129/graph_development.jsonl` — 24 answers / 68 facts / 0 `needs_review`; SHA256 `b41a02…2b5ed`.
- The corresponding Qwen files are retained as independent first-pass evidence and are not overwritten.

Store machine-readable outputs in a new, dated directory under `data/evaluation/grading/`. Keep each run's judge JSONL, calibration report, and a copy of its config together. Do not overwrite prior runs.
