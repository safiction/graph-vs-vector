# Answer grading rubric

Use the benchmark's original `gold_answer` and `answer_facts` for each question. Grade each fact independently against the candidate answer, not against the retrieved context. Context helps diagnose a failure afterwards, but the answer must itself state or clearly imply a required fact. Preserve the original facts and flag questionable references for review rather than silently changing the gold set.

## Fact labels

- **Satisfied (1):** the answer states or clearly implies the fact, including its necessary conditions, numbers, and relationships. Equivalent wording counts.
- **Not satisfied (0):** the answer omits the fact, gives insufficient detail, or contradicts it. Do not infer a missing fact from general plausibility.
- **Needs review:** the fact or reference is ambiguous or appears unsupported. Record the reason; resolve it before calculating the final score. Do not silently drop the fact or modify the reference for one system only.

Some benchmark facts are constraints, such as “must not claim X”. Treat a prohibition as satisfied when the answer does not make the forbidden claim, and not satisfied when it does. This does not substitute for separately required positive facts. Where a fact says “may mention”, do not penalize omission; if present, check that the stated detail is accurate. Record any ambiguity for joint review. Extra incorrect claims should be recorded separately, including contradictions not covered by a fact; the proposal's fact-fraction score alone may not capture them.

For a successfully generated answer with resolved labels, **correctness = satisfied facts / total gold facts**. **Fully correct** means all gold facts are satisfied. An abstention that omits required facts earns zero for those facts; a failed generation is a failure, not a successful answer with an invented score. Report failed attempts separately and define the treatment of failures in any aggregate before comparison. Questions without usable facts or unresolved labels are N/A pending review.

## Human review and LLM judge calibration

Keep retriever identities blinded from reviewers. The original protocol called for a balanced 40-answer human review, but the completed human reference contains 24 baseline development answers / 68 facts on three types. The final evaluation instead adopts automated Gemma labels under the explicit limitation in the [grading record](<grading_report.md>); a completed 40-answer four-type human review is not claimed.

An LLM may provide a first-pass label for each fact. Before using it on evaluation answers, compare its fact labels with the existing adjudicated human labels for the 24 baseline development answer attempts (68 facts). Report Cohen's kappa on binary fact labels, the number of included facts, and the number of `needs_review` labels excluded, both overall and for each question type represented. Kappa below 0.6 means that type requires manual grading under the project proposal. Kappa at or above 0.6 is necessary for considering automation for that type, but is not by itself evidence that a small calibration set is representative or that no human oversight is needed.

The existing development calibration includes single-fact, multi-hop, and fuzzy examples, but no corpus-global examples. Therefore it cannot authorize automated corpus-global grading. Obtain human labels on representative corpus-global development examples and recalibrate, or grade that type manually. The full evaluation must not be graded automatically for any type whose calibration is missing, undefined, or below threshold.

Use the fixed prompt in `docs/judge_prompt.md` and record each model/version, digest or quantization, endpoint, decoding settings, prompt hash, run date, and calibration output in `docs/grading_report.md`. Different reviewers may use different judge models by configuring separate profiles in `configs/grading_judges.json`; calibrate every profile independently. Preserve judge labels separately from human labels. The default is human resolution for `needs_review` labels and disagreements. The final team decision recorded in the [grading record](<grading_report.md>) instead adopts Gemma 12B as an automated adjudicator; resulting scores must be labelled automated, not human-adjudicated.

See the [failure policy](<failure_policy.md>) for failed-attempt, N/A, and aggregate handling. **Final reporting exception:** the work and runs are finished; the team retained Gemma's automated scores as-is despite multi-hop κ = 0.594 < 0.6 and absent corpus-global calibration. This is not compliance with the original manual fallback or a validation of those labels.
