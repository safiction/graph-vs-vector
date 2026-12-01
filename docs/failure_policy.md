# Failure and N/A policy

This is the policy used for the completed final paired evaluation: 160 successful answers, no technical failures, 14 retained capped answers and complete adopted binary labels. The [grading record](<grading_report.md>) documents the explicit calibration exception; accepting those automated scores does not validate them as human correctness.

## Generation failures

- Keep a failed generation as a failed attempt with its recorded status and error. Report the number and rate of failed attempts for each retriever and question type.
- Do not assign a factual-correctness score to an answer that was never generated. Report correctness among successfully generated and fully graded answers separately from the failure rate; also provide the attempt counts so the denominator is visible.
- Do not silently retry, drop, or relabel failures. Any retry requires a separately agreed technical retry rule and a new, traceable attempt record.

## N/A and incomplete labels

- Missing or unavailable gold documents make document coverage N/A for that question. They do not automatically make answer correctness N/A; grade the generated answer against its gold facts as usual.
- Use correctness N/A only when there are no usable gold facts or the reference itself cannot be judged. Record the reason and resolve questionable references consistently across systems before aggregation.
- Keep `needs_review`, unanswered, ungraded, and failed distinct. Blank labels are not zeros. A fact or answer with unresolved labels is excluded from final correctness until adjudicated and its unresolved count is reported.
- A successful abstention is graded against required facts; omitted required facts receive 0 under the rubric. It is not a generation failure.
- An answer that reaches the fixed output cap is still a successful generated attempt. Preserve its cap flag and grade its saved text normally; missing required facts receive 0. Do not mark it N/A or selectively rerun it solely because it was capped. Report capped-answer counts separately by retriever and split.

## Aggregation

For each retriever and question type, report (1) number of attempts, (2) successful and failed attempts, (3) number of answers with resolved correctness, (4) mean fact-level correctness among those resolved successful answers, and (5) N/A/unresolved counts. Also report full-answer accuracy if used, defined as the fraction of resolved successful answers with every fact satisfied. Never blend coverage N/A into correctness.
