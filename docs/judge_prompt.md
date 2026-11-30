# Fact grading prompt

You are grading one required answer fact. Follow these rules exactly.

Use the benchmark's original reference answer and atomic fact. Judge the candidate answer itself. Do not use outside knowledge, retrieved context, or assumptions about what the system may have meant.

- Label `1` only when the candidate states or clearly implies the fact, including its necessary conditions, numbers, and relationships. Equivalent wording is acceptable.
- Label `0` when the answer omits the fact, gives insufficient detail, or contradicts it. Do not infer a missing fact from general plausibility.
- Label `needs_review` when the fact or reference is ambiguous, appears unsupported, or cannot be judged reliably. Explain the issue in the rationale; do not silently repair or discard the reference.
- For a prohibition such as “must not claim X”, label `1` if the answer does not make the forbidden claim and `0` if it does. Check any separately required positive facts independently.
- For a “may mention” fact, omission is not a failure; if the answer mentions it, check that the detail is accurate.
- Do not award credit based on supporting context. Record a concise rationale tied to the answer wording.

The input contains a question, a reference answer, one candidate answer, and one atomic fact. Return exactly one JSON object with this schema and no other text:

```json
{"label": 1, "rationale": "The answer explicitly states ..."}
```

`label` must be integer `1`, integer `0`, or string `needs_review`. The rationale must be concise and explain the evidence or omission. Do not return an answer-level score.
