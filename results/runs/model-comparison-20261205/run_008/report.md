# Agent evaluation

Evaluated requirements: 50 | Model: gemma4:e4b | Retrieval top-K: 5

Pipeline: agent

Failed audits: 0. Failed audits are INVALID predictions in the confusion matrix.

## Metrics

| Metric | Value |
| --- | --- |
| Verdict accuracy | 62.00% |
| Macro F1 | 0.6184 |
| Retrieval Hit@1 | 62.00% |
| Retrieval Hit@5 | 98.00% |
| Schema-valid rate (accepted verdicts / all requirements) | 100.00% |
| Citation membership / accepted verdicts (n=50) | 100.00% |
| Citation membership / all records (n=50) | 100.00% |
| Cited gold clause / all records | 86.00% |

## Per-class and detection scores

| Class / detection | Precision | Recall | F1 |
| --- | --- | --- | --- |
| Meets | 1.0000 | 0.5455 | 0.7059 |
| Partial | 0.4194 | 0.9286 | 0.5778 |
| Gap | 0.8571 | 0.4286 | 0.5714 |
| Gap detection | 0.8571 | 0.4286 | 0.5714 |
| Noncompliance detection (Gap + Partial) | 0.7368 | 1.0000 | 0.8485 |

## Confusion matrix (rows = human verdicts; columns = model verdicts)

| Human / model | Meets | Partial | Gap | INVALID |
| --- | --- | --- | --- | --- |
| Meets | 12 | 10 | 0 | 0 |
| Partial | 0 | 13 | 1 | 0 |
| Gap | 0 | 8 | 6 | 0 |

Citation groundedness measures only whether the cited clause ID belongs to the retrieved set. It does not measure evidence quality or establish overall compliance. The accepted-verdict denominator excludes failed audits (N/A if none are accepted); the all-record denominator includes failures as ungrounded. Schema-valid rate is the existing accepted-verdict rate, not a separate measurement of JSON/schema validity.
