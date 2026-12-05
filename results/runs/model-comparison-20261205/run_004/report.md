# Agent evaluation

Evaluated requirements: 50 | Model: qwen3.5:4b | Retrieval top-K: 5

Pipeline: agent

Failed audits: 0. Failed audits are INVALID predictions in the confusion matrix.

## Metrics

| Metric | Value |
| --- | --- |
| Verdict accuracy | 74.00% |
| Macro F1 | 0.7200 |
| Retrieval Hit@1 | 62.00% |
| Retrieval Hit@5 | 98.00% |
| Schema-valid rate (accepted verdicts / all requirements) | 100.00% |
| Citation membership / accepted verdicts (n=50) | 100.00% |
| Citation membership / all records (n=50) | 100.00% |
| Cited gold clause / all records | 82.00% |

## Per-class and detection scores

| Class / detection | Precision | Recall | F1 |
| --- | --- | --- | --- |
| Meets | 0.7826 | 0.8182 | 0.8000 |
| Partial | 0.6364 | 0.5000 | 0.5600 |
| Gap | 0.7500 | 0.8571 | 0.8000 |
| Gap detection | 0.7500 | 0.8571 | 0.8000 |
| Noncompliance detection (Gap + Partial) | 0.8519 | 0.8214 | 0.8364 |

## Confusion matrix (rows = human verdicts; columns = model verdicts)

| Human / model | Meets | Partial | Gap | INVALID |
| --- | --- | --- | --- | --- |
| Meets | 18 | 4 | 0 | 0 |
| Partial | 3 | 7 | 4 | 0 |
| Gap | 2 | 0 | 12 | 0 |

Citation groundedness measures only whether the cited clause ID belongs to the retrieved set. It does not measure evidence quality or establish overall compliance. The accepted-verdict denominator excludes failed audits (N/A if none are accepted); the all-record denominator includes failures as ungrounded. Schema-valid rate is the existing accepted-verdict rate, not a separate measurement of JSON/schema validity.
