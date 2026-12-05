# Agent evaluation

Evaluated requirements: 50 | Model: nemotron-3-nano:4b | Retrieval top-K: 5

Pipeline: agent

Failed audits: 5. Failed audits are INVALID predictions in the confusion matrix.

## Metrics

| Metric | Value |
| --- | --- |
| Verdict accuracy | 68.00% |
| Macro F1 | 0.6706 |
| Retrieval Hit@1 | 62.00% |
| Retrieval Hit@5 | 96.00% |
| Schema-valid rate (accepted verdicts / all requirements) | 90.00% |
| Citation membership / accepted verdicts (n=45) | 100.00% |
| Citation membership / all records (n=50) | 90.00% |
| Cited gold clause / all records | 60.00% |

## Per-class and detection scores

| Class / detection | Precision | Recall | F1 |
| --- | --- | --- | --- |
| Meets | 0.7241 | 0.9545 | 0.8235 |
| Partial | 0.6667 | 0.4286 | 0.5217 |
| Gap | 1.0000 | 0.5000 | 0.6667 |
| Gap detection | 1.0000 | 0.5000 | 0.6667 |
| Noncompliance detection (Gap + Partial) | 1.0000 | 0.5714 | 0.7273 |

## Confusion matrix (rows = human verdicts; columns = model verdicts)

| Human / model | Meets | Partial | Gap | INVALID |
| --- | --- | --- | --- | --- |
| Meets | 21 | 0 | 0 | 1 |
| Partial | 6 | 6 | 0 | 2 |
| Gap | 2 | 3 | 7 | 2 |

Citation groundedness measures only whether the cited clause ID belongs to the retrieved set. It does not measure evidence quality or establish overall compliance. The accepted-verdict denominator excludes failed audits (N/A if none are accepted); the all-record denominator includes failures as ungrounded. Schema-valid rate is the existing accepted-verdict rate, not a separate measurement of JSON/schema validity.
