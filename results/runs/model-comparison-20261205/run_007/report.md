# Canonical RAG evaluation

Evaluated requirements: 50 | Model: gemma4:e4b | Retrieval top-K: 5

Pipeline: baseline

Failed audits: 0. Failed audits are INVALID predictions in the confusion matrix.

## Metrics

| Metric | Value |
| --- | --- |
| Verdict accuracy | 68.00% |
| Macro F1 | 0.6859 |
| Retrieval Hit@1 | 62.00% |
| Retrieval Hit@5 | 98.00% |
| Schema-valid rate (accepted verdicts / all requirements) | 100.00% |
| Citation membership / accepted verdicts (n=50) | 100.00% |
| Citation membership / all records (n=50) | 100.00% |
| Cited gold clause / all records | 84.00% |

## Per-class and detection scores

| Class / detection | Precision | Recall | F1 |
| --- | --- | --- | --- |
| Meets | 1.0000 | 0.5909 | 0.7429 |
| Partial | 0.4643 | 0.9286 | 0.6190 |
| Gap | 0.8889 | 0.5714 | 0.6957 |
| Gap detection | 0.8889 | 0.5714 | 0.6957 |
| Noncompliance detection (Gap + Partial) | 0.7568 | 1.0000 | 0.8615 |

## Confusion matrix (rows = human verdicts; columns = model verdicts)

| Human / model | Meets | Partial | Gap | INVALID |
| --- | --- | --- | --- | --- |
| Meets | 13 | 9 | 0 | 0 |
| Partial | 0 | 13 | 1 | 0 |
| Gap | 0 | 6 | 8 | 0 |

Citation groundedness measures only whether the cited clause ID belongs to the retrieved set. It does not measure evidence quality or establish overall compliance. The accepted-verdict denominator excludes failed audits (N/A if none are accepted); the all-record denominator includes failures as ungrounded. Schema-valid rate is the existing accepted-verdict rate, not a separate measurement of JSON/schema validity.
