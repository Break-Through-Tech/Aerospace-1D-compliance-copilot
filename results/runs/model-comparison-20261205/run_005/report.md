# Canonical RAG evaluation

Evaluated requirements: 50 | Model: nemotron-3-nano:4b | Retrieval top-K: 5

Pipeline: baseline

Failed audits: 0. Failed audits are INVALID predictions in the confusion matrix.

## Metrics

| Metric | Value |
| --- | --- |
| Verdict accuracy | 78.00% |
| Macro F1 | 0.7563 |
| Retrieval Hit@1 | 62.00% |
| Retrieval Hit@5 | 98.00% |
| Schema-valid rate (accepted verdicts / all requirements) | 100.00% |
| Citation membership / accepted verdicts (n=50) | 100.00% |
| Citation membership / all records (n=50) | 100.00% |
| Cited gold clause / all records | 66.00% |

## Per-class and detection scores

| Class / detection | Precision | Recall | F1 |
| --- | --- | --- | --- |
| Meets | 0.7333 | 1.0000 | 0.8462 |
| Partial | 0.7273 | 0.5714 | 0.6400 |
| Gap | 1.0000 | 0.6429 | 0.7826 |
| Gap detection | 1.0000 | 0.6429 | 0.7826 |
| Noncompliance detection (Gap + Partial) | 1.0000 | 0.7143 | 0.8333 |

## Confusion matrix (rows = human verdicts; columns = model verdicts)

| Human / model | Meets | Partial | Gap | INVALID |
| --- | --- | --- | --- | --- |
| Meets | 22 | 0 | 0 | 0 |
| Partial | 6 | 8 | 0 | 0 |
| Gap | 2 | 3 | 9 | 0 |

Citation groundedness measures only whether the cited clause ID belongs to the retrieved set. It does not measure evidence quality or establish overall compliance. The accepted-verdict denominator excludes failed audits (N/A if none are accepted); the all-record denominator includes failures as ungrounded. Schema-valid rate is the existing accepted-verdict rate, not a separate measurement of JSON/schema validity.
