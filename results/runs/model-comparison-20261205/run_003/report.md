# Canonical RAG evaluation

Evaluated requirements: 50 | Model: qwen3.5:4b | Retrieval top-K: 5

Pipeline: baseline

Failed audits: 0. Failed audits are INVALID predictions in the confusion matrix.

## Metrics

| Metric | Value |
| --- | --- |
| Verdict accuracy | 74.00% |
| Macro F1 | 0.7070 |
| Retrieval Hit@1 | 62.00% |
| Retrieval Hit@5 | 98.00% |
| Schema-valid rate (accepted verdicts / all requirements) | 100.00% |
| Citation membership / accepted verdicts (n=50) | 100.00% |
| Citation membership / all records (n=50) | 100.00% |
| Cited gold clause / all records | 82.00% |

## Per-class and detection scores

| Class / detection | Precision | Recall | F1 |
| --- | --- | --- | --- |
| Meets | 0.7407 | 0.9091 | 0.8163 |
| Partial | 0.8571 | 0.4286 | 0.5714 |
| Gap | 0.6875 | 0.7857 | 0.7333 |
| Gap detection | 0.6875 | 0.7857 | 0.7333 |
| Noncompliance detection (Gap + Partial) | 0.9130 | 0.7500 | 0.8235 |

## Confusion matrix (rows = human verdicts; columns = model verdicts)

| Human / model | Meets | Partial | Gap | INVALID |
| --- | --- | --- | --- | --- |
| Meets | 20 | 1 | 1 | 0 |
| Partial | 4 | 6 | 4 | 0 |
| Gap | 3 | 0 | 11 | 0 |

Citation groundedness measures only whether the cited clause ID belongs to the retrieved set. It does not measure evidence quality or establish overall compliance. The accepted-verdict denominator excludes failed audits (N/A if none are accepted); the all-record denominator includes failures as ungrounded. Schema-valid rate is the existing accepted-verdict rate, not a separate measurement of JSON/schema validity.
