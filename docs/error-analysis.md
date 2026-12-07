# Qualitative Baseline/Agent error analysis

This offline workflow reads saved `config.json`, `audit_records.json`, and
`predictions.csv` files under a model-comparison directory. It does not run a
model, build an index, change benchmark labels, or overwrite published results.
It uses only the Python standard library (Python 3.10+).

From the repository root:

```bash
python scripts/analyze_errors.py --notes docs/reviews/model_comparison_20261205.json --out results/qualitative_model_comparison
```

That command reproduces the checked-in analysis. To try it again, use a new
`--out` path, for example `results/runs/error-analysis-trial-1`. Existing output
directories are rejected. Input defaults are the December 5 model-comparison
suite, `data/npr7150_ground_truth_benchmark.csv`, and the corrected NASA corpus
`data/npr-7150-2d-requirements_fixed.csv`.

For another suite:

```bash
python scripts/analyze_errors.py --runs results/runs/another-comparison --benchmark data/npr7150_ground_truth_benchmark.csv --clauses data/npr-7150-2d-requirements_fixed.csv --out results/runs/another-review
```

Each immediate `run_*` directory must contain configuration and an array of
canonical Baseline/Agent audit records. Saved prediction CSVs, when present,
are cross-checked against those records. IDs must be unique, cover the full
benchmark, and match requirement text exactly; failed assessments remain as
`verdict: null`. Row order does not matter. Duplicate model/pipeline pairs are
rejected as ambiguous: select one configuration per model/pipeline for pairing.
Config differences remain visible in the summary; they can confound comparisons.

## Outputs

- `case_analysis.csv`: all records with human/model labels, clause texts,
  evidence, rationales, missing elements, raw errors, and observable flags.
- `review_queue.csv`: every flagged record, including correct verdicts with
  reference-citation or evidence issues. Some flags are review questions, not
  established semantic errors.
- `comparison.csv`: per-model, per-requirement paired outcomes (both correct,
  Agent corrects Baseline, Agent regresses, both incorrect).
- `summary.json`: per-run counts, error messages, verdict transitions, model
  configurations, input paths, and SHA-256 provenance (UTF-8 text, normalized
  line endings and optional BOM removed, so Windows/Linux checkouts agree).
- `report.md`: counts, paired comparison, selected qualitative examples, main
  weaknesses, suggested experiments, and limitations.

## Interpretation and review

Observable checks are computed from saved fields. Citation membership, a
reference-clause mismatch, and evidence text provenance are separate checks.
Source evidence is checked as a substring after case/whitespace normalization;
this does not establish relevance, entailment, or overall compliance. Empty
evidence on an accepted verdict is flagged; absent evidence on a failed workflow
is not presented as an accepted-answer evidence omission.

No missing-evidence or source-text-mismatch flags were found in accepted
December 5 outputs. Evidence was copied from source by the current pipeline.
The review instead finds mistakes interpreting obligations despite valid source
evidence, along with clause-selection and Agent-completion problems.

The example notes in `docs/reviews/model_comparison_20261205.json` are an
AI-assisted desk review, not domain-validated judgments or new labels. Each note
separates observation, possible explanation, and suggested improvement. The
notes are bound to exact input hashes; using them with changed input files is
rejected. For a new suite, omit `--notes`, review the queue, and author new notes
using the generated `summary.json`'s `input_sha256` as `source_sha256`.

Review each case against requirement wording, reference/cited clause text, human
rationale, model rationale, and recorded errors. Add semantic tags and hypotheses
only where the artifacts support them. Ask an independent domain reviewer to
adjudicate disputed Partial/Gap boundaries and note applicability. Do not change
the benchmark merely to match a model. Saved runs lack complete internal tool
traces, so some workflow root causes remain unknown.

Only one relevant reference is labeled per benchmark item. Repeated evaluation
of the same 50 requirements does not provide independent observations or prove
generalization. Compare Baseline and Agent within a model; token budgets and
orchestration differ, so these are descriptive comparisons, not controlled
causal estimates.

## Tests

```bash
python -m unittest discover -s tests -p test_error_analysis.py -v
```

Tests use synthetic errors, output/provenance checks, and the saved 400-record
comparison suite. They require no model or third-party Python packages.
