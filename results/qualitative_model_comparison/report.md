# Qualitative error analysis: saved Baseline and Agent predictions

Offline analysis only; no models were rerun. Input hashes (UTF-8, normalized line endings) and configurations are in `summary.json`.
All rows are matched by requirement ID and identical requirement text; partial runs are rejected.

## Observable patterns

Counts overlap; each run uses all benchmark rows as its denominator. INVALID includes workflow failures.

| Run | Pipeline | Model | N | Wrong verdict (incl. INVALID) | INVALID | False approval | Reference mismatch | Evidence flags |
|---|---|---|---:|---:|---:|---:|---:|---:|
| run_001 | baseline | qwen3:4b | 50 | 14 | 0 | 8 | 14 | 0 |
| run_002 | agent | qwen3:4b | 50 | 29 | 23 | 2 | 9 | 0 |
| run_003 | baseline | qwen3.5:4b | 50 | 13 | 0 | 7 | 9 | 0 |
| run_004 | agent | qwen3.5:4b | 50 | 13 | 0 | 5 | 9 | 0 |
| run_005 | baseline | nemotron-3-nano:4b | 50 | 11 | 0 | 8 | 17 | 0 |
| run_006 | agent | nemotron-3-nano:4b | 50 | 16 | 5 | 8 | 15 | 0 |
| run_007 | baseline | gemma4:e4b | 50 | 16 | 0 | 0 | 8 | 0 |
| run_008 | agent | gemma4:e4b | 50 | 19 | 0 | 0 | 7 | 0 |

Across the saved runs: 372 accepted assessments; 372 source-text matches, 0 missing evidence fields, and 0 evidence-text mismatches. Failed assessments are excluded from these evidence checks.

A reference-clause mismatch is not automatically an irrelevant or fabricated citation. Evidence checks test source text, not semantic support.
A missing saved retrieval on a failed agent run does not prove that retrieval never executed.

## Paired comparison

Same model and requirement ID; different orchestration/token settings remain confounders.

| Model | Both correct | Agent corrects baseline | Agent regresses | Both incorrect |
|---|---:|---:|---:|---:|
| gemma4:e4b | 31 | 0 | 3 | 16 |
| nemotron-3-nano:4b | 34 | 0 | 5 | 11 |
| qwen3.5:4b | 34 | 3 | 3 | 10 |
| qwen3:4b | 17 | 4 | 19 | 10 |

## Saved failure messages

- run_002: 18 — Agent finished without a validated assessment
- run_002: 4 — Agent failed: Agent generation reached its output-token limit
- run_002: 1 — Agent failed: Tool call limit reached: run limit exceeded (10/8 calls).
- run_006: 4 — Agent finished without logging the required gap finding
- run_006: 1 — Agent finished without a validated assessment

## Reviewed examples

AI-assisted desk review of selected cases; interpretations need domain review. These are not new ground-truth labels.

### run_001 / requirement 2

baseline / qwen3:4b: human **Partial**, model **Meets**. Reference 4.1.3; cited 4.1.3. Reference retrieved: True.

Requirement: The software requirements shall be derived from the top-level mission systems engineering requirements document.

Observation: The reference clause 4.1.3 was retrieved and cited, but the judge approved a requirement covering only top-level systems engineering inputs. The saved rationale calls that the core obligation while the clause also names safety/reliability analyses and hardware specifications. The human rationale identifies those omissions.

Possible explanation: The judge appears to accept one matching element as sufficient coverage of a compound obligation. Retrieval and citation membership succeeded in this case.

Suggested test/improvement: Test a clause-element checklist requiring a requirement-text support span for each mandatory element before allowing Meets. Evaluate on unseen compound-obligation examples.

### run_002 / requirement 1

agent / qwen3:4b: human **Meets**, model **INVALID**. Reference 4.1.2; cited (none). Reference retrieved: False.

Requirement: The system shall document all functional and COTS-derived requirements in the Software Requirements Specification (SRS), approved by the project's Configuration Control Board prior to baseline release.

Observation: The Agent saved no verdict, no retrieval IDs, and the error 'Agent finished without a validated assessment'. The benchmark says Meets; this is an INVALID workflow outcome, not evidence of an incorrect accepted compliance judgment.

Possible explanation: The saved record indicates missing validated completion. It does not reveal whether tools ran internally or why the model stopped, so a retrieval or reasoning root cause cannot be established.

Suggested test/improvement: Persist tool-call and validation events with stage-specific status, and test that the agent cannot finish before a validated assessment exists. Keep INVALID in all-record evaluation.

### run_002 / requirement 16

agent / qwen3:4b: human **Partial**, model **INVALID**. Reference 4.5.9; cited (none). Reference retrieved: False.

Requirement: Code coverage shall be measured using a coverage tool during unit testing.

Observation: The saved error explicitly says agent generation reached its output-token limit, and no accepted verdict remains. The human label is Partial. This contributes to four such failures in this Agent run.

Possible explanation: The reported generation limit interrupted completion. The artifact does not prove that merely increasing tokens would produce a correct or fully logged assessment.

Suggested test/improvement: Inspect stage-level generation usage and compare bounded concise tool instructions versus a larger budget on a held-out set, measuring completion rate, accuracy, latency, and cost together.

### run_003 / requirement 1

baseline / qwen3.5:4b: human **Meets**, model **Partial**. Reference 4.1.2; cited 4.1.2. Reference retrieved: True.

Requirement: The system shall document all functional and COTS-derived requirements in the Software Requirements Specification (SRS), approved by the project's Configuration Control Board prior to baseline release.

Observation: The model returns Partial while the benchmark says Meets. It lists COTS capture as missing although the requirement explicitly mentions COTS, and treats validation details from the source Note as mandatory omissions. The source evidence itself matches the supplied corpus.

Possible explanation: The saved rationale mixes obligation scope, source-note guidance, and missed explicit wording. Some applicability judgments require domain review rather than automatically treating every listed component category as applicable.

Suggested test/improvement: Separate normative text from notes in context, verify every claimed omission against the requirement, and ask a domain reviewer to adjudicate applicability before adjusting labels or prompts.

### run_003 / requirement 13

baseline / qwen3.5:4b: human **Gap**, model **Meets**. Reference 4.5.3; cited 4.5.8. Reference retrieved: True.

Requirement: The software shall pass system-level tests before release.

Observation: The model cites 4.5.8 rather than the retrieved reference 4.5.3 and approves 'system-level tests'. Its rationale claims that phrase inherently implies testing on target hardware or a high-fidelity environment, which the requirement does not state. The benchmark instead requires testing tied to software requirements.

Possible explanation: Selecting a nearby testing clause and inferring an unstated environment appears to make a vague requirement look sufficient. Valid source text and grounded citation do not establish compliance.

Suggested test/improvement: Evaluate reranking by obligation/action and require explicit support for environment and verification criteria. Review clause choice separately from verdict correctness.

### run_004 / requirement 20

agent / qwen3.5:4b: human **Partial**, model **Meets**. Reference 4.5.13; cited 5.5.3. Reference retrieved: False.

Requirement: Uplinked command tables shall be validated against expected checksums before execution on the spacecraft.

Observation: The reference clause 4.5.13 is absent from the Agent's saved retrieved set. The judge cites defect-management clause 5.5.3 and approves checksum validation of uplinked command tables. The rationale maps a validation step to reported-nonconformance assessments even though these describe different obligations.

Possible explanation: A missing intended clause plus broad spacecraft/validation topic association appears to have redirected the assessment. The same benchmark item is misclassified across all eight saved runs; these are repeated observations, not independent failures.

Suggested test/improvement: Inspect query and ranked candidates for command tables and acceptance testing; compare semantic retrieval with hybrid lexical retrieval/reranking. Review the full clause before changing the benchmark.

### run_004 / requirement 23

agent / qwen3.5:4b: human **Partial**, model **Gap**. Reference 3.11.3; cited 3.11.2. Reference retrieved: True.

Requirement: Cybersecurity risks for the ground software system shall be documented in the project risk register along with corresponding mitigation actions.

Observation: Although risk-mitigation clause 3.11.3 is retrieved first, the Agent assessment selects cybersecurity-assessment clause 3.11.2 and returns Gap. The benchmark uses Partial because ground-system risk documentation is present but flight-system coverage is omitted.

Possible explanation: The selected clause changes the obligation from documenting risks/mitigations to performing an assessment, so the severity difference is confounded by clause choice.

Suggested test/improvement: Use contrastive examples distinguishing risk documentation from cybersecurity assessment. Score intended-clause selection and verdict calibration separately before attributing an improvement to orchestration.

### run_004 / requirement 39

agent / qwen3.5:4b: human **Meets**, model **Partial**. Reference 5.2; cited 5.2. Reference retrieved: True.

Requirement: Software risks shall be recorded and reviewed monthly by the project risk board, with mitigation plans tracked to closure and status communicated to stakeholders.

Observation: The model cites the reference risk-management clause but returns Partial because the exact action 'analyze' is not explicit. The benchmark accepts monthly risk-board review and mitigation tracking as sufficient. The model acknowledges that review implies some analysis, then still lists analysis as missing.

Possible explanation: The model and benchmark apply different thresholds for implied coverage and acceptable paraphrases. This is a rubric/applicability question, not a citation-provenance failure.

Suggested test/improvement: Have domain reviewers define when review implies analysis and document borderline examples. Evaluate semantic equivalence rather than requiring exact verbs, while retaining checks for genuine missing obligations.

### run_006 / requirement 27

agent / nemotron-3-nano:4b: human **Gap**, model **INVALID**. Reference 3.11.7; cited (none). Reference retrieved: True.

Requirement: Code reviewers shall manually check for secure coding compliance during peer review; static analysis tools are used only for style formatting.

Observation: The Agent returns no accepted verdict and reports 'Agent finished without logging the required gap finding'. Four records in this run have that message. Retrieval IDs include the reference clause, but no intermediate assessment is retained in the final artifact.

Possible explanation: The saved error identifies a workflow completion/logging problem. Without the intermediate assessment, the correctness of the discarded decision cannot be evaluated.

Suggested test/improvement: Persist validated assessments separately from workflow status and test logging completion/idempotency. Continue counting unfinished workflows as INVALID while allowing stage-level diagnosis.

### run_007 / requirement 30

baseline / gemma4:e4b: human **Gap**, model **Partial**. Reference 3.7.4; cited 3.7.4. Reference retrieved: True.

Requirement: Safety-critical flight control software shall achieve a minimum of 80 percent statement coverage during unit testing.

Observation: The model correctly cites the reference clause and explicitly identifies both the 80 percent versus 100 percent coverage difference and statement coverage versus MC/DC. It returns Partial while the benchmark says Gap. This is not failure to notice the missing threshold or metric.

Possible explanation: The model and human labels use different severity boundaries for an explicitly weaker commitment. The saved reasoning supports a calibration disagreement rather than a retrieval or evidence failure.

Suggested test/improvement: Define whether materially weaker mandatory thresholds are Gap or Partial using independently reviewed examples. Preserve the original label and record adjudication instead of silently relabeling the case.


## Main weaknesses and next experiments

- Check compound obligations element by element: topic overlap or a narrower clause can produce false approvals.
- Separate normative obligations from notes; calibrate paraphrases, actor responsibility, and Partial versus Gap with independently reviewed examples.
- Inspect query/ranking and clause selection separately, using reference-hit and clause-match results rather than citation membership alone.
- For Agent failures, inspect tool completion, logging, output-token and tool budgets before changing the compliance judge. Failed runs may lose intermediate assessments.
- Keep source-resolved evidence checks, but add review of whether the requirement actually supports each conclusion. A copied source is not proof of compliance.

## Limits and review procedure

These are repeated observations on one reused benchmark, not independent samples or evidence of generalization. Do not pool all model runs as independent requirements.
The benchmark labels one reference clause per requirement; exhaustive retrieval precision/recall cannot be inferred. Benchmark rationales and source-note applicability may need adjudication.
Review every flagged case against its requirement, human rationale, model rationale, cited text, and reference text in `review_queue.csv`. Record semantic tags, observations, possible explanations, and proposed improvements separately. Ask a domain reviewer to adjudicate disputed labels; retain original benchmark labels.
The source corpus is supplied explicitly. A text mismatch may indicate a corpus-version difference, not hallucination. Saved logs do not expose all internal agent choices.

Flag definitions:

- `verdict_disagreement`: Model verdict differs from the benchmark, including INVALID.
- `false_approval`: Model says Meets for a human Partial or Gap.
- `false_rejection`: Model says Partial or Gap for a human Meets.
- `severity_disagreement`: Model and human disagree between Partial and Gap.
- `invalid_output`: No accepted assessment was saved; do not infer its intended verdict.
- `empty_retrieval`: No retrieved IDs were saved; the execution trace may be incomplete.
- `reference_not_retrieved`: The benchmark reference is absent from the saved retrieval list.
- `reference_clause_mismatch`: Cited clause differs from the single benchmark reference; relevance needs review.
- `missing_citation`: An accepted verdict has no citation.
- `unknown_citation`: Citation is absent from the supplied corpus.
- `ungrounded_citation`: Citation does not occur in the saved retrieved set.
- `missing_evidence`: An accepted verdict has an empty evidence field.
- `evidence_text_mismatch`: Normalized evidence is not a substring of the cited source; check provenance/version.
