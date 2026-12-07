"""Offline review of saved Baseline/Agent audits. No model or vector-store imports."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

LABELS = ("Meets", "Partial", "Gap")
PATTERNS = {
    "verdict_disagreement": "Model verdict differs from the benchmark, including INVALID.",
    "false_approval": "Model says Meets for a human Partial or Gap.",
    "false_rejection": "Model says Partial or Gap for a human Meets.",
    "severity_disagreement": "Model and human disagree between Partial and Gap.",
    "invalid_output": "No accepted assessment was saved; do not infer its intended verdict.",
    "empty_retrieval": "No retrieved IDs were saved; the execution trace may be incomplete.",
    "reference_not_retrieved": "The benchmark reference is absent from the saved retrieval list.",
    "reference_clause_mismatch": "Cited clause differs from the single benchmark reference; relevance needs review.",
    "missing_citation": "An accepted verdict has no citation.",
    "unknown_citation": "Citation is absent from the supplied corpus.",
    "ungrounded_citation": "Citation does not occur in the saved retrieved set.",
    "missing_evidence": "An accepted verdict has an empty evidence field.",
    "evidence_text_mismatch": "Normalized evidence is not a substring of the cited source; check provenance/version.",
}
CASE_FIELDS = [
    "run", "pipeline", "model", "requirement_id", "requirement_text", "human_verdict",
    "model_verdict", "reference_clause", "model_clause", "retrieved_clause_ids",
    "retrieval_success", "citation_matches_reference", "citation_in_retrieved", "evidence_check",
    "human_rationale", "model_rationale", "missing_elements", "evidence", "reference_text",
    "cited_text", "audit_error", "flags", "review_tags", "observation", "hypothesis", "improvement",
]


def fingerprint(path):
    """Hash UTF-8 text with universal newlines so Git checkouts agree across OSes."""
    text = Path(path).read_text(encoding="utf-8-sig")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def index_rows(rows, key, context):
    indexed = {}
    for row in rows:
        value = row.get(key)
        if not isinstance(value, str) or not value.strip() or value in indexed:
            raise ValueError(f"{context}: blank, non-string, or duplicate {key}: {value!r}")
        indexed[value] = row
    if not indexed:
        raise ValueError(f"{context}: empty input")
    return indexed


def read_table(path, key, required):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not required <= set(reader.fieldnames or []):
            raise ValueError(f"{path}: missing required columns {sorted(required)}")
        return index_rows(list(reader), key, str(path))


def normalized(text):
    return " ".join(text.casefold().split())


def analyze_record(run, config, gold, record, corpus):
    """Observable checks only. Semantic causes are supplied as explicit review notes."""
    req_id = gold["requirement_id"]
    if record.get("requirement_text") != gold["requirement_text"]:
        raise ValueError(f"{run}/{req_id}: requirement text mismatch")
    if record.get("error") is not None and not isinstance(record["error"], str):
        raise ValueError(f"{run}/{req_id}: error must be text or null")
    if gold["label"] not in LABELS or gold["clause_id"] not in corpus:
        raise ValueError(f"{run}/{req_id}: unknown benchmark label or reference clause")
    retrieved = record.get("retrieved_clause_ids")
    if not isinstance(retrieved, list) or any(not isinstance(c, str) or not c.strip() for c in retrieved):
        raise ValueError(f"{run}/{req_id}: retrieved_clause_ids must be a list of nonblank strings")
    verdict = record.get("verdict")
    if verdict is not None and not isinstance(verdict, dict):
        raise ValueError(f"{run}/{req_id}: verdict must be an object or null")
    if verdict is not None and verdict.get("verdict") not in LABELS:
        raise ValueError(f"{run}/{req_id}: unknown model verdict")
    predicted = verdict["verdict"] if verdict is not None else "INVALID"
    clause = verdict.get("clause_id", "") if verdict is not None else ""
    evidence = verdict.get("evidence", "") if verdict is not None else ""
    missing = verdict.get("missing_elements", []) if verdict is not None else []
    rationale = verdict.get("rationale", "") if verdict is not None else ""
    if (not all(isinstance(v, str) for v in (clause, evidence, rationale))
            or not isinstance(missing, list) or any(not isinstance(v, str) for v in missing)):
        raise ValueError(f"{run}/{req_id}: malformed verdict fields")
    found = gold["clause_id"] in retrieved
    flags = []
    if predicted != gold["label"]:
        flags.append("verdict_disagreement")
    if predicted == "Meets" and gold["label"] != "Meets":
        flags.append("false_approval")
    elif predicted in ("Partial", "Gap") and gold["label"] == "Meets":
        flags.append("false_rejection")
    elif predicted in ("Partial", "Gap") and gold["label"] in ("Partial", "Gap") and predicted != gold["label"]:
        flags.append("severity_disagreement")
    if not retrieved:
        flags.append("empty_retrieval")
    if not found:
        flags.append("reference_not_retrieved")
    if verdict is None:
        flags.append("invalid_output")
        evidence_check = "not_applicable_invalid"
    else:
        if not clause.strip():
            flags.append("missing_citation")
        else:
            if clause != gold["clause_id"]:
                flags.append("reference_clause_mismatch")
            if clause not in corpus:
                flags.append("unknown_citation")
            if clause not in retrieved:
                flags.append("ungrounded_citation")
        if not evidence.strip():
            flags.append("missing_evidence")
            evidence_check = "missing"
        elif clause not in corpus:
            evidence_check = "unverifiable_unknown_citation"
        elif normalized(evidence) not in normalized(corpus[clause]["requirement"]):
            flags.append("evidence_text_mismatch")
            evidence_check = "text_mismatch"
        else:
            evidence_check = "source_text_match"
    return dict(
        run=run, pipeline=config["pipeline"], model=config["model"], requirement_id=req_id,
        requirement_text=gold["requirement_text"], human_verdict=gold["label"], model_verdict=predicted,
        reference_clause=gold["clause_id"], model_clause=clause, retrieved_clause_ids=",".join(retrieved),
        retrieval_success=found, citation_matches_reference=bool(clause and clause == gold["clause_id"]),
        citation_in_retrieved=bool(clause and clause in retrieved), evidence_check=evidence_check,
        human_rationale=gold["rationale"], model_rationale=rationale, missing_elements=" | ".join(missing),
        evidence=evidence, reference_text=corpus[gold["clause_id"]]["requirement"],
        cited_text=corpus.get(clause, {}).get("requirement", ""), audit_error=record.get("error") or "",
        flags=";".join(flags), review_tags="", observation="", hypothesis="", improvement="",
    )


def compare_cases(cases):
    grouped = defaultdict(dict)
    for case in cases:
        key = (case["model"], case["requirement_id"])
        pipeline = case["pipeline"]
        if pipeline in grouped[key]:
            raise ValueError(f"Ambiguous comparison: multiple {pipeline} runs for {key}")
        grouped[key][pipeline] = case
    result = []
    for (model, req_id), pair in grouped.items():
        if set(pair) != {"baseline", "agent"}:
            continue
        baseline, agent = pair["baseline"], pair["agent"]
        b_ok = baseline["human_verdict"] == baseline["model_verdict"]
        a_ok = agent["human_verdict"] == agent["model_verdict"]
        outcome = ("both_correct" if b_ok and a_ok else "agent_corrects_baseline" if a_ok
                   else "agent_regresses" if b_ok else "both_incorrect")
        result.append(dict(model=model, requirement_id=req_id, human_verdict=baseline["human_verdict"],
                           baseline_run=baseline["run"], agent_run=agent["run"],
                           baseline_verdict=baseline["model_verdict"], agent_verdict=agent["model_verdict"],
                           baseline_clause=baseline["model_clause"], agent_clause=agent["model_clause"],
                           baseline_flags=baseline["flags"], agent_flags=agent["flags"], outcome=outcome))
    return result


def analyze_saved_runs(runs_dir, benchmark_path, corpus_path, notes_path=None):
    benchmark = read_table(benchmark_path, "requirement_id", {
        "requirement_id", "requirement_text", "clause_id", "label", "rationale"})
    corpus = read_table(corpus_path, "clause", {"clause", "requirement"})
    cases, runs, hashes = [], {}, {}
    paths = {"benchmark": Path(benchmark_path), "corpus": Path(corpus_path)}
    for directory in sorted(Path(runs_dir).glob("run_*")):
        if not directory.is_dir():
            continue
        config_path, audits_path = directory / "config.json", directory / "audit_records.json"
        config = read_json(config_path)
        if (config.get("pipeline") not in ("baseline", "agent")
                or not isinstance(config.get("model"), str) or not config["model"].strip()):
            raise ValueError(f"{directory}: config needs pipeline and model")
        raw = read_json(audits_path)
        if not isinstance(raw, list) or any(not isinstance(r, dict) for r in raw):
            raise ValueError(f"{audits_path}: expected an array of audit objects")
        records = index_rows(raw, "requirement_id", str(audits_path))
        if records.keys() != benchmark.keys():
            raise ValueError(f"{directory}: benchmark/audit IDs differ; partial runs cannot be compared")
        run_cases = [analyze_record(directory.name, config, gold, records[key], corpus)
                     for key, gold in benchmark.items()]
        # Cross-check saved CSV predictions if available; never trust saved Boolean metric columns.
        predictions_path = directory / "predictions.csv"
        if predictions_path.exists():
            predictions = read_table(predictions_path, "requirement_id", {
                "requirement_id", "requirement_text", "pred_verdict", "pred_clause"})
            if predictions.keys() != records.keys():
                raise ValueError(f"{directory}: prediction/audit IDs differ")
            for case in run_cases:
                p = predictions[case["requirement_id"]]
                if (p["requirement_text"], p["pred_verdict"], p["pred_clause"]) != (
                        case["requirement_text"], case["model_verdict"], case["model_clause"]):
                    raise ValueError(f"{directory}/{case['requirement_id']}: prediction/audit mismatch")
            paths[f"{directory.name}/predictions"] = predictions_path
        paths[f"{directory.name}/config"] = config_path
        paths[f"{directory.name}/audits"] = audits_path
        runs[directory.name] = config
        cases.extend(run_cases)
    if not cases:
        raise ValueError("No saved run_* directories found")
    hashes = {key: fingerprint(path) for key, path in paths.items()}
    if notes_path is not None:
        notes = read_json(notes_path)
        if notes.get("source_sha256") != hashes:
            raise ValueError("Review notes do not match these input files; review notes must be rechecked")
        by_key = {(c["run"], c["requirement_id"]): c for c in cases}
        seen = set()
        for note in notes["cases"]:
            key = (note["run"], note["requirement_id"])
            if key not in by_key or key in seen:
                raise ValueError(f"Unknown or duplicate review note: {key}")
            seen.add(key)
            for field in ("review_tags", "observation", "hypothesis", "improvement"):
                if not isinstance(note.get(field), str) or not note[field].strip():
                    raise ValueError(f"{key}: review note needs nonempty {field}")
                by_key[key][field] = note[field]
        paths["review_notes"] = Path(notes_path)
        hashes["review_notes"] = fingerprint(notes_path)
    summaries = {}
    for run, config in runs.items():
        rows = [c for c in cases if c["run"] == run]
        counts = Counter(flag for c in rows for flag in c["flags"].split(";") if flag)
        summaries[run] = dict(pipeline=config["pipeline"], model=config["model"], n=len(rows),
                              accepted=sum(c["model_verdict"] != "INVALID" for c in rows),
                              incorrect=counts["verdict_disagreement"], review_cases=sum(bool(c["flags"]) for c in rows),
                              flags={flag: counts[flag] for flag in PATTERNS},
                              verdict_transitions=dict(Counter(
                                  f"{c['human_verdict']} -> {c['model_verdict']}" for c in rows
                                  if c["human_verdict"] != c["model_verdict"])),
                              errors_with_reference_retrieved=sum(
                                  c["model_verdict"] != c["human_verdict"] and c["retrieval_success"] for c in rows),
                              failure_messages=dict(Counter(c["audit_error"] for c in rows if c["audit_error"])))
    comparison = compare_cases(cases)
    summary = dict(runs=summaries, configurations=runs, input_sha256=hashes,
                   inputs={key: str(path).replace("\\", "/") for key, path in paths.items()},
                   comparison={model: dict(Counter(c["outcome"] for c in comparison if c["model"] == model))
                               for model in sorted({c["model"] for c in comparison})},
                   reviewed_examples=sum(bool(c["observation"]) for c in cases))
    return cases, comparison, summary


def write_csv(path, fields, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def markdown(value):
    return str(value).replace("\r", " ").replace("\n", " ").replace("|", "\\|")


def write_analysis(out, cases, comparison, summary):
    """Require a new directory and protect all existing source/result artifacts."""
    out = Path(out).resolve()
    root = Path(__file__).resolve().parents[1]
    for protected in (root / "data", root / "results/october", root / "results/issue13_saved_evaluation"):
        if out == protected or protected in out.parents:
            raise ValueError(f"Output directory is protected: {protected}")
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / "case_analysis.csv", CASE_FIELDS, cases)
    write_csv(out / "review_queue.csv", CASE_FIELDS, [c for c in cases if c["flags"]])
    comparison_fields = ["model", "requirement_id", "human_verdict", "baseline_run", "agent_run",
                         "baseline_verdict", "agent_verdict", "baseline_clause", "agent_clause",
                         "baseline_flags", "agent_flags", "outcome"]
    write_csv(out / "comparison.csv", comparison_fields, comparison)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    lines = ["# Qualitative error analysis: saved Baseline and Agent predictions", "",
             "Offline analysis only; no models were rerun. Input hashes (UTF-8, normalized line endings) and configurations are in `summary.json`.",
             "All rows are matched by requirement ID and identical requirement text; partial runs are rejected.", "",
             "## Observable patterns", "",
             "Counts overlap; each run uses all benchmark rows as its denominator. INVALID includes workflow failures.", "",
             "| Run | Pipeline | Model | N | Wrong verdict (incl. INVALID) | INVALID | False approval | Reference mismatch | Evidence flags |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for run, values in summary["runs"].items():
        f = values["flags"]
        lines.append("| " + " | ".join(markdown(v) for v in (
            run, values["pipeline"], values["model"], values["n"], values["incorrect"], f["invalid_output"],
            f["false_approval"], f["reference_clause_mismatch"], f["missing_evidence"] + f["evidence_text_mismatch"])) + " |")
    accepted = [c for c in cases if c["model_verdict"] != "INVALID"]
    evidence_matches = sum(c["evidence_check"] == "source_text_match" for c in accepted)
    evidence_missing = sum(c["evidence_check"] == "missing" for c in accepted)
    evidence_mismatches = sum(c["evidence_check"] == "text_mismatch" for c in accepted)
    lines += ["", f"Across the saved runs: {len(accepted)} accepted assessments; {evidence_matches} source-text matches, "
              f"{evidence_missing} missing evidence fields, and {evidence_mismatches} evidence-text mismatches. "
              "Failed assessments are excluded from these evidence checks.", "",
              "A reference-clause mismatch is not automatically an irrelevant or fabricated citation. Evidence checks test source text, not semantic support.",
              "A missing saved retrieval on a failed agent run does not prove that retrieval never executed.", "",
              "## Paired comparison", "", "Same model and requirement ID; different orchestration/token settings remain confounders.", "",
              "| Model | Both correct | Agent corrects baseline | Agent regresses | Both incorrect |", "|---|---:|---:|---:|---:|"]
    for model, values in summary["comparison"].items():
        lines.append("| " + markdown(model) + " | " + " | ".join(str(values.get(k, 0)) for k in (
            "both_correct", "agent_corrects_baseline", "agent_regresses", "both_incorrect")) + " |")
    lines += ["", "## Saved failure messages", ""]
    for run, values in summary["runs"].items():
        for message, count in values["failure_messages"].items():
            lines.append(f"- {run}: {count} — {markdown(message)}")
    if not any(v["failure_messages"] for v in summary["runs"].values()):
        lines.append("No saved execution errors.")
    lines += ["", "## Reviewed examples", "", "AI-assisted desk review of selected cases; interpretations need domain review. These are not new ground-truth labels.", ""]
    for case in cases:
        if not case["observation"]:
            continue
        lines += [f"### {case['run']} / requirement {case['requirement_id']}", "",
                  f"{case['pipeline']} / {case['model']}: human **{case['human_verdict']}**, model **{case['model_verdict']}**. "
                  f"Reference {case['reference_clause']}; cited {case['model_clause'] or '(none)'}. "
                  f"Reference retrieved: {case['retrieval_success']}.", "",
                  f"Requirement: {markdown(case['requirement_text'])}", "",
                  f"Observation: {case['observation']}", "", f"Possible explanation: {case['hypothesis']}", "",
                  f"Suggested test/improvement: {case['improvement']}", ""]
    if not summary["reviewed_examples"]:
        lines.append("No qualitative notes supplied. Review `review_queue.csv`; flags alone do not explain semantic mistakes.")
    lines += ["", "## Main weaknesses and next experiments", "",
              "- Check compound obligations element by element: topic overlap or a narrower clause can produce false approvals.",
              "- Separate normative obligations from notes; calibrate paraphrases, actor responsibility, and Partial versus Gap with independently reviewed examples.",
              "- Inspect query/ranking and clause selection separately, using reference-hit and clause-match results rather than citation membership alone.",
              "- For Agent failures, inspect tool completion, logging, output-token and tool budgets before changing the compliance judge. Failed runs may lose intermediate assessments.",
              "- Keep source-resolved evidence checks, but add review of whether the requirement actually supports each conclusion. A copied source is not proof of compliance.", "",
              "## Limits and review procedure", "",
              "These are repeated observations on one reused benchmark, not independent samples or evidence of generalization. Do not pool all model runs as independent requirements.",
              "The benchmark labels one reference clause per requirement; exhaustive retrieval precision/recall cannot be inferred. Benchmark rationales and source-note applicability may need adjudication.",
              "Review every flagged case against its requirement, human rationale, model rationale, cited text, and reference text in `review_queue.csv`. "
              "Record semantic tags, observations, possible explanations, and proposed improvements separately. Ask a domain reviewer to adjudicate disputed labels; retain original benchmark labels.",
              "The source corpus is supplied explicitly. A text mismatch may indicate a corpus-version difference, not hallucination. Saved logs do not expose all internal agent choices.", "",
              "Flag definitions:", ""]
    lines.extend(f"- `{name}`: {description}" for name, description in PATTERNS.items())
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
