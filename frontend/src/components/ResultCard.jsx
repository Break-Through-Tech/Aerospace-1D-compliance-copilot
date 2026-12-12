import { useState } from "react";
import VerdictBadge from "./VerdictBadge";
import ClauseList from "./ClauseList";

export default function ResultCard({ result }) {
  const [open, setOpen] = useState(false);
  const { verdict, error } = result;
  const failed = !verdict;

  return (
    <article className={`card result ${failed ? "result-failed" : ""}`}>
      <div className="result-top">
        <VerdictBadge verdict={verdict?.verdict} />
        <span className="muted small">
          {result.mode} mode · {result.elapsed_seconds}s
          {verdict && ` · cites ${verdict.clause_id}`}
        </span>
        {result.finding_id && <span className="tag tag-gap">logged: {result.finding_id}</span>}
      </div>

      <p className="req-text">{result.requirement_text}</p>

      {failed && (
        <div className="alert alert-error">
          {error ?? "The model did not produce a valid assessment."} Try again or rephrase the requirement.
        </div>
      )}

      {verdict && (
        <>
          <h4>Why</h4>
          <p>{verdict.rationale}</p>

          {verdict.missing_elements.length > 0 && (
            <>
              <h4>Missing or vague elements</h4>
              <ul className="missing">
                {verdict.missing_elements.map((m) => (
                  <li key={m}>{m}</li>
                ))}
              </ul>
            </>
          )}

          <h4>Evidence from clause {verdict.clause_id}</h4>
          <blockquote>{verdict.evidence}</blockquote>
        </>
      )}

      <button className="link" onClick={() => setOpen((o) => !o)} aria-expanded={open}>
        {open ? "Hide" : "Show"} retrieved clauses ({result.retrieved_clauses?.length ?? 0})
      </button>
      {open && <ClauseList clauses={result.retrieved_clauses} citedId={verdict?.clause_id} />}
    </article>
  );
}
