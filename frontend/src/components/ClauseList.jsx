export default function ClauseList({ clauses, citedId }) {
  if (!clauses?.length) return <p className="muted">No clauses retrieved.</p>;
  return (
    <ol className="clauses">
      {clauses.map((c, i) => (
        <li key={c.clause} className={c.clause === citedId ? "cited" : ""}>
          <div className="clause-head">
            <strong>
              #{i + 1} · Clause {c.clause}
            </strong>
            {c.swe_id && <span className="tag">{c.swe_id}</span>}
            {c.clause === citedId && <span className="tag tag-cited">cited</span>}
          </div>
          {c.section_title && <div className="muted small">{c.section_title}</div>}
          {c.requirement && <p className="clause-text">{c.requirement}</p>}
          {c.source_url && (
            <a className="small" href={c.source_url} target="_blank" rel="noreferrer">
              Source ↗
            </a>
          )}
        </li>
      ))}
    </ol>
  );
}
