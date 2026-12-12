import { useMemo, useState } from "react";
import ResultCard from "../components/ResultCard";
import { exportCsv, exportJson } from "../export";

const FILTERS = ["All", "Meets", "Partial", "Gap", "Failed"];

export default function Results({ history, onClear }) {
  const [filter, setFilter] = useState("All");
  const [query, setQuery] = useState("");

  const shown = useMemo(
    () =>
      history.filter((r) => {
        const v = r.verdict?.verdict ?? "Failed";
        const matchesFilter = filter === "All" || v === filter;
        const matchesQuery = !query || r.requirement_text.toLowerCase().includes(query.toLowerCase());
        return matchesFilter && matchesQuery;
      }),
    [history, filter, query],
  );

  return (
    <>
      <header className="page-head">
        <h1>Results history</h1>
        <p>Everything you’ve analyzed in this browser. Stored locally and never shared.</p>
      </header>

      {history.length === 0 ? (
        <div className="card empty">No analyses yet. Run one from the dashboard.</div>
      ) : (
        <>
          <div className="toolbar">
            <div className="chips" role="group" aria-label="Filter by verdict">
              {FILTERS.map((f) => (
                <button key={f} className={`chip ${filter === f ? "chip-on" : ""}`}
                  aria-pressed={filter === f} onClick={() => setFilter(f)}>
                  {f}
                </button>
              ))}
            </div>
            <input type="search" placeholder="Search requirements…" value={query}
              onChange={(e) => setQuery(e.target.value)} aria-label="Search requirements" />
            <button className="secondary" onClick={() => exportCsv(shown)} disabled={!shown.length}>Export CSV</button>
            <button className="secondary" onClick={() => exportJson(shown)} disabled={!shown.length}>Export JSON</button>
            <button className="secondary danger"
              onClick={() => window.confirm("Delete all saved results?") && onClear()}>Clear</button>
          </div>
          <p className="muted small">Showing {shown.length} of {history.length}</p>
          {shown.map((r) => (
            <ResultCard key={`${r.requirement_id}-${r.savedAt}`} result={r} />
          ))}
        </>
      )}
    </>
  );
}
