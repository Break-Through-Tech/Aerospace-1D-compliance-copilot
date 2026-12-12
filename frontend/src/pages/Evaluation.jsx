import { useEffect, useMemo, useState } from "react";
import ConfusionMatrix from "../components/ConfusionMatrix";
import Stat from "../components/Stat";

const pct = (x) => (x == null ? "–" : `${(x * 100).toFixed(1)}%`);
const minutes = (s) => (s >= 120 ? `${(s / 60).toFixed(1)} min` : `${Math.round(s)} s`);

// Columns shown in the comparison table. `higher` marks which direction is better.
const COLUMNS = [
  { key: "accuracy", label: "Accuracy", get: (r) => r.accuracy, higher: true },
  { key: "macro_f1", label: "Macro F1", get: (r) => r.macro_f1, higher: true },
  { key: "gap_recall", label: "Gap recall", get: (r) => r.per_class.Gap.recall, higher: true },
  { key: "partial_recall", label: "Partial recall", get: (r) => r.per_class.Partial.recall, higher: true },
  { key: "partial_precision", label: "Partial precision", get: (r) => r.per_class.Partial.precision, higher: true },
  { key: "schema", label: "Valid output", get: (r) => r.schema_valid_rate, higher: true },
];

const label = (r) => `${r.model} · ${r.pipeline}`;

function ComparisonTable({ runs, sortKey }) {
  const best = useMemo(() => {
    const result = {};
    COLUMNS.forEach((c) => {
      result[c.key] = Math.max(...runs.map(c.get));
    });
    result.time = Math.min(...runs.map((r) => r.duration_seconds));
    return result;
  }, [runs]);

  const sorted = useMemo(() => {
    const col = COLUMNS.find((c) => c.key === sortKey) ?? COLUMNS[1];
    return [...runs].sort((a, b) => col.get(b) - col.get(a));
  }, [runs, sortKey]);

  return (
    <div className="table-scroll">
      <table className="plain compare">
        <thead>
          <tr>
            <th>Model</th>
            <th>Pipeline</th>
            {COLUMNS.map((c) => <th key={c.key}>{c.label}</th>)}
            <th>Runtime</th>
          </tr>
        </thead>
        <tbody>
          {sorted.map((r) => (
            <tr key={r.run}>
              <td>{r.model}</td>
              <td>{r.pipeline}</td>
              {COLUMNS.map((c) => {
                const v = c.get(r);
                const isBest = c.key !== "schema" && v === best[c.key];
                return (
                  <td key={c.key} className={isBest ? "best" : ""}>
                    {pct(v)}
                    {isBest && <span className="sr-only"> (best)</span>}
                  </td>
                );
              })}
              <td className={r.duration_seconds === best.time ? "best" : ""}>{minutes(r.duration_seconds)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="muted small">★ marks the best value in each column.</p>
    </div>
  );
}

function BarCompare({ runs }) {
  const models = [...new Set(runs.map((r) => r.model))];
  return (
    <div className="bars" role="img" aria-label="Macro F1 by model, baseline versus agent">
      {models.map((m) => (
        <div key={m} className="bar-group">
          <div className="bar-model">{m}</div>
          {["baseline", "agent"].map((p) => {
            const r = runs.find((x) => x.model === m && x.pipeline === p);
            if (!r) return null;
            return (
              <div key={p} className="bar-row">
                <span className="bar-label">{p}</span>
                <div className="bar-track">
                  <div className={`bar-fill bar-${p}`} style={{ width: `${r.macro_f1 * 100}%` }} />
                </div>
                <span className="bar-value">{pct(r.macro_f1)}</span>
              </div>
            );
          })}
        </div>
      ))}
    </div>
  );
}

export default function Evaluation() {
  const [runs, setRuns] = useState(null);
  const [error, setError] = useState(null);
  const [pipeline, setPipeline] = useState("all");
  const [sortKey, setSortKey] = useState("macro_f1");
  const [selected, setSelected] = useState("run_004");

  useEffect(() => {
    const controller = new AbortController();
    fetch(`${import.meta.env.BASE_URL}data/evaluation_runs.json`, { signal: controller.signal })
      .then((res) => {
        if (!res.ok) throw new Error(`Could not load evaluation data (${res.status})`);
        return res.json();
      })
      .then((data) => setRuns(data.runs))
      .catch((e) => e.name !== "AbortError" && setError(e.message));
    return () => controller.abort();
  }, []);

  if (error) return <div className="alert alert-error">{error}</div>;
  if (!runs) return <div className="card loading"><div className="spinner" /> Loading evaluation…</div>;

  const visible = runs.filter((r) => pipeline === "all" || r.pipeline === pipeline);
  const detail = runs.find((r) => r.run === selected) ?? runs[0];
  const first = runs[0];

  return (
    <>
      <header className="page-head">
        <h1>Model evaluation</h1>
        <p>
          {runs.length} runs on the same {first.n} human-labeled requirements (k={first.k}, temperature 0). Baseline
          is retrieve → judge; agent adds tool calling. Scores describe this benchmark only, not unseen requirements.
        </p>
      </header>

      <section className="card">
        <div className="row-between">
          <h2>Run comparison</h2>
          <div className="toolbar compact">
            <div className="chips" role="group" aria-label="Filter by pipeline">
              {["all", "baseline", "agent"].map((p) => (
                <button key={p} className={`chip ${pipeline === p ? "chip-on" : ""}`}
                  aria-pressed={pipeline === p} onClick={() => setPipeline(p)}>
                  {p === "all" ? "All" : p[0].toUpperCase() + p.slice(1)}
                </button>
              ))}
            </div>
            <label className="inline-label">
              Sort by
              <select value={sortKey} onChange={(e) => setSortKey(e.target.value)}>
                {COLUMNS.map((c) => <option key={c.key} value={c.key}>{c.label}</option>)}
              </select>
            </label>
          </div>
        </div>
        <ComparisonTable runs={visible} sortKey={sortKey} />
      </section>

      <section className="card">
        <h2>Macro F1: baseline vs agent</h2>
        <BarCompare runs={runs} />
        <div className="legend small muted">
          <span><i className="swatch bar-baseline" /> baseline</span>
          <span><i className="swatch bar-agent" /> agent</span>
        </div>
      </section>

      <section className="card">
        <div className="row-between">
          <h2>Run detail</h2>
          <label className="inline-label">
            Run
            <select value={detail.run} onChange={(e) => setSelected(e.target.value)}>
              {runs.map((r) => <option key={r.run} value={r.run}>{label(r)}</option>)}
            </select>
          </label>
        </div>

        <div className="stats">
          <Stat label="Accuracy" value={pct(detail.accuracy)} />
          <Stat label="Macro F1" value={pct(detail.macro_f1)} />
          <Stat label="Hit@1 / Hit@5" value={`${pct(detail.hit_at_1)} / ${pct(detail.hit_at_5)}`} hint="reference clause retrieved" />
          <Stat label="Cited gold clause" value={pct(detail.cited_gold_clause_rate)} />
          <Stat label="Valid outputs" value={pct(detail.schema_valid_rate)} hint="schema + citation OK" />
          <Stat label="Runtime" value={minutes(detail.duration_seconds)} hint={`${detail.n} requirements`} />
        </div>

        <h3>Confusion matrix</h3>
        <ConfusionMatrix matrix={detail.confusion_matrix} />

        <h3>Per-class scores</h3>
        <div className="table-scroll">
          <table className="plain">
            <thead>
              <tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th></tr>
            </thead>
            <tbody>
              {Object.entries(detail.per_class).map(([cls, m]) => (
                <tr key={cls}>
                  <td>{cls}</td><td>{pct(m.precision)}</td><td>{pct(m.recall)}</td><td>{pct(m.f1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="card notes">
        <h2>How to read this</h2>
        <ul>
          <li>Each requirement is worth 2 percentage points of accuracy, and Partial has only 14 examples (about 7 points of recall each). Small gaps between runs may be noise.</li>
          <li>Each configuration was run once, with thinking disabled and temperature 0.</li>
          <li>Retrieval is identical across most runs, so differences come from the judging step. Runs with a lower valid-output rate lost examples to schema or tool-call failures, which are counted as wrong.</li>
          <li>A high Partial recall with low Partial precision means the model over-predicts Partial.</li>
        </ul>
      </section>
    </>
  );
}
