import { useRef, useState } from "react";
import { analyze } from "../api";
import { SAMPLES } from "../samples";
import ResultCard from "../components/ResultCard";
import { exportCsv, exportJson } from "../export";

const MAX_REQUIREMENTS = 25;

export default function Dashboard({ health, onResults }) {
  const [text, setText] = useState("");
  const [mode, setMode] = useState("baseline");
  const [k, setK] = useState(5);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [results, setResults] = useState([]);
  const controller = useRef(null);

  // One requirement per line; blank lines ignored.
  const requirements = text.split("\n").map((l) => l.trim()).filter(Boolean);
  const tooMany = requirements.length > MAX_REQUIREMENTS;
  const canRun = requirements.length > 0 && !tooMany && !loading && health?.ready;

  async function run() {
    controller.current = new AbortController();
    setLoading(true);
    setError(null);
    try {
      const data = await analyze({ requirements, mode, k }, controller.current.signal);
      setResults(data.results);
      onResults(data.results);
    } catch (err) {
      if (err.name !== "AbortError") setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  const counts = results.reduce((acc, r) => {
    const key = r.verdict?.verdict ?? "Failed";
    acc[key] = (acc[key] ?? 0) + 1;
    return acc;
  }, {});

  return (
    <>
      <header className="page-head">
        <h1>Requirements Analysis</h1>
        <p>Check software requirements against NASA NPR 7150.2D and see exactly which clause backs each finding.</p>
      </header>

      {health?.static && (
        <div className="alert demo-banner" role="note">
          This hosted demo has no backend, so analysis is disabled. Browse the <a href="#evaluation">Evaluation</a> page,
          or run the project locally (see the README) to analyze your own requirements.
        </div>
      )}

      <section className="card">
        <div className="row-between">
          <h2>Enter requirements</h2>
          <span className="muted small">
            {requirements.length} requirement{requirements.length === 1 ? "" : "s"} · one per line
          </span>
        </div>

        <div className="samples">
          <span className="muted small">Try an example:</span>
          {SAMPLES.map((s) => (
            <button key={s.label} className="chip" onClick={() => setText(s.text)}>
              {s.label}
            </button>
          ))}
        </div>

        <textarea
          aria-label="Software requirements"
          placeholder="Paste one or more software requirements, one per line…"
          value={text}
          onChange={(e) => setText(e.target.value)}
          rows={6}
        />
        {tooMany && <div className="alert alert-error">Please submit at most {MAX_REQUIREMENTS} requirements at a time.</div>}

        <div className="controls">
          <label>
            Mode
            <select value={mode} onChange={(e) => setMode(e.target.value)}>
              <option value="baseline">Baseline (retrieve → judge)</option>
              <option value="agent">Agent (tool calling)</option>
            </select>
          </label>
          <label>
            Clauses retrieved (k)
            <input type="number" min={1} max={10} value={k}
              onChange={(e) => setK(Math.min(10, Math.max(1, Number(e.target.value) || 1)))} />
          </label>
          <div className="spacer" />
          {loading ? (
            <button className="secondary" onClick={() => controller.current?.abort()}>Cancel</button>
          ) : null}
          <button className="primary" onClick={run} disabled={!canRun}>
            {loading ? "Analyzing…" : "Run analysis"}
          </button>
        </div>
        {!health?.ready && health && !health.static && (
          <p className="muted small">Backend isn’t ready{health.error ? `: ${health.error}` : ""}.</p>
        )}
        {mode === "agent" && (
          <p className="muted small">Agent mode makes several model calls per requirement, so it is slower.</p>
        )}
      </section>

      {loading && (
        <div className="card loading" role="status">
          <div className="spinner" /> Analyzing {requirements.length} requirement{requirements.length === 1 ? "" : "s"}… a local 4B model can take a while.
        </div>
      )}
      {error && <div className="alert alert-error" role="alert">{error}</div>}

      {results.length > 0 && (
        <section>
          <div className="row-between results-head">
            <h2>Results</h2>
            <div className="summary">
              {Object.entries(counts).map(([k2, n]) => (
                <span key={k2} className={`badge badge-${k2.toLowerCase()}`}>{k2}: {n}</span>
              ))}
            </div>
            <div className="export">
              <button className="secondary" onClick={() => exportCsv(results)}>Export CSV</button>
              <button className="secondary" onClick={() => exportJson(results)}>Export JSON</button>
            </div>
          </div>
          <p className="muted small">
            AI-generated first pass. Partial cases are the hardest for the model, so have an engineer verify the findings.
          </p>
          {results.map((r) => (
            <ResultCard key={r.requirement_id} result={r} />
          ))}
        </section>
      )}
    </>
  );
}
