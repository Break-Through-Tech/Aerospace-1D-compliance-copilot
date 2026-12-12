import { useEffect, useState } from "react";
import "./App.css";
import { getHealth } from "./api";
import { STATIC_DEMO } from "./config";
import { useHistory } from "./useHistory";
import StatusPill from "./components/StatusPill";
import Dashboard from "./pages/Dashboard";
import Results from "./pages/Results";
import Evaluation from "./pages/Evaluation";

const PAGES = [
  { id: "dashboard", label: "Dashboard" },
  { id: "results", label: "Results" },
  { id: "evaluation", label: "Evaluation" },
];

// Plain #name hash routing: no router dependency needed for three pages.
const pageFromHash = () => {
  const id = window.location.hash.slice(1);
  return PAGES.some((p) => p.id === id) ? id : "dashboard";
};

function App() {
  const [page, setPage] = useState(pageFromHash);
  // On GitHub Pages there is no FastAPI/Ollama behind the page, so skip health checks.
  const [health, setHealth] = useState(STATIC_DEMO ? { static: true, ready: false } : null);
  const { history, add, clear } = useHistory();

  useEffect(() => {
    const onHash = () => setPage(pageFromHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  useEffect(() => {
    if (STATIC_DEMO) return undefined;
    const poll = () =>
      getHealth()
        .then(setHealth)
        .catch(() => setHealth({ unreachable: true, ready: false }));
    poll();
    const id = setInterval(poll, 15000);
    return () => clearInterval(id);
  }, []);

  return (
    <div className="app">
      <aside className="sidebar">
        <h2>Compliance Copilot</h2>
        <nav aria-label="Main">
          {PAGES.map((p) => (
            <a key={p.id} href={`#${p.id}`} className={page === p.id ? "active" : ""}
              aria-current={page === p.id ? "page" : undefined}>
              {p.label}
              {p.id === "results" && history.length > 0 && <span className="count">{history.length}</span>}
            </a>
          ))}
        </nav>
        <StatusPill health={health} />
      </aside>

      <main className="main-content">
        {page === "dashboard" && <Dashboard health={health} onResults={add} />}
        {page === "results" && <Results history={history} onClear={clear} />}
        {page === "evaluation" && <Evaluation />}
      </main>
    </div>
  );
}

export default App;
