"""FastAPI wrapper exposing the Compliance Copilot pipeline to the React frontend.

Run from the repository root:
    python -m pip install -e '.[frontend]'
    uvicorn api.main:app --reload --port 8000
"""

import csv
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "results" / "issue13_saved_evaluation"

MAX_REQUIREMENTS = 25
MAX_CHARS = 5000

# Heavy resources (Chroma, Ollama client) are created once at startup and kept here.
state: dict = {"store": None, "client": None, "clauses": {}, "error": None}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Imported lazily so the evaluation endpoints still work without Ollama/Chroma.
    state.update(store=None, client=None, clauses={}, error=None)
    try:
        from src import rag
        from src.vector_store import load_vector_store

        store = load_vector_store()
        client = rag.create_audit_client()
        stored = store.get(include=["metadatas"])
        lookup: dict[str, dict] = {}
        for meta in stored["metadatas"]:
            lookup.setdefault(meta["clause"], meta)
    except Exception as exc:  # surfaced through /api/health instead of crashing
        state["error"] = f"{type(exc).__name__}: {exc}"
    else:
        state.update(store=store, client=client, clauses=lookup)
    yield


app = FastAPI(title="Compliance Copilot API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnalyzeRequest(BaseModel):
    requirements: list[str] = Field(min_length=1, max_length=MAX_REQUIREMENTS)
    mode: Literal["baseline", "agent"] = "baseline"
    k: int = Field(default=5, ge=1, le=10)


def _clause_view(clause_id: str) -> dict:
    meta = state["clauses"].get(clause_id)
    if not meta:
        return {"clause": clause_id}
    return {
        "clause": clause_id,
        "swe_id": meta.get("swe_id"),
        "requirement": meta.get("requirement"),
        "section_title": meta.get("section_title"),
        "chapter_title": meta.get("chapter_title"),
        "source_url": meta.get("source_url"),
    }


def _serialize(record, elapsed: float, mode: str) -> dict:
    data = record.model_dump(mode="json")
    data["retrieved_clauses"] = [_clause_view(c) for c in data["retrieved_clause_ids"]]
    data["cited_clause"] = (
        _clause_view(data["verdict"]["clause_id"]) if data.get("verdict") else None
    )
    data["mode"] = mode
    data["elapsed_seconds"] = round(elapsed, 2)
    return data


@app.get("/api/health")
def health():
    ready = state["store"] is not None and state["client"] is not None
    return {
        "ready": ready,
        "error": state["error"],
        "clauses_indexed": len(state["clauses"]),
    }


@app.post("/api/analyze")
def analyze(body: AnalyzeRequest):
    if state["store"] is None:
        raise HTTPException(503, state["error"] or "Pipeline not ready")

    texts = [t.strip() for t in body.requirements]
    if any(not t for t in texts):
        raise HTTPException(422, "Requirements must not be empty")
    if any(len(t) > MAX_CHARS for t in texts):
        raise HTTPException(422, f"Each requirement must be at most {MAX_CHARS} characters")

    from src import rag
    from src.agent import run_agent

    batch_id = uuid4().hex
    results = []
    for i, text in enumerate(texts, start=1):
        rid = f"ui-{batch_id}-{i}"
        start = time.perf_counter()
        try:
            if body.mode == "agent":
                record = run_agent(rid, text, state["store"], client=state["client"], k=body.k)
            else:
                record = rag.run_audits(
                    [(rid, text)], state["store"], state["client"], k=body.k
                )[0]
        except Exception as exc:  # service/config failures: report per requirement
            raise HTTPException(502, f"Pipeline failure: {str(exc)[:300]}") from exc
        results.append(_serialize(record, time.perf_counter() - start, body.mode))
    return {"results": results}


@app.get("/api/evaluation")
def evaluation():
    metrics_path = EVAL_DIR / "metrics.json"
    if not metrics_path.exists():
        raise HTTPException(404, "No saved evaluation found")
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    errors_path = EVAL_DIR / "error_analysis.csv"
    if errors_path.exists():
        with errors_path.open(newline="", encoding="utf-8") as handle:
            data["errors"] = list(csv.DictReader(handle))
    return data
