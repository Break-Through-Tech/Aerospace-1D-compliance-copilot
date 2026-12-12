# Compliance Copilot frontend

The dashboard runs baseline or agent audits and keeps a results history in the
browser. The Evaluation page loads the saved model comparison from a bundled
JSON file.

## Run locally

For live audits, set up Ollama and the Chroma index using the
[canonical workflow](../README.md#canonical-chroma-workflow). From the repository
root, with the project's virtual environment active, run:

```bash
python -m pip install -e '.[frontend]'
python -m uvicorn api.main:app --reload --port 8000
```

In a second terminal, from the repository root, use Node.js 24 or newer:

```bash
npm --prefix frontend ci
npm --prefix frontend run dev
```

Open [http://localhost:5173](http://localhost:5173). Vite forwards `/api`
requests to FastAPI on `127.0.0.1:8000`. The Evaluation page also works with
Vite running on its own. To build a static demo, run
`VITE_STATIC_DEMO=true npm --prefix frontend run build`.

## Refresh benchmark data

From the repository root, run `python scripts/build_evaluation_json.py` to
regenerate the bundled JSON from the tracked December 5 benchmark summary.
Pass another sweep's `summary.csv` as the first argument to show those runs.
