# Aerospace 1D Compliance Copilot

For offline review of saved Baseline and Agent mistakes, see the
[qualitative error-analysis workflow](docs/error-analysis.md). It produces a
review queue, paired comparison, and report without rerunning models.

Compare software requirements with NASA NPR 7150.2D clauses using retrieval,
structured verdicts (`Meets`, `Partial`, `Gap`), and benchmark evaluation.

## Repository layout

| Path | Purpose |
| --- | --- |
| `frontend/`, `api/` | [React dashboard and local FastAPI service](frontend/README.md) |
| `src/` | Canonical RAG: preprocessing, persistent Chroma retrieval, Ollama audits, schemas, and evaluation |
| `scripts/setup.sh` | Create/reuse the virtual environment, install Python dependencies, and install missing Ollama/system prerequisites |
| `scripts/build_index.py`, `scripts/benchmark.py` | Canonical index building and benchmark evaluation |
| `scripts/benchmark_sweep.py` | Sequential benchmark grid search from YAML presets |
| `notebooks/01_preprocessing.ipynb`, `02_vector_indexing.ipynb`, `03_retrieval.ipynb` | Canonical exploration notebooks |
| `notebooks/04_evaluation_benchmark.ipynb`, `05_agent_evaluation_benchmark.ipynb` | RAG and agent benchmark walkthroughs |
| `colab/` | Preserved October baseline: modules, local scripts, and Colab notebook |
| `data/` | Shared source documents, clause corpus, and ground-truth benchmark |
| `results/october/` | Published October artifacts; preserved unchanged |
| `tests/` | Canonical and October offline checks |

## Canonical Chroma workflow

Use Python 3.10 or newer on Linux/WSL and run the existing setup script from the
repository root:

```bash
bash scripts/setup.sh
source .venv/bin/activate
test -f .env || cp .env.example .env
```

The script creates `.venv` if needed, installs the project dependencies, and
installs `zstd` and Ollama when missing. System installation steps require the
appropriate permissions. Activating the environment applies to your current shell;
the script cannot activate it in the parent shell.

Review `.env` before proceeding. The example uses `http://localhost:11434`,
`qwen3.5:4b`, `nomic-embed-text`, collection `nasa_requirements`, and database
directory `chroma_db` relative to the repository root. Existing shell environment
variables take precedence over `.env`. Start `ollama serve` in another terminal
if it is not already running, then install the
configured models. These commands match the example; substitute your model names
if your configuration differs:

```bash
ollama pull nomic-embed-text
ollama pull qwen3.5:4b
```

For a first build, when the configured collection is absent or empty:

```bash
python -m scripts.build_index
```

For an existing collection, use the [verification snippet](docs/nasa-corpus-repair.md#verify-an-existing-collection-without-rebuilding)
instead of rebuilding. Only replace a collection when verification or an intended
source or embedding-model change establishes that replacement is needed; see the
[rebuild procedure](docs/nasa-corpus-repair.md#build-or-replace-the-configured-collection).
Without `--rebuild`, a populated collection is rejected. Rebuilding is destructive
and non-atomic; stop readers until verification succeeds.

Once the collection is verified, run the baseline benchmark:

```bash
python -m scripts.benchmark
python -m scripts.benchmark --limit 5
```

The benchmark defaults to `--pipeline baseline` and uses `GENERATION_MODEL`
from the shell or `.env`. Pass `--model` to try a different installed model for
one run:

```bash
python -m scripts.benchmark --model qwen3:4b --out results/runs/baseline-qwen3
python -m scripts.benchmark --model qwen3.5:4b --out results/runs/baseline-qwen35
```

The benchmark requests thinking off by default. Use `--thinking` to enable it
on supported models or `--no-thinking` to request it off. Baseline generation
defaults to 600 tokens.
`--max-tokens` sets Ollama's `num_predict` limit for each generation call,
including any thinking. Temperature defaults to 0. The benchmark checks the model's
reported capabilities in Ollama at startup, including when resuming from cache.
The `qwen3:4b` compatibility exception allows `think: false` requests when
Ollama reports that the model only supports thinking on. The benchmark logs a
warning because Qwen3 can still emit reasoning in the response.

Set `AUDIT_MAX_TOKENS` to change the default for baseline runs and internal agent
assessments. Set `AGENT_MAX_TOKENS` to change the default for agent orchestration.
Both settings must be positive integers. The benchmark uses explicit token flags
first, then shell environment values, then `.env` values, then the built-in defaults.
`GENERATION_TEMPERATURE` sets the temperature for baseline generation, agent
orchestration, and internal assessments. It must be finite and nonnegative.

See the [NASA corpus repair](docs/nasa-corpus-repair.md) for source provenance,
recovery, and audit limits, and [WSL/Ollama troubleshooting](docs/nasa-corpus-repair.md#wslollama-memory-troubleshooting)
for the memory issue observed during evaluation. Audits use the configured generation
model and retry invalid responses once with fixed feedback, preserving the original
source without appending failed answers or error dumps. Ollama manages context
length; the application does not independently detect silent context truncation.

Index building and evaluation require Ollama; evaluation uses the existing Chroma
index. Omit `--limit` for the full benchmark. The canonical implementation is
independent of the October package. To save completed audits and resume a later run:

```bash
python -m scripts.benchmark --cache results/audit_cache.jsonl
```

The optional JSONL cache reuses only successful, grounded audits with compatible
requirement text, model settings, prompts, validation, and index contents. Each
success is saved immediately; failed requirements are retried next time. A summary
reports reused and newly audited records. Without `--cache`, every requirement is
audited normally. Use one writer per cache file and keep the index fixed during a
batch. Use fixed model versions: replacing a model under the same Ollama tag is
not detected. Cache checking reads the stored index once per batch, including its
vectors; it does not rebuild the index.

Use a dedicated `.jsonl` file for the cache. Cache loading may repair an interrupted
final write, so do not point it at an unrelated file. Cache destinations under
`results/october/` and `data/` are rejected, including symlink aliases.

To save an evaluation report, add `--out` with a run directory:

```bash
python -m scripts.benchmark --out results/runs/first-run
python -m scripts.benchmark --cache results/audit_cache.jsonl --out results/runs/cached-run
```

Each directory contains complete canonical records (`audit_records.json`), benchmark
rows with predictions and audit details (`predictions.csv`), the unchanged evaluator
metrics (`metrics.json`), a human-row/model-column matrix including `INVALID`
(`confusion_matrix.csv`), a readable `report.md`, and the effective benchmark
settings (`config.json`). The configuration records the model, pipeline,
generation settings, retrieval settings, and dataset. Failed audits remain in the
records and CSV with their errors and an `INVALID` prediction. List fields in the
CSV use JSON, alongside the evaluator's existing comma-separated `retrieved` column.

Reporting reuses evaluation scores and ID alignment; it does not run another audit
or change caching. Citation groundedness measures clause-ID membership, not evidence
quality or overall compliance. The report distinguishes accepted-verdict and
all-record denominators. Without `--out`, evaluation keeps its terminal-only output.
Existing artifact files are never overwritten: choose a new run name for each report,
including a resumed cached evaluation. Destinations under `results/october/` and
`data/` are protected, and report files cannot collide with the cache path.

### Benchmark grid search

Use a YAML preset to run every combination of the values under `parameters`.
Each variable parameter takes a nonempty list. Put settings shared by every run
under `fixed` as single values. Omitted settings use the benchmark CLI defaults.
The included `experiments/model_comparison.yaml` pairs four models with both
pipelines for eight runs over the full dataset. All runs use `k: 5`, request
thinking off, and use each pipeline's default token limits. The saved comparison
is in [summary.csv](results/runs/model-comparison-20261205/summary.csv).

```bash
python -m scripts.benchmark_sweep \
    --config experiments/model_comparison.yaml \
    --out results/model_comparison \
    --dry-run

python -m scripts.benchmark_sweep \
    --config experiments/model_comparison.yaml \
    --out results/model_comparison
```

Add `--pull-missing` to download any missing models on the server configured by
`OLLAMA_HOST`. The sweep checks each required generation model and the configured
embedding model before creating results or launching any benchmarks. Without
`--pull-missing`, it reports missing models and exits. A failed download also
stops the sweep before benchmarking.

From the repository root, choose a new output directory for each sweep.
`--dry-run` prints the resolved settings and destination for each combination
without creating files or contacting Ollama, even with `--pull-missing`. Use the
benchmark option names without the leading `--` in YAML, such as `max_tokens`
or `max-tokens`. Options
must use their YAML types, for example `thinking: false` and `limit: 5`.
Every combination must satisfy the benchmark's pipeline rules. For example,
`audit_max_tokens` requires `pipeline: agent`. If you enable the baseline
JSONL `cache`, use a path outside the sweep output and separate from the preset.
Runs that explicitly use the same cache path can reuse compatible audits.

Execution saves the original preset as `sweep_config.yaml` and runs the
benchmark sequentially. Each `run_001/`, `run_002/`, and subsequent directory
holds the benchmark's evaluation artifacts and a `benchmark.log` with its
terminal output. `summary.csv` has one row per attempted run with resolved
settings, wall-clock duration, status, exit code, and evaluation metrics when
available. The `hit_at_k` column uses that row's `k`, and `metrics_json` keeps
the complete metrics object. A failed benchmark or missing result is recorded
and the sweep continues. The sweep exits with status 1 if any run failed.
Ollama, installed models, and the configured Chroma index are required for
execution. The benchmark checks model capabilities at the start of each run.

## Compliance agent

`src/agent.py` uses LangChain `create_agent` with `retrieve_clause`,
`check_requirement`, and `log_gap`. The selected model handles both orchestration
and internal assessments. By default, orchestration uses a 2,048-token generation
limit and internal assessments use 600 tokens. Both roles request thinking off
by default, and internal assessments always request it off.

The model returns a clause ID, rationale, missing elements, and verdict. Python
requires the ID to identify one retrieved clause and fills `evidence` with that
clause's complete original requirement text. Canonical RAG uses the same audit
path. The original requirement and stored clauses remain under Python control;
final model prose cannot replace the validated result.

Each requirement has a fresh session. Tools execute sequentially because they
share that session's working data. Strict arguments, verdict/citation validation,
call limits, and required gap logging reject invalid or incomplete runs. See the
[tool contracts and execution walkthrough](docs/agent.md).

```bash
python -m scripts.benchmark --pipeline agent --limit 5
python -m scripts.benchmark --pipeline agent --model qwen3.5:4b \
    --thinking --max-tokens 4096 --audit-max-tokens 1024 --out results/runs/agent-run
```

[Notebook 05](notebooks/05_agent_evaluation_benchmark.ipynb) runs the same agent
with configurable limits and optional LangChain debug output. It starts with five
requirements; set `limit=None` for the full benchmark. Model inputs include only
requirement IDs/text, not benchmark labels or expected answers. Failed audits count
as `INVALID`; reports preserve errors and finding IDs. The agent accepts `--k`
from 1 through `MAX_RETRIEVAL_K` (default 10). When `--k` is omitted, the agent
retrieves up to five clauses, bounded by that cap. Baseline runs support
`--cache` and `--request-cache`.

The source-evidence experiment selected for integration completed **50/50 audits
with zero tool errors**, matching **37/50 verdicts (74%)**. Five requirements were
incorrectly labeled Meets. These are development-benchmark results, not proof of
reliable compliance judgments; see [the measured results and limitations](docs/agent.md#measured-source-evidence-experiment).

## Recorded canonical RAG benchmark

These figures describe the earlier model-written-evidence RAG configuration,
not a rerun of the current defaults. The November 7, 2026 evaluation used `qwen3:4b`, `nomic-embed-text`, top-k 5,
the corrected 130-clause NASA corpus, and all 50 benchmark requirements without
cached predictions. The directional prompt and rationale-first verdict schema
achieved the following results, compared with 36% accuracy for the prior baseline:

| Metric | Value |
| --- | --- |
| Verdict accuracy | 74% (37/50) |
| Macro F1 | 0.7005 |
| Retrieval Hit@1 | 62% |
| Retrieval Hit@5 | 98% |
| Meets recall | 90.91% |
| Partial recall | 35.71% |
| Gap recall | 85.71% |
| Accepted verdicts | 49/50 |
| Invalid audits | 1 |

Five `Meets` predictions were incorrect against the benchmark: requirements
5, 9, 13, 16, and 23. These are five of 25 approvals (20%). The model still
struggles with partially satisfied obligations and selecting the intended NASA
clause. Accepted verdicts pass schema, citation, and evidence checks; those checks
do not establish that the compliance judgment is correct.

Each verdict evaluates one model-selected clause. `Meets` means the model judges
that clause's obligations satisfied; it does not establish coverage of every
applicable NASA clause or overall project compliance. The benchmark uses an intended
clause, so a different selection can answer a narrower question. For example,
measuring coverage during tests may address clause 4.5.10 while omitting the
tracking, recording, and reporting required by clause 4.5.9.

The 50 requirements have been reused during development, so these results do not
demonstrate generalization; independently reviewed, unseen requirements are needed.
This is an experimental compliance assistant, not a validated automated compliance
authority. Full-run outputs remain local, ignored artifacts under `results/runs/`.

## Preserved October baseline

See [colab/README.md](colab/README.md) for local and Colab instructions. This
baseline uses FAISS/NumPy retrieval and retains its original prompts, model
defaults, judges, verdict validation, evaluation, and reports. The module extraction
added checks for empty/malformed inputs and invalid numeric arguments, and limits
cache persistence and reuse to grounded verdicts. These safeguards preserve the
valid-input algorithms; the relocation was not entirely mechanical. Its lean
dependency file remains at `requirements-october.txt`; `requirements.txt` serves the canonical
workflow. Installing `python -m pip install -e '.[october]'` includes both workflows
and provides the October `compliance-rag` console command. Optional October extras
are `sbert`, `claude`, `gemini`, and `faiss`.

The published October Ollama v2 run has 50 benchmark rows and top-k 5. See its
[report](results/october/report.md), [metrics](results/october/metrics.json), and
[provenance](results/october/README.md).

## Request cache

`src/api_layer.py` adds an opt-in, in-memory request cache around the teammate's
rate limiting and retry wrapper. Repeated requests reuse completed results and
bypass the provider and rate limiter. Run the offline demo with no dependencies:

```bash
python3 -m scripts.demo_request_cache
```

See [request cache usage](docs/request-cache.md) for setup, expiration, concurrency,
statistics and tests. Enable it in either pipeline CLI with `--request-cache`;
the existing persistent `--cache` option can be used alongside it.

## Tests

```bash
python -m pytest -q
```

See [agent verification](docs/agent.md#verify-offline) for dependency setup,
tool validation, source-evidence checks, and the limits of offline tests.

Project context: [challenge overview](Challenge-Project-Overview.md),
[getting started](Getting-Started-for-Fellows.md), and [data documentation](data/README.md).
