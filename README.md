# Aerospace Compliance Copilot | Break Through Tech AI Studio

An AI-powered compliance assistant that evaluates software requirements against NASA NPR 7150.2D Software Engineering Requirements using Retrieval-Augmented Generation (RAG) and tool-calling LLM agents.

Developed as part of the Fall 2026 Break Through Tech AI Studio program.

## Table of Contents

- [Team Members](#team-members)
- [Project Highlights](#project-highlights)
- [Project Overview](#project-overview)
- [Data Exploration and Preprocessing](#data-exploration-and-preprocessing)
- [Model Development](#model-development)
- [Results and Key Findings](#results-and-key-findings)
- [Discussion and Reflection](#discussion-and-reflection)
- [Repository Structure](#repository-structure)
- [Setup and Installation](#setup-and-installation)
- [Next Steps](#next-steps)
- [License](#license)
- [Acknowledgments](#acknowledgments)

## Team Members

| Name | GitHub | Contributions |
|---|---|---|
| Aaliyan Qureshi | [@Thatswassup](https://github.com/Thatswassup) | Benchmark development, structured RAG implementation, citation validation, baseline modularization, and caching |
| Alison Lau | [@alisonlau10](https://github.com/alisonlau10) | Performance evaluation, agent tool design, and qualitative error analysis |
| Aylin Lopez | [@aylin0614](https://github.com/aylin0614) | Data collection, audit output formatting, React interface prototyping, and requirement submission design |
| Fristine Sok | [@okfrisbee](https://github.com/okfrisbee) | Data preprocessing, corpus repair, vector indexing, RAG architecture, agent integration, baseline modularization, and model benchmarking |
| Venya Tiwari | [@venyatwi0914](https://github.com/venyatwi0914) | Baseline RAG development, data documentation, API batching and rate limiting, React dashboard, FastAPI integration, and benchmark visualization |

**Challenge Advisor:** Beth Parnell

## Project Highlights

- Developed and evaluated two compliance auditing architectures: a conventional RAG pipeline and a LangChain-based tool-calling agent.
- Restored missing source content in 62 of 130 NASA engineering clauses, improving the completeness of the retrieval corpus.
- Improved verdict classification accuracy from 36% to 74% through iterative RAG development and prompt engineering, achieving a peak benchmark accuracy of 78% across eight model-pipeline configurations.
- Achieved 98% retrieval Hit@5 and completed all 50 benchmark audits using the Qwen3.5-based agent with source-grounded evidence.
- Conducted comparative and qualitative error analysis across 400 audit records, verifying source-text consistency in all 372 accepted assessments.

## Project Overview

Software engineering in safety-critical and regulated industries requires rigorous compliance reviews against established engineering standards. These reviews are often manual, time-consuming, and dependent on specialized domain expertise.

The Compliance Copilot investigates how large language models can automate first-pass compliance reviews by retrieving relevant regulatory clauses, evaluating software requirements, identifying missing obligations, and generating structured audit findings supported by authoritative source evidence.

The system assigns one of three verdicts:

| Verdict | Description |
|---|---|
| `Meets` | Satisfies the applicable obligations of the selected clause. |
| `Partial` | Satisfies some, but not all, applicable obligations. |
| `Gap` | Substantially fails to address the applicable obligations. |

### Business Relevance

Automating initial compliance reviews could reduce engineering review workloads, identify deficiencies earlier in development, and improve consistency and traceability across audits.

Although NASA software engineering requirements serve as our initial use case, the architecture could be adapted to other regulated industries and engineering standards. The system is intended to assist human reviewers rather than replace formal compliance assessments.

## Data Exploration and Preprocessing

### Datasets

| Dataset | Source | Size |
|---|---|---|
| NASA NPR 7150.2D | Official NASA Software Engineering Requirements | 89-page document; 130 extracted SWE records |
| Ground-Truth Benchmark | Team-generated synthetic software requirements | 50 human-labeled requirements |

The NASA corpus contains structured regulatory clauses with SWE identifiers, clause identifiers, requirement text, and associated metadata.

The benchmark contains software requirements with corresponding reference clauses, compliance labels, and human-written rationales. Reference labels and expected answers are withheld from the model during inference.

### Exploratory Data Analysis

#### Figure 1. Benchmark Verdict Distribution

```mermaid
pie showData
    title Ground-Truth Verdict Distribution (n = 50)
    "Meets (44%)" : 22
    "Partial (28%)" : 14
    "Gap (28%)" : 14
```

**Insight:** Although Meets is the largest individual class, 56% of requirements contain some degree of noncompliance. Consequently, accuracy alone is insufficient for evaluating performance; per-class recall, macro F1, and noncompliance detection are also important.

#### Figure 2. NASA Corpus Completeness

```mermaid
pie showData
    title NASA Corpus Repair (n = 130)
    "Records requiring repair (47.7%)" : 62
    "Unchanged records (52.3%)" : 68
```

**Insight:** Nearly half of the original extracted records were missing source content. Even when retrieval identified the correct clause, incomplete text could prevent the model from evaluating all relevant obligations.

### Data Preprocessing

The original NASA extraction omitted enumerated obligations, nested lists, supporting conditions, explanatory notes, and table content.

We reviewed and repaired 62 affected records against the official NASA document while preserving original clause identifiers, SWE identifiers, and record ordering. The corrected corpus was converted into one document per SWE record and embedded into a persistent vector database.

Benchmark labels remained unchanged during corpus repair.

**Resources:** [Official NASA Standard](https://swehb.nasa.gov/spaces/SITE/pages/123601159/NPR%2B7150.2D) | [Dataset Documentation](data/README.md) | [Corpus Repair](docs/nasa-corpus-repair.md)

## Model Development

We implemented two architectures that share the same regulatory corpus, retrieval components, audit schemas, and evaluation framework.

Both approaches use pretrained language models without additional weight training or fine-tuning. Development instead focused on retrieval quality, prompt engineering, structured output validation, and agent orchestration.

### Baseline RAG Pipeline

```mermaid
flowchart TD
    A[Software Requirement] --> B[Query Embedding]
    B --> C[ChromaDB Retrieval]
    D[NASA Engineering Clauses] --> E[Document Embeddings]
    E --> C
    C --> F[Top-K Relevant Clauses]
    F --> G[LLM Compliance Assessment]
    G --> H[Schema and Citation Validation]
    H --> I[Structured Audit Result]
```

The baseline retrieves relevant NASA clauses through semantic similarity search and provides them to a language model for compliance assessment. The generated judgment is validated against a structured schema, and evidence is copied directly from the selected source clause.

This fixed execution sequence provides a consistent foundation for evaluating retrieval and classification performance.

### Tool-Calling Compliance Agent

```mermaid
flowchart TD
    A[Software Requirement] --> B[LangChain Agent]
    B --> C[retrieve_clause]
    C --> D[ChromaDB]
    D --> B
    B --> E[check_requirement]
    E --> F[Canonical RAG Assessment]
    F --> B
    B --> G{Compliance Verdict}
    G -->|Meets| I[Validated Audit Result]
    G -->|Partial or Gap| H[log_gap]
    H --> I
```

The agent extends the baseline by allowing the language model to dynamically orchestrate three tools:

| Tool | Purpose |
|---|---|
| `retrieve_clause` | Searches for relevant NASA engineering clauses. |
| `check_requirement` | Evaluates the requirement against retrieved clauses. |
| `log_gap` | Records validated Partial or Gap findings. |

Each requirement receives an independent audit session. Tool arguments, retrieval identifiers, citations, and execution limits are validated to prevent incomplete or unsupported results from being accepted.

See the [agent documentation](docs/agent.md) for additional implementation details.

### Technology Selection

| Technology | Justification |
|---|---|
| Python | Supports modular development and machine learning workflows. |
| ChromaDB | Provides persistent vector storage and semantic retrieval. |
| Nomic Embed Text | Generates vector representations of regulatory clauses and software requirements. |
| Ollama | Enables local inference and comparison of pretrained language models. |
| LangChain | Manages agent orchestration and tool execution. |
| Pydantic | Enforces structured audit outputs and tool argument validation. |
| Pandas | Supports dataset manipulation and benchmark analysis. |
| FAISS | Supports vector retrieval in the preserved October baseline. |

### Prompt Engineering and Reliability

Early experiments demonstrated that retrieving the correct clause did not necessarily produce a correct compliance verdict.

We redesigned the audit prompt to evaluate regulatory obligations before assigning a verdict. Additional improvements included rationale-first structured outputs, explicit identification of missing elements, citation validation, programmatic source-evidence extraction, controlled retries, and agent execution safeguards.

## Results and Key Findings

### Evaluation Methodology

Both architectures were evaluated on the same 50-requirement benchmark using:

- **Verdict accuracy and macro F1:** Classification performance across the three compliance classes.
- **Retrieval Hit@1 and Hit@5:** Whether the expected clause appears among the retrieved results.
- **Cited gold clause rate:** Frequency with which the cited clause matches the benchmark reference clause.
- **Gap precision and recall:** Ability to identify requirements labeled `Gap`.
- **Noncompliance precision and recall:** Ability to identify requirements labeled `Partial` or `Gap`.
- **Schema validity and citation groundedness:** Structural validity and citation membership within retrieved source documents.

Failed audits are recorded as `INVALID` and count against overall performance.

### Development Progression

| Experiment | Verdict Accuracy |
|---|---:|
| Early RAG experiment | 36% |
| October published RAG baseline | 62% |
| November optimized RAG | 74% |
| December Qwen3.5 agent | 74% |
| December best-performing RAG configuration | **78%** |

These results represent different development stages and configurations rather than a controlled ablation study.

### Final Model Comparison

Four locally hosted language models were evaluated across both architectures. All configurations used the corrected corpus, `nomic-embed-text`, top-k retrieval of five, temperature zero, and thinking mode disabled.

Both architectures used a 600-token assessment generation budget, while the agent used an additional 2,048-token generation budget per orchestration turn. These differences in generation settings should be considered when interpreting performance and runtime comparisons.

| Model | Baseline Accuracy | Agent Accuracy | Baseline Macro F1 | Agent Macro F1 |
|---|---:|---:|---:|---:|
| Qwen3 4B | 72% | 42% | 0.6783 | 0.5143 |
| Qwen3.5 4B | 74% | **74%** | 0.7070 | **0.7200** |
| Nemotron 3 Nano 4B | **78%** | 68% | **0.7563** | 0.6706 |
| Gemma 4 E4B | 68% | 62% | 0.6859 | 0.6184 |

Nemotron achieved the highest overall accuracy within the baseline architecture, while Qwen3.5 achieved the strongest agent performance.

### Qwen3.5 Baseline vs. Agent

| Metric | Baseline | Agent |
|---|---:|---:|
| Verdict Accuracy | 74% | 74% |
| Macro F1 | 0.7070 | **0.7200** |
| Retrieval Hit@1 | 62% | 62% |
| Retrieval Hit@5 | 98% | 98% |
| Cited Gold Clause Rate | 82% | 82% |
| Schema Valid Rate | 100% | 100% |
| Citation Groundedness | 100% | 100% |
| Gap Precision | 68.75% | **75%** |
| Gap Recall | 78.57% | **85.71%** |
| Noncompliance Precision | **91.30%** | 85.19% |
| Noncompliance Recall | 75% | **82.14%** |
| Incorrect Meets Predictions | 7 | **5** |
| Completed Audits | 50/50 | 50/50 |
| Benchmark Runtime | **179 s** | 445 s |

The Qwen3.5 agent maintained the same overall accuracy while improving gap detection, increasing noncompliance recall, and reducing incorrect approvals from seven to five. These gains came with lower noncompliance precision and approximately 2.5 times the baseline execution time.

The results demonstrate that agentic architectures do not inherently outperform conventional RAG and introduce trade-offs between performance, reliability, and computational overhead.

**Evaluation artifacts:** [October Baseline](results/october/) | [December Model Comparison](results/runs/model-comparison-20261205/) | [Benchmark Summary](results/runs/model-comparison-20261205/summary.csv)

## Discussion and Reflection

### What Worked

- **Corpus repair:** Restoring missing regulatory text improved the completeness of information available during assessment.
- **Prompt engineering:** The revised obligation-first prompt was part of the iterative development process that improved classification performance relative to early experiments.
- **Source-grounded outputs:** All 372 accepted assessments across eight final configurations contained evidence matching the retrieved regulatory source.
- **Modular architecture:** Shared retrieval, assessment, and evaluation components enabled direct comparisons between the baseline and agent.

### Challenges and Error Analysis

Qualitative analysis of 400 saved audit records, supplemented by AI-assisted review of selected cases, revealed several recurring failure patterns:

- Approving requirements that satisfy only part of a compound obligation.
- Incorrectly interpreting explanatory notes as mandatory requirements.
- Selecting a related but less appropriate regulatory clause.
- Failing to complete required agent operations or exceeding execution limits.

Three of the four evaluated models achieved lower verdict accuracy under agent orchestration. Qwen3 produced 23 invalid agent audits, demonstrating that tool-calling reliability is an important dependency of agent performance.

These findings suggest that improving regulatory reasoning and workflow reliability may provide greater benefits than increasing retrieval accuracy alone.

See the [qualitative error analysis report](results/qualitative_model_comparison/report.md).

### Limitations

The benchmark was reused throughout development and is not an independent held-out test set. Additionally, the system evaluates individual requirement-clause relationships rather than comprehensive regulatory compliance.

Valid citations establish source provenance but do not guarantee correct reasoning or applicability. Further evaluation on unseen requirements and independent domain-expert review are necessary before deployment in safety-critical environments.

## Repository Structure

```text
Aerospace-1D-compliance-copilot/
├── src/                 # RAG and agent implementation
├── data/                # NASA corpus and benchmark datasets
├── notebooks/           # Exploration and evaluation notebooks
├── scripts/             # Setup, indexing, and benchmarking
├── experiments/         # Model comparison configurations
├── results/             # Benchmark results and error analysis
├── docs/                # Technical documentation
├── tests/               # Automated tests
├── colab/               # Preserved October baseline
├── .env.example         # Environment configuration
├── requirements.txt     # Python dependencies
└── README.md
```

### Code Highlights

| File | Purpose |
|---|---|
| [`src/preprocessing.py`](src/preprocessing.py) | Loads NASA records and constructs retrievable documents. |
| [`src/vector_store.py`](src/vector_store.py) | Manages ChromaDB storage and retrieval. |
| [`src/rag.py`](src/rag.py) | Implements retrieval, assessment, and citation validation. |
| [`src/prompts.py`](src/prompts.py) | Defines compliance assessment prompts. |
| [`src/schemas.py`](src/schemas.py) | Defines structured outputs and validation rules. |
| [`src/agent.py`](src/agent.py) | Implements agent orchestration, tools, and audit sessions. |
| [`src/evaluation.py`](src/evaluation.py) | Calculates retrieval and classification metrics. |
| [`src/reporting.py`](src/reporting.py) | Generates structured audit and evaluation reports. |
| [`src/error_analysis.py`](src/error_analysis.py) | Analyzes saved predictions and failure patterns. |
| [`src/cache.py`](src/cache.py) and [`src/api_layer.py`](src/api_layer.py) | Provide caching and API execution utilities. |

The [notebooks directory](notebooks/) contains interactive walkthroughs for preprocessing, vector indexing, retrieval, baseline evaluation, and agent evaluation.

## Setup and Installation

### Prerequisites

- Python 3.10+
- Git
- Ollama (the setup script installs it if missing)
- Debian/Ubuntu-based Linux or Windows Subsystem for Linux (WSL) for the provided setup script
- Permission to install missing system dependencies

### 1. Clone and Configure

```bash
git clone https://github.com/Break-Through-Tech/Aerospace-1D-compliance-copilot.git
cd Aerospace-1D-compliance-copilot

bash scripts/setup.sh
source .venv/bin/activate
test -f .env || cp .env.example .env
```

The setup script creates a virtual environment, installs Python dependencies, and installs Ollama and system prerequisites if missing. If `zstd` is not already installed, install it with the appropriate system privileges before running the script.

Review `.env` to configure the generation model, embedding model, and vector database. The default configuration uses `qwen3.5:4b` and `nomic-embed-text`.

### 2. Start Ollama and Download Models

Start the Ollama server in a separate terminal if it is not already running:

```bash
ollama serve
```

Download the required models:

```bash
ollama pull nomic-embed-text
ollama pull qwen3.5:4b
```

### 3. Build the Vector Index

```bash
python -m scripts.build_index
```

For an existing index, follow the [index verification instructions](docs/nasa-corpus-repair.md) before rebuilding.

### 4. Run the Benchmark

Run a quick evaluation of both architectures:

```bash
python -m scripts.benchmark --pipeline baseline --limit 5
python -m scripts.benchmark --pipeline agent --limit 5
```

Run the full 50-requirement benchmark and save results:

```bash
python -m scripts.benchmark \
    --pipeline baseline \
    --out results/runs/baseline-demo

python -m scripts.benchmark \
    --pipeline agent \
    --out results/runs/agent-demo
```

Saved artifacts include structured JSON audit records, CSV predictions, performance metrics, confusion matrices, Markdown reports, and experiment configurations.

### 5. Audit an Individual Requirement

```python
from src.agent import run_agent
from src.vector_store import load_vector_store

result = run_agent(
    "example-1",
    "The project shall document software requirements "
    "without formal approval.",
    load_vector_store(),
)

if result.error:
    print(result.error)
else:
    print(result.verdict.model_dump_json(indent=2))
```

### 6. Reproduce the Model Comparison

```bash
python -m scripts.benchmark_sweep \
    --config experiments/model_comparison.yaml \
    --out results/model-comparison-demo \
    --pull-missing
```

### 7. Run Automated Tests

```bash
python -m pytest -q
```

Use new output directories for subsequent benchmark runs to avoid overwriting existing results.

### Additional Documentation

- [Agent architecture and configuration](docs/agent.md)
- [NASA corpus repair and index verification](docs/nasa-corpus-repair.md)
- [Request caching](docs/request-cache.md)
- [Qualitative error analysis](docs/error-analysis.md)
- [Original October Colab implementation](colab/README.md)

## Next Steps

- **Independent evaluation:** Expand the benchmark with unseen requirements and additional domain-expert annotations.
- **Obligation-level reasoning:** Evaluate individual obligations within compound clauses before assigning an overall verdict.
- **Improved retrieval:** Explore hybrid search, reranking, and multi-clause compliance assessment.
- **Agent reliability:** Improve tool execution, failure tracing, and generation efficiency.
- **Broader applicability:** Integrate an interactive review interface and extend the architecture to additional engineering standards.

## License

An explicit open-source license has not yet been specified for this repository. NASA source materials remain subject to their respective usage policies.

## Acknowledgments

We thank Break Through Tech AI Studio and our challenge advisor, Beth Parnell, for their guidance and support throughout the project. We also acknowledge NASA for making its software engineering standards publicly accessible.
