"""Evaluate canonical RAG or the agent using the existing Chroma index and Ollama."""

import argparse
from os.path import abspath
from pathlib import Path
import sys

from httpx import RequestError
from ollama import Client, ResponseError

from src.agent import run_agent
from src.api_layer import RequestCache
from src.cache import validate_cache_path
from src.config import (
    AGENT_MAX_TOKENS, AUDIT_MAX_TOKENS, BENCHMARK_PATH, COLLECTION_NAME,
    DEFAULT_AGENT_K, DEFAULT_RETRIEVAL_K, EMBEDDING_MODEL, GENERATION_MODEL,
    GENERATION_TEMPERATURE, MAX_RETRIEVAL_K,
    OLLAMA_HOST, PROJECT_ROOT, VECTOR_STORE_PATH,
)
from src.evaluation import evaluate, load_benchmark
from src.rag import create_audit_client, run_audits
from src.reporting import save_results, validate_output_directory
from src.vector_store import get_embeddings, load_vector_store


def display_path(path: str | Path) -> str:
    """Display paths inside the checkout starting at the repository folder."""
    absolute = Path(abspath(path))
    if absolute.is_relative_to(PROJECT_ROOT):
        return str(Path(PROJECT_ROOT.name) / absolute.relative_to(PROJECT_ROOT))
    return str(path)


def validate_model_capabilities(model, host, *, thinking, is_agent):
    """Check the model's advertised controls before running any audits."""
    thinking_options = None

    def read_thinking_options(response):
        # The Ollama SDK's typed show response may omit the newer thinking field.
        nonlocal thinking_options
        if response.is_success:
            response.read()
            thinking_options = (response.json().get("thinking") or {}).get("values")

    with Client(host=host, timeout=10, event_hooks={"response": [read_thinking_options]}) as ollama:
        capabilities = ollama.show(model).capabilities

    # Older servers can omit capabilities or thinking controls, leaving runtime
    # errors to the existing pipeline handling.
    if capabilities is not None:
        if "completion" not in capabilities:
            raise ValueError(f"Model {model!r} does not support text generation")
        if is_agent and "tools" not in capabilities:
            raise ValueError(f"Model {model!r} does not support tool calling for the agent pipeline")
    if thinking:
        if thinking_options == [False] or (
            thinking_options is None and capabilities is not None and "thinking" not in capabilities
        ):
            raise ValueError(f"Model {model!r} does not support --thinking")
    if (is_agent or not thinking) and thinking_options is not None and False not in thinking_options:
        role = " for internal agent assessments" if is_agent else ""
        # Ollama accepts think=false for this tag, but it can still emit reasoning.
        if model != "qwen3:4b" or thinking_options != [True]:
            raise ValueError(f"Model {model!r} cannot disable thinking{role}")
        print(
            f"Model {model!r} compatibility exception: requesting thinking off{role}. "
            "Ollama reports that thinking cannot be disabled, so reasoning may appear in the response.",
            file=sys.stderr,
        )
    if capabilities is None or (
        thinking_options is None and "thinking" in capabilities and (is_agent or not thinking)
    ):
        print(f"Ollama did not report enough model metadata to verify all settings for {model!r}.", file=sys.stderr)


def create_parser(*, exit_on_error=True):
    parser = argparse.ArgumentParser(description=__doc__, exit_on_error=exit_on_error)
    parser.add_argument("--model", default=GENERATION_MODEL, help="Generation model (default: GENERATION_MODEL)")
    parser.add_argument(
        "--pipeline", choices=("baseline", "agent"), default="baseline",
        help=f"Pipeline (default: baseline, agent k: 1–{MAX_RETRIEVAL_K})",
    )
    parser.add_argument(
        "--thinking", action=argparse.BooleanOptionalAction, default=False,
        help="Enable thinking for baseline generation or agent orchestration (default: off)",
    )
    parser.add_argument(
        "--max-tokens", type=int,
        help=f"Generation limit (baseline: {AUDIT_MAX_TOKENS}, agent: {AGENT_MAX_TOKENS})",
    )
    parser.add_argument(
        "--audit-max-tokens", type=int,
        help=f"Agent assessment generation limit (default: {AUDIT_MAX_TOKENS})",
    )
    parser.add_argument("--limit", type=int, help="Evaluate only the first N benchmark requirements")
    parser.add_argument(
        "--k", type=int,
        help=f"Number of clauses to retrieve (defaults: baseline {DEFAULT_RETRIEVAL_K}, agent {DEFAULT_AGENT_K})",
    )
    parser.add_argument("--cache", help="JSONL cache path for resuming completed baseline audits")
    parser.add_argument("--out", help="Directory for evaluation artifacts (existing files are never overwritten)")
    parser.add_argument(
        "--request-cache", action="store_true",
        help="Reuse identical validated baseline requests within this run",
    )
    return parser


def resolve_config(args):
    """Validate benchmark options and resolve defaults without loading evaluation resources."""
    if not args.model or not args.model.strip():
        raise ValueError("Specify a model with --model or GENERATION_MODEL")
    for flag, value in (
        ("--limit", args.limit), ("--k", args.k),
        ("--max-tokens", args.max_tokens), ("--audit-max-tokens", args.audit_max_tokens),
    ):
        if value is not None and value < 1:
            raise ValueError(f"{flag} must be positive")
    is_agent = args.pipeline == "agent"
    k = args.k if args.k is not None else (DEFAULT_AGENT_K if is_agent else DEFAULT_RETRIEVAL_K)
    if is_agent and k > MAX_RETRIEVAL_K:
        raise ValueError(f"--pipeline agent requires --k between 1 and {MAX_RETRIEVAL_K}")
    if is_agent and args.cache is not None:
        raise ValueError("--pipeline agent cannot be combined with --cache; agent caching is not supported")
    if is_agent and args.request_cache:
        raise ValueError("--pipeline agent cannot be combined with --request-cache; agent caching is not supported")
    if not is_agent and args.audit_max_tokens is not None:
        raise ValueError("--audit-max-tokens requires --pipeline agent")
    if args.cache is not None:
        validate_cache_path(args.cache)
    if args.out is not None:
        validate_output_directory(args.out, input_paths=[args.cache] if args.cache else [])

    max_tokens = args.max_tokens or (AGENT_MAX_TOKENS if is_agent else AUDIT_MAX_TOKENS)
    config = {
        "pipeline": args.pipeline,
        "model": args.model,
        "thinking": args.thinking,
        "max_tokens": max_tokens,
        "temperature": GENERATION_TEMPERATURE,
        "k": k,
        "limit": args.limit,
        "embedding_model": EMBEDDING_MODEL,
        "benchmark_dataset": display_path(BENCHMARK_PATH),
        "vector_store_path": display_path(VECTOR_STORE_PATH),
        "collection_name": COLLECTION_NAME,
    }
    if is_agent:
        config.update(audit_thinking=False, audit_max_tokens=args.audit_max_tokens or AUDIT_MAX_TOKENS)
    else:
        cache = display_path(args.cache) if args.cache is not None else None
        config.update(cache=cache, request_cache=args.request_cache)
    return config


def main(argv=None):
    parser = create_parser()
    args = parser.parse_args(argv)
    try:
        config = resolve_config(args)
    except ValueError as exc:
        parser.error(str(exc))

    is_agent = args.pipeline == "agent"
    k = config["k"]
    max_tokens = config["max_tokens"]
    audit_max_tokens = config["audit_max_tokens"] if is_agent else max_tokens
    audit_thinking = config["audit_thinking"] if is_agent else args.thinking

    benchmark, requirements = load_benchmark(BENCHMARK_PATH)
    if args.limit is not None:
        benchmark = benchmark.head(args.limit)
        requirements = requirements[:args.limit]

    print(f"Evaluation mode: {'Agent' if is_agent else 'Canonical RAG'} (pipeline={args.pipeline})", flush=True)
    print(f"Generation settings: model={args.model}, thinking={'on' if args.thinking else 'off'}, "
          f"max_tokens={max_tokens}, temperature={GENERATION_TEMPERATURE}", flush=True)
    if is_agent:
        print(f"Internal assessment: thinking=off, max_tokens={audit_max_tokens}", flush=True)
    try:
        try:
            validate_model_capabilities(args.model, OLLAMA_HOST, thinking=args.thinking, is_agent=is_agent)
        except ValueError as exc:
            parser.error(str(exc))
        print("Loading persistent Chroma index...")
        embeddings = get_embeddings(model=EMBEDDING_MODEL, host=OLLAMA_HOST)
        vector_store = load_vector_store(
            path=VECTOR_STORE_PATH, collection_name=COLLECTION_NAME, embeddings=embeddings,
        )
        client = create_audit_client(
            model=args.model, host=OLLAMA_HOST, reasoning=audit_thinking, num_predict=audit_max_tokens,
        )
        print(f"Auditing {len(benchmark)} requirements...", flush=True)
        if is_agent:
            records = []
            for index, (requirement_id, requirement_text) in enumerate(requirements, 1):
                record = run_agent(
                    requirement_id, requirement_text, vector_store, client=client, k=k,
                    reasoning=args.thinking, agent_num_predict=max_tokens,
                )
                records.append(record)
                status = record.verdict.verdict if record.verdict else "FAILED"
                print(f"[{index}/{len(requirements)}] {requirement_id}: {status}", flush=True)
        else:
            request_cache = RequestCache() if args.request_cache else None
            options = {"request_cache": request_cache} if request_cache is not None else {}
            records = run_audits(requirements, vector_store, client, k=k, cache_path=args.cache, **options)
            if request_cache is not None:
                print("Request cache:", request_cache.summary())
    except (ConnectionError, RequestError, ResponseError) as exc:
        raise SystemExit(f"Evaluation stopped: Ollama service failure: {exc}") from exc

    rows, metrics, matrix = evaluate(benchmark, records, k=k)
    print(f"\nEvaluated {metrics['n']} requirements (k={k}, model={args.model}).")
    print(f"Verdict accuracy: {metrics['verdict_accuracy']:.2%}; macro F1: {metrics['macro_f1']:.4f}")
    print(f"Retrieval Hit@1: {metrics['retrieval']['hit_at_1']:.2%}; "
          f"Hit@{k}: {metrics['retrieval'][f'hit_at_{k}']:.2%}")
    print(f"Schema valid: {metrics['schema_valid_rate']:.2%}; "
          f"failed audits: {sum(record.verdict is None for record in records)}")
    membership = metrics["citation_groundedness"]
    membership_text = f"{membership:.2%}" if membership is not None else "N/A"
    print(f"Citation membership: {membership_text} "
          f"({metrics['citation_groundedness_n']} valid verdicts); "
          f"cited gold clause: {metrics['cited_gold_clause_rate']:.2%}")
    if args.out is not None:
        out = save_results(
            args.out, records, rows, metrics, matrix, model=args.model, mode=args.pipeline, config=config,
        )
        print(f"Saved evaluation results to {display_path(out)}")


if __name__ == "__main__":
    main()
