"""Benchmark execution with the real pipeline/evaluator and mocked services."""

from unittest.mock import Mock, call
import copy
import json
import os
from pathlib import Path
import runpy

import dotenv
import httpx
import pandas as pd
import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from ollama import Client, ResponseError

from scripts import benchmark as benchmark_cli
from src import agent, config as app_config, rag
from src.evaluation import evaluate
from src.schemas import AuditDecision
from src.vector_store import get_embeddings


@pytest.fixture
def model_metadata(monkeypatch):
    """Exercise the real metadata request without a running Ollama server."""
    requests = []
    metadata = {
        "capabilities": ["completion", "tools", "thinking"],
        "thinking": {"values": [False, True]},
    }

    def respond(request):
        requests.append(request)
        return httpx.Response(200, json={"model_info": {}, **metadata})

    def make_client(**kwargs):
        return Client(**kwargs, transport=httpx.MockTransport(respond))

    monkeypatch.setattr(benchmark_cli, "Client", make_client)
    return requests, metadata


@pytest.mark.parametrize("use_cache", [False, True])
@pytest.mark.parametrize("use_reporting", [False, True])
@pytest.mark.parametrize("k", [3, 11])
def test_main_loads_resources_once_limits_work_and_evaluates(
    monkeypatch, capsys, clause_data, decision_data, tmp_path, model_metadata, use_cache, use_reporting, k,
):
    benchmark = pd.DataFrame([
        {"requirement_id": req_id, "requirement_text": text, "clause_id": "4.1.2", "label": "Meets"}
        for req_id, text in [("r3", "First requirement"), ("r1", "Second requirement"), ("r2", "Third requirement")]
    ])
    requirements = list(benchmark[["requirement_id", "requirement_text"]].itertuples(index=False, name=None))
    load_benchmark = Mock(return_value=(benchmark, requirements))
    monkeypatch.setattr(benchmark_cli, "load_benchmark", load_benchmark)
    benchmark_path = tmp_path / "custom-benchmark.csv"
    monkeypatch.setattr(benchmark_cli, "BENCHMARK_PATH", benchmark_path)
    store = Mock()
    store.embeddings = get_embeddings()
    store._collection.metadata = None
    store._collection.configuration_json = {}
    store.get.return_value = {
        "ids": ["one"], "documents": ["Search text"],
        "metadatas": [clause_data], "embeddings": [[0.1, 0.2]],
    }
    store.similarity_search.return_value = [Document(page_content="Search text", metadata=clause_data)]
    load_store = Mock(return_value=store)
    monkeypatch.setattr(benchmark_cli, "load_vector_store", load_store)
    client = Mock()
    client.model_dump.return_value = rag.create_audit_client().model_dump(mode="json")
    client.with_structured_output.return_value.invoke.return_value = AuditDecision.model_validate(decision_data)
    make_client = Mock(return_value=client)
    monkeypatch.setattr(rag, "ChatOllama", make_client)
    evaluate_records = Mock(wraps=evaluate)
    monkeypatch.setattr(benchmark_cli, "evaluate", evaluate_records)
    run_audits = Mock(wraps=rag.run_audits)
    monkeypatch.setattr(benchmark_cli, "run_audits", run_audits)
    run_agent = Mock()
    monkeypatch.setattr(benchmark_cli, "run_agent", run_agent)

    args = ["--limit", "2", "--k", str(k)]
    if use_cache:
        args += ["--cache", str(tmp_path / "cache.jsonl")]
    if use_reporting:
        args += ["--out", str(tmp_path / "run")]
    benchmark_cli.main(args)

    load_benchmark.assert_called_once_with(benchmark_path)
    run_agent.assert_not_called()
    run_audits.assert_called_once_with(
        requirements[:2], store, client, k=k,
        cache_path=str(tmp_path / "cache.jsonl") if use_cache else None,
    )
    assert load_store.call_args.kwargs["path"] == benchmark_cli.VECTOR_STORE_PATH
    assert load_store.call_args.kwargs["collection_name"] == benchmark_cli.COLLECTION_NAME
    assert load_store.call_args.kwargs["embeddings"].model == benchmark_cli.EMBEDDING_MODEL
    make_client.assert_called_once_with(
        model=rag.GENERATION_MODEL,
        base_url=rag.OLLAMA_HOST,
        temperature=app_config.GENERATION_TEMPERATURE,
        num_predict=app_config.AUDIT_MAX_TOKENS,
        reasoning=False,
    )
    assert store.similarity_search.call_count == 2
    assert client.with_structured_output.call_count == 2
    evaluated_benchmark, records = evaluate_records.call_args.args
    assert evaluated_benchmark.requirement_id.tolist() == ["r3", "r1"]
    assert [record.requirement_id for record in records] == ["r3", "r1"]
    assert evaluate_records.call_args.kwargs == {"k": k}
    output = capsys.readouterr().out
    assert "Evaluation mode: Canonical RAG" in output
    assert (f"model={benchmark_cli.GENERATION_MODEL}, thinking=off, "
            f"max_tokens={app_config.AUDIT_MAX_TOKENS}, "
            f"temperature={app_config.GENERATION_TEMPERATURE}") in output
    assert "Evaluated 2 requirements" in output
    assert "Verdict accuracy: 100.00%" in output
    if use_reporting:
        assert "Saved evaluation results to" in output
        saved = json.loads((tmp_path / "run" / "audit_records.json").read_text())
        assert [record["requirement_id"] for record in saved] == ["r3", "r1"]
        assert json.loads((tmp_path / "run" / "metrics.json").read_text())["verdict_accuracy"] == 1.0
        report = (tmp_path / "run" / "report.md").read_text()
        assert "# Canonical RAG evaluation" in report
        assert "Pipeline: baseline" in report
        assert f"Model: {benchmark_cli.GENERATION_MODEL}" in report
        assert json.loads((tmp_path / "run" / "config.json").read_text()) == {
            "pipeline": "baseline", "model": benchmark_cli.GENERATION_MODEL, "thinking": False,
            "max_tokens": app_config.AUDIT_MAX_TOKENS, "temperature": app_config.GENERATION_TEMPERATURE,
            "k": k, "limit": 2,
            "embedding_model": benchmark_cli.EMBEDDING_MODEL, "benchmark_dataset": str(benchmark_path),
            "vector_store_path": benchmark_cli.display_path(benchmark_cli.VECTOR_STORE_PATH),
            "collection_name": benchmark_cli.COLLECTION_NAME,
            "cache": str(tmp_path / "cache.jsonl") if use_cache else None, "request_cache": False,
        }
    else:
        assert "Saved evaluation results" not in output
        assert not (tmp_path / "run").exists()
    if use_cache:
        assert "0 reused; 2 newly audited" in output
        if use_reporting:
            # Keep the first report; give the resumed run its own destination.
            args[-1] = str(tmp_path / "resumed")
        benchmark_cli.main(args)
        assert store.similarity_search.call_count == 2
        assert client.with_structured_output.call_count == 2
        assert "2 reused; 0 newly audited" in capsys.readouterr().out
        if use_reporting:
            assert json.loads((tmp_path / "resumed" / "metrics.json").read_text()) == json.loads(
                (tmp_path / "run" / "metrics.json").read_text()
            )


@pytest.mark.parametrize("limit", [None, 2])
@pytest.mark.parametrize("k", [None, 1])
@pytest.mark.parametrize("override", [False, True])
def test_agent_mode_reuses_services_isolates_runs_and_reports_failures(
    monkeypatch, tmp_path, capsys, clause_data, decision_data, model_metadata, limit, k, override,
):
    # Use the real loader and evaluator. Gold data must stop at the loader's pairs.
    benchmark = pd.DataFrame([
        {"requirement_id": req_id, "requirement_text": text, "clause_id": "4.1.2",
         "label": label, "rationale": "REFERENCE RATIONALE MUST NOT REACH AGENT"}
        for req_id, text, label in [
            ("r3", "First requirement", "Gap"),
            ("r1", "Second requirement", "Partial"),
            ("r2", "Third requirement", "Meets"),
        ]
    ])
    benchmark_path = tmp_path / "benchmark.csv"
    benchmark.to_csv(benchmark_path, index=False)
    monkeypatch.setattr(benchmark_cli, "BENCHMARK_PATH", benchmark_path)
    store = Mock()
    store.similarity_search.return_value = [Document(page_content="Search", metadata=clause_data)]
    load_store = Mock(return_value=store)
    monkeypatch.setattr(benchmark_cli, "load_vector_store", load_store)

    def tool_reply(name, arguments, call_id):
        return AIMessage(content="", tool_calls=[
            {"name": name, "args": arguments, "id": call_id, "type": "tool_call"},
        ])

    # Reuse call/retrieval IDs across runs: these must be scoped to each session.
    success = [
        tool_reply("retrieve_clause", {"query": "focused search"}, "search"),
        tool_reply("check_requirement", {"retrieval_id": "retrieval_1"}, "check"),
    ]
    responses = iter([
        [*success, tool_reply("log_gap", {}, "log"), AIMessage(content="Done")],
        [AIMessage(content="Gap")],  # Cannot inherit the first run's verdict/finding.
        [*success, AIMessage(content="Done")],
    ])
    histories = []

    replies = None
    history = None

    def respond(messages):
        nonlocal replies, history
        if len(messages) == 2:
            history = []
            histories.append(history)
            replies = iter(next(responses))
        history.append(copy.deepcopy(messages))
        return copy.deepcopy(next(replies))

    def bind_tools(tools, **kwargs):
        return Mock(invoke=Mock(side_effect=respond))

    client = Mock()
    client.bind_tools.side_effect = bind_tools
    agent_client = Mock()
    agent_client.bind_tools = client.bind_tools
    client.model_copy.return_value = agent_client
    client.with_structured_output.return_value.invoke.side_effect = [
        AuditDecision(**{**decision_data, "verdict": "Gap", "missing_elements": ["Approval"]}),
        AuditDecision(**decision_data),
    ]
    make_client = Mock(return_value=client)
    monkeypatch.setattr(benchmark_cli, "create_audit_client", make_client)
    run_agent = Mock(wraps=agent.run_agent)
    monkeypatch.setattr(benchmark_cli, "run_agent", run_agent)
    run_audits = Mock()
    monkeypatch.setattr(benchmark_cli, "run_audits", run_audits)
    evaluate_records = Mock(wraps=evaluate)
    monkeypatch.setattr(benchmark_cli, "evaluate", evaluate_records)

    out = tmp_path / "agent-run"
    args = ["--pipeline", "agent", "--out", str(out)]
    if limit is not None:
        args += ["--limit", str(limit)]
    if k is not None:
        args += ["--k", str(k)]
    if override:
        args += ["--model", "agent-override", "--thinking", "--max-tokens", "4096", "--audit-max-tokens", "1024"]
    benchmark_cli.main(args)

    selected = benchmark.head(limit) if limit else benchmark
    configured_k = k or app_config.DEFAULT_AGENT_K
    model = "agent-override" if override else benchmark_cli.GENERATION_MODEL
    agent_tokens = 4096 if override else app_config.AGENT_MAX_TOKENS
    audit_tokens = 1024 if override else app_config.AUDIT_MAX_TOKENS
    load_store.assert_called_once()
    make_client.assert_called_once_with(
        model=model, host=benchmark_cli.OLLAMA_HOST, reasoning=False, num_predict=audit_tokens,
    )
    run_audits.assert_not_called()
    assert run_agent.call_args_list == [
        call(row.requirement_id, row.requirement_text, store, client=client, k=configured_k,
             reasoning=override, agent_num_predict=agent_tokens)
        for row in selected.itertuples()
    ]
    assert client.model_copy.call_args_list == [
        call(update={"num_predict": agent_tokens, "reasoning": override})
    ] * len(selected)
    assert client.with_structured_output.call_count == len(selected) - 1
    agent_client.with_structured_output.assert_not_called()
    assert len(histories) == len(selected)
    for history, row in zip(histories, selected.itertuples()):
        assert len(history[0]) == 2
        assert json.loads(history[0][1].content) == {
            "requirement_id": row.requirement_id, "requirement_text": row.requirement_text,
        }
        assert "REFERENCE RATIONALE" not in history[0][1].content
    assert store.similarity_search.call_args_list == [
        call("focused search", k=configured_k),
    ] * (len(selected) - 1)
    evaluated_benchmark, records = evaluate_records.call_args.args
    assert evaluated_benchmark.requirement_id.tolist() == selected.requirement_id.tolist()
    assert evaluate_records.call_args.kwargs == {"k": configured_k}
    assert records[0].finding_id == "r3:finding_1"
    assert records[1].verdict is None and records[1].finding_id is None and records[1].error
    output = capsys.readouterr().out
    assert "Evaluation mode: Agent" in output
    assert f"model={model}, thinking={'on' if override else 'off'}, max_tokens={agent_tokens}" in output
    assert f"Internal assessment: thinking=off, max_tokens={audit_tokens}" in output
    assert f"Evaluated {len(selected)} requirements (k={configured_k}" in output
    for index, (req_id, status) in enumerate([("r3", "Gap"), ("r1", "FAILED"), ("r2", "Meets")][:len(selected)], 1):
        assert f"[{index}/{len(selected)}] {req_id}: {status}" in output
    saved = json.loads((out / "audit_records.json").read_text())
    assert len(saved) == len(selected)
    assert saved[0]["finding_id"] == "r3:finding_1"
    assert saved[1]["error"] == records[1].error
    predictions = pd.read_csv(out / "predictions.csv", keep_default_na=False)
    assert predictions.pred_verdict.tolist() == ["Gap", "INVALID", "Meets"][:len(selected)]
    assert predictions.iloc[1].audit_error == records[1].error
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["n"] == len(selected) and metrics["k"] == configured_k
    assert metrics["confusion_matrix"]["Partial"]["INVALID"] == 1
    assert f"hit_at_{configured_k}" in metrics["retrieval"]
    report = (out / "report.md").read_text()
    assert "# Agent evaluation" in report
    assert "Pipeline: agent" in report
    assert f"Model: {model}" in report
    assert "Failed audits: 1" in report
    assert json.loads((out / "config.json").read_text()) == {
        "pipeline": "agent", "model": model, "thinking": override, "max_tokens": agent_tokens,
        "audit_thinking": False, "audit_max_tokens": audit_tokens,
        "temperature": app_config.GENERATION_TEMPERATURE,
        "k": configured_k, "limit": limit, "embedding_model": benchmark_cli.EMBEDDING_MODEL,
        "benchmark_dataset": str(benchmark_path),
        "vector_store_path": benchmark_cli.display_path(benchmark_cli.VECTOR_STORE_PATH),
        "collection_name": benchmark_cli.COLLECTION_NAME,
    }


def test_benchmark_paths_start_at_the_checkout_in_report_settings(monkeypatch, tmp_path):
    project = tmp_path / "Aerospace-1D-compliance-copilot"
    project.mkdir()
    monkeypatch.chdir(project)
    monkeypatch.setattr(benchmark_cli, "PROJECT_ROOT", project)
    monkeypatch.setattr(benchmark_cli, "BENCHMARK_PATH", project / "data" / "benchmark.csv")
    monkeypatch.setattr(benchmark_cli, "VECTOR_STORE_PATH", project / "chroma_db")
    args = benchmark_cli.create_parser().parse_args(["--model", "qwen3:4b", "--cache", "cache.jsonl"])
    config = benchmark_cli.resolve_config(args)

    assert config["benchmark_dataset"] == str(Path(project.name) / "data" / "benchmark.csv")
    assert config["vector_store_path"] == str(Path(project.name) / "chroma_db")
    assert config["cache"] == str(Path(project.name) / "cache.jsonl")
    sibling = tmp_path / f"{project.name}-other" / "index"
    assert benchmark_cli.display_path(sibling) == str(sibling)


def test_baseline_overrides_use_distinct_cache_entries(
    monkeypatch, tmp_path, capsys, clause_data, decision_data, model_metadata,
):
    benchmark = pd.DataFrame([
        {"requirement_id": "r1", "requirement_text": "First requirement", "clause_id": "4.1.2", "label": "Meets"}
    ])
    monkeypatch.setattr(benchmark_cli, "load_benchmark", lambda path: (benchmark, [("r1", "First requirement")]))
    monkeypatch.setattr(benchmark_cli, "GENERATION_MODEL", "environment-model")
    store = Mock()
    store.embeddings = get_embeddings()
    store._collection.metadata = None
    store._collection.configuration_json = {}
    store.get.return_value = {
        "ids": ["one"], "documents": ["Search text"], "metadatas": [clause_data], "embeddings": [[0.1, 0.2]],
    }
    store.similarity_search.return_value = [Document(page_content="Search text", metadata=clause_data)]
    monkeypatch.setattr(benchmark_cli, "load_vector_store", Mock(return_value=store))
    invoke = Mock(return_value=AuditDecision.model_validate(decision_data))
    monkeypatch.setattr(rag.ChatOllama, "with_structured_output", Mock(return_value=Mock(invoke=invoke)))
    environment_before = dict(os.environ)
    args = ["--cache", str(tmp_path / "cache.jsonl"), "--request-cache"]
    max_tokens = app_config.AUDIT_MAX_TOKENS + 1
    override = ["--model", "override", "--thinking", "--max-tokens", str(max_tokens)]
    runs = [
        [],
        ["--model", "override"],
        ["--model", "override", "--thinking"],
        override,
        override,
        ["--model", "override", "--thinking", "--no-thinking"],
    ]
    for index, flags in enumerate(runs):
        out = tmp_path / f"run-{index}"
        benchmark_cli.main([*args, *flags, "--out", str(out)])
        output = capsys.readouterr().out
        assert ("1 reused; 0 newly audited" if index in {4, 5} else "0 reused; 1 newly audited") in output
    assert invoke.call_count == 4
    assert dict(os.environ) == environment_before
    assert benchmark_cli.GENERATION_MODEL == "environment-model"
    requests, _ = model_metadata
    assert [json.loads(request.content)["model"] for request in requests] == ["environment-model", *(["override"] * 5)]
    config = json.loads((tmp_path / "run-3" / "config.json").read_text())
    assert config == json.loads((tmp_path / "run-4" / "config.json").read_text())
    assert (config["model"], config["thinking"], config["max_tokens"], config["request_cache"]) == (
        "override", True, max_tokens, True,
    )
    assert "Model: override" in (tmp_path / "run-3" / "report.md").read_text()


def test_config_reads_dotenv_without_setting_environment_variables(monkeypatch):
    file_values = {
        "VECTOR_STORE_PATH": "file-index", "OLLAMA_HOST": "localhost:11434",
        "GENERATION_MODEL": "file-model", "EMBEDDING_MODEL": "file-embedder",
        "COLLECTION_NAME": "file-collection",
    }
    monkeypatch.setattr(dotenv, "dotenv_values", Mock(return_value=file_values))
    for key in file_values:
        monkeypatch.delenv(key, raising=False)
    environment_before = dict(os.environ)
    assert runpy.run_path(app_config.__file__)["GENERATION_MODEL"] == "file-model"
    assert dict(os.environ) == environment_before
    monkeypatch.setenv("GENERATION_MODEL", "shell-model")
    assert runpy.run_path(app_config.__file__)["GENERATION_MODEL"] == "shell-model"


def test_benchmark_settings_use_shell_then_dotenv_then_defaults(monkeypatch):
    file_values = {}
    monkeypatch.setattr(dotenv, "dotenv_values", Mock(return_value=file_values))
    for key in ("VECTOR_STORE_PATH", "OLLAMA_HOST", "EMBEDDING_MODEL", "COLLECTION_NAME"):
        monkeypatch.setenv(key, str(getattr(app_config, key)))
    names = ("AGENT_MAX_TOKENS", "AUDIT_MAX_TOKENS", "MAX_RETRIEVAL_K", "GENERATION_TEMPERATURE")
    for name in names:
        monkeypatch.delenv(name, raising=False)

    def settings():
        config = runpy.run_path(app_config.__file__)
        assert config["DEFAULT_RETRIEVAL_K"] == 5
        assert config["DEFAULT_AGENT_K"] == min(5, config["MAX_RETRIEVAL_K"])
        return tuple(config[name] for name in names)

    assert settings() == (2048, 600, 10, 0)
    file_values.update(
        AGENT_MAX_TOKENS="3072", AUDIT_MAX_TOKENS="800", MAX_RETRIEVAL_K="8", GENERATION_TEMPERATURE="0.2",
    )
    assert settings() == (3072, 800, 8, 0.2)
    monkeypatch.setenv("AGENT_MAX_TOKENS", "4096")
    monkeypatch.setenv("MAX_RETRIEVAL_K", "3")
    monkeypatch.setenv("GENERATION_TEMPERATURE", "0.4")
    assert settings() == (4096, 800, 3, 0.4)
    monkeypatch.setenv("AUDIT_MAX_TOKENS", "1024")
    assert settings() == (4096, 1024, 3, 0.4)


@pytest.mark.parametrize("name", ["AGENT_MAX_TOKENS", "AUDIT_MAX_TOKENS", "MAX_RETRIEVAL_K"])
@pytest.mark.parametrize("value", ["", "0", "-1", "1.5"])
def test_invalid_positive_integer_settings_fail_at_startup(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=f"^{name} must be a positive integer$"):
        runpy.run_path(app_config.__file__)


@pytest.mark.parametrize("value", ["", "-0.1", "nan", "inf"])
def test_invalid_temperature_fails_at_startup(monkeypatch, value):
    monkeypatch.setenv("GENERATION_TEMPERATURE", value)
    with pytest.raises(ValueError, match="^GENERATION_TEMPERATURE must be a finite nonnegative number$"):
        runpy.run_path(app_config.__file__)


@pytest.mark.parametrize("flags, metadata, message", [
    (["--thinking"], {"capabilities": ["completion"]}, "does not support --thinking"),
    (["--thinking"], {"thinking": {"values": [False]}}, "does not support --thinking"),
    ([], {"thinking": {"values": [True]}}, "cannot disable thinking"),
    (["--no-thinking"], {"thinking": {"values": ["low", "high"]}}, "cannot disable thinking"),
    (["--pipeline", "agent", "--thinking"], {"thinking": {"values": ["low", "high"]}},
     "cannot disable thinking for internal agent assessments"),
    (["--pipeline", "agent"], {"capabilities": ["completion"]}, "does not support tool calling"),
    ([], {"capabilities": ["embedding"]}, "does not support text generation"),
])
def test_unsupported_model_capabilities_fail_before_clients_and_index(
    monkeypatch, capsys, model_metadata, flags, metadata, message,
):
    requests, response = model_metadata
    response.clear()
    response.update(metadata)
    load = Mock()
    create = Mock()
    monkeypatch.setattr(benchmark_cli, "load_vector_store", load)
    monkeypatch.setattr(benchmark_cli, "create_audit_client", create)
    with pytest.raises(SystemExit) as exc:
        benchmark_cli.main(["--model", "unsupported", *flags])
    assert exc.value.code == 2
    assert message in capsys.readouterr().err
    assert requests[0].url.path.endswith("/api/show")
    load.assert_not_called()
    create.assert_not_called()


@pytest.mark.parametrize("thinking, is_agent", [(False, False), (False, True), (True, True)])
def test_qwen3_thinking_exception_warns_and_allows_audits(capsys, model_metadata, thinking, is_agent):
    _, response = model_metadata
    response["thinking"] = {"values": [True]}
    benchmark_cli.validate_model_capabilities("qwen3:4b", benchmark_cli.OLLAMA_HOST,
                                              thinking=thinking, is_agent=is_agent)
    warning = capsys.readouterr().err
    assert "compatibility exception: requesting thinking off" in warning
    assert ("for internal agent assessments" in warning) == is_agent
    assert "reasoning may appear in the response" in warning


def test_qwen3_thinking_exception_still_requires_agent_tools(model_metadata):
    _, response = model_metadata
    response["capabilities"] = ["completion", "thinking"]
    response["thinking"] = {"values": [True]}
    with pytest.raises(ValueError, match="does not support tool calling"):
        benchmark_cli.validate_model_capabilities("qwen3:4b", benchmark_cli.OLLAMA_HOST,
                                                  thinking=False, is_agent=True)


def test_legacy_model_metadata_reports_unverified_thinking(capsys, model_metadata):
    _, response = model_metadata
    del response["thinking"]
    benchmark_cli.validate_model_capabilities("legacy", benchmark_cli.OLLAMA_HOST, thinking=False, is_agent=False)
    assert "verify all settings for 'legacy'" in capsys.readouterr().err


@pytest.mark.parametrize("failure", [
    ConnectionError("offline"), httpx.ConnectError("offline"), ResponseError("offline", status_code=503),
])
def test_ollama_service_failure_stops_evaluation(monkeypatch, tmp_path, failure):
    monkeypatch.setattr(benchmark_cli, "validate_model_capabilities", Mock(side_effect=failure))
    evaluate_records = Mock()
    monkeypatch.setattr(benchmark_cli, "evaluate", evaluate_records)
    out = tmp_path / "run"
    with pytest.raises(SystemExit, match="Evaluation stopped: Ollama service failure: offline"):
        benchmark_cli.main(["--out", str(out)])
    evaluate_records.assert_not_called()
    assert not out.exists()


@pytest.mark.parametrize("args, message", [
    (["--agent"], "unrecognized arguments: --agent"),
    (["--pipeline", "unknown"], "invalid choice"),
    (["--max-tokens", "0"], "--max-tokens must be positive"),
    (["--pipeline", "agent", "--audit-max-tokens", "-1"], "--audit-max-tokens must be positive"),
    (["--audit-max-tokens", "600"], "--audit-max-tokens requires --pipeline agent"),
    (["--pipeline", "agent", "--cache", "cache.jsonl"], "agent caching is not supported"),
    (["--pipeline", "agent", "--request-cache"], "cannot be combined with --request-cache"),
    (["--pipeline", "agent", "--k", str(app_config.MAX_RETRIEVAL_K + 1)],
     f"--pipeline agent requires --k between 1 and {app_config.MAX_RETRIEVAL_K}"),
    (["--pipeline", "agent", "--k", "0"], "--k must be positive"),
    (["--pipeline", "agent", "--limit", "0"], "--limit must be positive"),
])
def test_invalid_options_fail_before_benchmark_or_service_initialization(monkeypatch, capsys, args, message):
    resources = [Mock(), Mock(), Mock()]
    for name, resource in zip(("load_benchmark", "load_vector_store", "create_audit_client"), resources):
        monkeypatch.setattr(benchmark_cli, name, resource)
    with pytest.raises(SystemExit) as exc:
        benchmark_cli.main(args)
    assert exc.value.code == 2
    assert message in capsys.readouterr().err
    for resource in resources:
        resource.assert_not_called()


@pytest.mark.parametrize("destination", ["history", "benchmark", "existing", "existing-config", "cache-conflict"])
def test_invalid_output_fails_before_loading_services(monkeypatch, tmp_path, destination):
    from src import reporting

    monkeypatch.setattr(reporting, "PROJECT_ROOT", tmp_path)
    benchmark = tmp_path / "data" / "benchmark.csv"
    benchmark.parent.mkdir()
    benchmark.write_text("benchmark input")
    history = tmp_path / "results" / "october"
    history.mkdir(parents=True)
    published = history / "metrics.json"
    published.write_text("historical metrics")
    out = {"history": history, "benchmark": benchmark, "existing": tmp_path / "existing",
           "existing-config": tmp_path / "existing-config", "cache-conflict": tmp_path / "new-run"}[destination]
    args = ["--out", str(out)]
    existing_artifact = "report.md" if destination == "existing" else "config.json"
    if destination in {"existing", "existing-config"}:
        out.mkdir()
        (out / existing_artifact).write_text("existing input")
    if destination == "cache-conflict":
        args += ["--cache", str(out / "config.json" / "cache.jsonl")]
    load = Mock()
    monkeypatch.setattr(benchmark_cli, "load_vector_store", load)
    with pytest.raises(SystemExit) as exc:
        benchmark_cli.main(args)
    assert exc.value.code == 2
    load.assert_not_called()
    assert benchmark.read_text() == "benchmark input"
    assert published.read_text() == "historical metrics"
    if destination in {"existing", "existing-config"}:
        assert (out / existing_artifact).read_text() == "existing input"
    if destination == "cache-conflict":
        assert not out.exists()


@pytest.mark.parametrize("with_output", [False, True])
@pytest.mark.parametrize("relative", ["results/october/cache.jsonl", "data/cache.jsonl", "source.py"])
def test_invalid_cache_fails_before_reading_benchmark_or_loading_services(
    monkeypatch, tmp_path, with_output, relative,
):
    from src import cache

    monkeypatch.setattr(cache, "PROJECT_ROOT", tmp_path)
    path = tmp_path / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'{"key":')
    read = Mock()
    load = Mock()
    monkeypatch.setattr(benchmark_cli, "load_benchmark", read)
    monkeypatch.setattr(benchmark_cli, "load_vector_store", load)
    args = ["--cache", str(path)]
    if with_output:
        args += ["--out", str(tmp_path / "run")]
    with pytest.raises(SystemExit) as exc:
        benchmark_cli.main(args)
    assert exc.value.code == 2
    read.assert_not_called()
    load.assert_not_called()
    assert path.read_bytes() == b'{"key":'
    assert not (tmp_path / "run").exists()
