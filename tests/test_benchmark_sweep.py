"""Test benchmark sweep planning and reporting without running inference."""

import csv
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import httpx
import pytest
from ollama import Client

from scripts import benchmark, benchmark_sweep


@pytest.fixture
def comparison_preset(tmp_path):
    preset = tmp_path / "model_comparison.yaml"
    preset.write_text(
        'parameters:\n'
        '  model: ["qwen3:4b", "qwen3.5:4b"]\n'
        '  pipeline: [baseline, agent]\n'
        'fixed: {thinking: false, k: 5}\n',
        encoding="utf-8",
    )
    return preset


@pytest.fixture
def mock_ollama(monkeypatch):
    def install(handler):
        def make_client(**kwargs):
            return Client(**kwargs, transport=httpx.MockTransport(handler))

        monkeypatch.setattr(benchmark, "OLLAMA_HOST", "http://ollama.example:11434")
        monkeypatch.setattr(benchmark_sweep, "Client", make_client)

    return install


@pytest.mark.parametrize("pull_flags", [[], ["--pull-missing"]])
def test_model_comparison_dry_run_resolves_all_combinations(
    monkeypatch, tmp_path, capsys, pull_flags, comparison_preset,
):
    run = Mock()
    ollama = Mock()
    monkeypatch.setattr(benchmark_sweep.subprocess, "run", run)
    monkeypatch.setattr(benchmark_sweep, "Client", ollama)
    out = tmp_path / "preview"

    argv = ["--config", str(comparison_preset), "--out", str(out), "--dry-run", *pull_flags]
    assert benchmark_sweep.main(argv) == 0

    lines = capsys.readouterr().out.splitlines()
    configs = [json.loads(line.split(": ", 1)[1]) for line in lines]
    assert [line.split(": ", 1)[0] for line in lines] == [str(out / f"run_{i:03d}") for i in range(1, 5)]
    assert [(config["model"], config["pipeline"]) for config in configs] == [
        ("qwen3:4b", "baseline"), ("qwen3:4b", "agent"),
        ("qwen3.5:4b", "baseline"), ("qwen3.5:4b", "agent"),
    ]
    assert [config["max_tokens"] for config in configs] == [
        benchmark.AUDIT_MAX_TOKENS, benchmark.AGENT_MAX_TOKENS,
        benchmark.AUDIT_MAX_TOKENS, benchmark.AGENT_MAX_TOKENS,
    ]
    for config in configs:
        assert config["limit"] is None and config["thinking"] is False and config["k"] == 5
        if config["pipeline"] == "agent":
            assert config["audit_max_tokens"] == benchmark.AUDIT_MAX_TOKENS
    assert not out.exists()
    run.assert_not_called()
    ollama.assert_not_called()


@pytest.mark.parametrize(("source", "message"), [
    ("parameters: {temperature: [1]}", "Unknown benchmark parameter"),
    ("parameters: {out: [dest]}", "Unknown benchmark parameter"),
    ("parameters: {model: []}", "must be a nonempty list"),
    ("fixed: {k: true}", "requires int values"),
    ("fixed: {thinking: 'false'}", "requires bool values"),
    ("fixed: {model: '  '}", "requires str values"),
    ("fixed: {model: first, model: second}", "Duplicate YAML key"),
    ("fixed: {max-tokens: 10}\nparameters: {max_tokens: [20]}", "only once"),
    ("fixed: {pipeline: other}", "invalid choice"),
    ("fixed: {limit: 0}", "--limit must be positive"),
    ("parameters: {pipeline: [baseline, agent]}\nfixed: {request_cache: true}", "run_002: --pipeline agent"),
    ("parameters: {pipeline: [baseline, agent]}\nfixed: {cache: result.jsonl}", "run_002: --pipeline agent"),
    ("parameters: {pipeline: [agent, baseline]}\nfixed: {audit_max_tokens: 10}", "run_002: --audit-max-tokens"),
    (f"parameters: {{pipeline: [baseline, agent]}}\nfixed: {{k: {benchmark.MAX_RETRIEVAL_K + 1}}}",
     "run_002: --pipeline agent requires --k"),
])
def test_invalid_experiment_stops_before_any_launch(source, message, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(benchmark, "GENERATION_MODEL", "test-model")
    run = Mock()
    monkeypatch.setattr(benchmark_sweep.subprocess, "run", run)
    preset = tmp_path / "preset.yaml"
    preset.write_text(source, encoding="utf-8")
    out = tmp_path / "output"

    with pytest.raises(SystemExit) as exc:
        benchmark_sweep.main(["--config", str(preset), "--out", str(out)])

    assert exc.value.code == 2
    assert message in capsys.readouterr().err
    assert not out.exists()
    run.assert_not_called()


def test_sweep_records_failed_process_and_missing_artifact_then_continues(
    monkeypatch, tmp_path, mock_ollama, comparison_preset,
):
    mock_ollama(lambda request: httpx.Response(200, json={"model_info": {}}))
    out = tmp_path / "sweep"
    launched = []

    def run(command, *, stdout, stderr, check):
        assert command[:3] == [sys.executable, "-m", "scripts.benchmark"]
        assert stderr == subprocess.STDOUT and check is False
        args = benchmark.create_parser().parse_args(command[3:])
        run_dir = Path(args.out)
        launched.append(run_dir.name)
        assert args.max_tokens is args.limit is None and args.k == 5
        assert "--no-thinking" in command
        assert run_dir.is_dir()
        stdout.write(f"benchmark output for {run_dir.name}\n")
        if run_dir.name == "run_002":
            return subprocess.CompletedProcess(command, 3)
        config = benchmark.resolve_config(args)
        (run_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
        if run_dir.name != "run_003":
            metrics = dict.fromkeys(benchmark_sweep.METRIC_COLUMNS, 0.75)
            metrics.update(n=50, retrieval={"hit_at_1": 0.6, "hit_at_5": 0.8})
            (run_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(benchmark_sweep.subprocess, "run", run)
    argv = ["--config", str(comparison_preset), "--out", str(out)]
    assert benchmark_sweep.main(argv) == 1

    assert launched == ["run_001", "run_002", "run_003", "run_004"]
    assert (out / "sweep_config.yaml").read_bytes() == comparison_preset.read_bytes()
    with (out / "summary.csv").open(newline="", encoding="utf-8") as summary:
        rows = list(csv.DictReader(summary))
    assert [row["run"] for row in rows] == launched
    assert [row["status"] for row in rows] == ["success", "failed", "failed", "success"]
    assert [row["returncode"] for row in rows] == ["0", "3", "0", "0"]
    assert all(float(row["duration_seconds"]) >= 0 for row in rows)
    assert rows[0]["verdict_accuracy"] == "0.75" and rows[0]["hit_at_k"] == "0.8"
    assert rows[0]["audit_max_tokens"] == "" and rows[3]["audit_max_tokens"] == str(benchmark.AUDIT_MAX_TOKENS)
    assert rows[1]["model"] == "qwen3:4b" and rows[1]["macro_f1"] == ""
    assert "benchmark.log" in rows[1]["error"] and "metrics.json" in rows[2]["error"]
    metrics = (out / "run_004" / "metrics.json").read_text(encoding="utf-8")
    assert json.loads(rows[3]["metrics_json"]) == json.loads(metrics)
    for name in launched:
        assert (out / name / "benchmark.log").read_text(encoding="utf-8") == f"benchmark output for {name}\n"

    summary_contents = (out / "summary.csv").read_bytes()
    with pytest.raises(SystemExit) as exc:
        benchmark_sweep.main(argv)
    assert exc.value.code == 2
    assert len(launched) == 4
    assert (out / "summary.csv").read_bytes() == summary_contents


def test_fixed_only_preset_plans_one_run_using_benchmark_defaults(monkeypatch, tmp_path):
    monkeypatch.setattr(benchmark, "GENERATION_MODEL", "default-model")
    preset = tmp_path / "preset.yaml"
    preset.write_text("fixed: {limit: 2, request-cache: false}", encoding="utf-8")
    parameters, fixed = benchmark_sweep.load_experiment(preset.read_text(encoding="utf-8"))
    [(run_dir, flags, config)] = benchmark_sweep.plan_runs(parameters, fixed, tmp_path / "out", preset)

    assert run_dir.name == "run_001"
    assert flags == ["--limit=2", "--out", str(run_dir)]
    assert config["pipeline"] == "baseline"
    assert config["model"] == "default-model"
    assert config["k"] == benchmark.DEFAULT_RETRIEVAL_K
    assert config["request_cache"] is False


def test_missing_models_are_reported_before_launch(monkeypatch, tmp_path, capsys, mock_ollama, comparison_preset):
    checked = []

    def respond(request):
        assert request.url.path == "/api/show"
        assert request.url.host == "ollama.example"
        model = json.loads(request.content)["model"]
        checked.append(model)
        if model == benchmark.EMBEDDING_MODEL:
            return httpx.Response(200, json={"model_info": {}})
        return httpx.Response(404, json={"error": "model not found"})

    mock_ollama(respond)
    run = Mock()
    monkeypatch.setattr(benchmark_sweep.subprocess, "run", run)
    out = tmp_path / "output"

    with pytest.raises(SystemExit) as exc:
        benchmark_sweep.main(["--config", str(comparison_preset), "--out", str(out)])

    assert exc.value.code == 2
    assert checked == ["qwen3:4b", benchmark.EMBEDDING_MODEL, "qwen3.5:4b"]
    assert "Missing Ollama models on http://ollama.example:11434: qwen3:4b, qwen3.5:4b" in capsys.readouterr().err
    assert not out.exists()
    run.assert_not_called()


def test_pull_missing_downloads_each_model_once_before_launch(monkeypatch, tmp_path, mock_ollama):
    monkeypatch.setattr(benchmark, "EMBEDDING_MODEL", "embed:latest")
    installed = {"ready:latest"}
    pulled = []
    checked = []

    def respond(request):
        assert request.url.host == "ollama.example"
        data = json.loads(request.content)
        model = data["model"]
        tagged = model if ":" in model else f"{model}:latest"
        if request.url.path == "/api/show":
            checked.append(model)
            if tagged in installed:
                return httpx.Response(200, json={"model_info": {}})
            return httpx.Response(404, json={"error": "model not found"})
        assert request.url.path == "/api/pull" and data["stream"] is True
        pulled.append(model)
        installed.add(tagged)
        return httpx.Response(200, text='{"status":"pulling manifest"}\n{"status":"success"}\n')

    mock_ollama(respond)
    preset = tmp_path / "preset.yaml"
    preset.write_text("parameters: {model: [ready, new, 'new:latest', new], k: [1, 2]}", encoding="utf-8")

    def execute(run_dir, flags, config):
        assert pulled == ["embed:latest", "new"]
        assert checked == ["ready", "embed:latest", "new", "new:latest"]
        return {"run": run_dir.name, "status": "success"}

    run = Mock(side_effect=execute)
    monkeypatch.setattr(benchmark_sweep, "execute_run", run)
    out = tmp_path / "output"

    assert benchmark_sweep.main(["--config", str(preset), "--out", str(out), "--pull-missing"]) == 0
    assert run.call_count == 8


@pytest.mark.parametrize(("failure", "message"), [
    ("transport", "offline"),
    ("response", "model unavailable"),
    ("incomplete", "ended without success"),
])
def test_pull_failure_stops_before_launch(failure, message, monkeypatch, tmp_path, capsys, mock_ollama):
    monkeypatch.setattr(benchmark, "GENERATION_MODEL", "default-model")
    preset = tmp_path / "preset.yaml"
    preset.write_text("fixed: {k: 1}", encoding="utf-8")

    def respond(request):
        assert json.loads(request.content)["model"] == "default-model"
        if request.url.path == "/api/show":
            return httpx.Response(404, json={"error": "model not found"})
        assert request.url.path == "/api/pull"
        if failure == "transport":
            raise httpx.ReadTimeout("offline")
        if failure == "response":
            return httpx.Response(200, text='{"error":"model unavailable"}\n')
        return httpx.Response(200, text='{"status":"pulling manifest"}\n')

    mock_ollama(respond)
    run = Mock()
    monkeypatch.setattr(benchmark_sweep.subprocess, "run", run)
    out = tmp_path / "output"

    with pytest.raises(SystemExit) as exc:
        benchmark_sweep.main(["--config", str(preset), "--out", str(out), "--pull-missing"])

    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert "'default-model' on Ollama at http://ollama.example:11434" in error
    assert message in error
    assert not out.exists()
    run.assert_not_called()


def test_model_check_error_is_not_treated_as_missing(monkeypatch, tmp_path, capsys, mock_ollama, comparison_preset):
    def respond(request):
        assert request.url.path == "/api/show"
        return httpx.Response(503, json={"error": "service unavailable"})

    mock_ollama(respond)
    run = Mock()
    monkeypatch.setattr(benchmark_sweep.subprocess, "run", run)
    out = tmp_path / "output"

    with pytest.raises(SystemExit) as exc:
        benchmark_sweep.main(["--config", str(comparison_preset), "--out", str(out), "--pull-missing"])

    assert exc.value.code == 2
    assert "Could not check model 'qwen3:4b' on Ollama at http://ollama.example:11434: service unavailable" in capsys.readouterr().err
    assert not out.exists()
    run.assert_not_called()
