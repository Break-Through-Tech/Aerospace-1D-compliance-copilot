"""Run every combination in a YAML experiment using the benchmark CLI."""

import argparse
import csv
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import yaml
from httpx import RequestError
from ollama import Client, ResponseError

from scripts import benchmark
from src.reporting import validate_output_directory


PARAMETER_TYPES = {
    "model": str,
    "pipeline": str,
    "thinking": bool,
    "max_tokens": int,
    "audit_max_tokens": int,
    "limit": int,
    "k": int,
    "cache": str,
    "request_cache": bool,
}
METRIC_COLUMNS = (
    "n", "verdict_accuracy", "macro_f1", "schema_valid_rate", "citation_groundedness",
    "citation_groundedness_n", "citation_groundedness_all_records", "cited_gold_clause_rate",
)


class ExperimentLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep=deep)
        if len(mapping) != len(node.value):
            raise ValueError(f"Duplicate YAML key in mapping on line {node.start_mark.line + 1}")
        return mapping


def load_experiment(source):
    data = yaml.load(source, Loader=ExperimentLoader)
    if not isinstance(data, dict) or data.keys() - {"parameters", "fixed"}:
        raise ValueError("Experiment must be a mapping with only 'parameters' and/or 'fixed'")

    sections = {}
    seen = set()
    for section in ("parameters", "fixed"):
        entries = data.get(section, {})
        if not isinstance(entries, dict):
            raise ValueError(f"'{section}' must be a mapping")
        normalized = sections[section] = {}
        for key, entry in entries.items():
            name = key.replace("-", "_") if isinstance(key, str) else key
            if name not in PARAMETER_TYPES:
                raise ValueError(f"Unknown benchmark parameter: {key!r}")
            if name in seen:
                raise ValueError(f"Set {name!r} only once across 'parameters' and 'fixed'")
            seen.add(name)
            if section == "parameters":
                if not isinstance(entry, list) or not entry:
                    raise ValueError(f"Variable parameter {name!r} must be a nonempty list")
                values = entry
            else:
                values = [entry]
            expected = PARAMETER_TYPES[name]
            for value in values:
                if type(value) is not expected or (expected is str and not value.strip()):
                    raise ValueError(f"{name!r} requires {expected.__name__} values, got {value!r}")
            normalized[name] = entry
    return sections["parameters"], sections["fixed"]


def benchmark_flags(settings):
    flags = []
    for name, value in settings.items():
        flag = name.replace("_", "-")
        if name == "thinking":
            flags.append("--thinking" if value else "--no-thinking")
        elif name == "request_cache":
            if value:
                flags.append("--request-cache")
        else:
            flags.append(f"--{flag}={value}")
    return flags


def plan_runs(parameters, fixed, out, source_path):
    parser = benchmark.create_parser(exit_on_error=False)
    runs = []
    for index, values in enumerate(product(*parameters.values()), 1):
        run_dir = out / f"run_{index:03d}"
        settings = {**fixed, **dict(zip(parameters, values))}
        flags = [*benchmark_flags(settings), "--out", str(run_dir)]
        try:
            args = parser.parse_args(flags)
            config = benchmark.resolve_config(args)
            if args.cache is not None:
                cache = Path(args.cache).resolve()
                if cache == source_path or cache == out or out in cache.parents:
                    raise ValueError("--cache must be separate from the preset and sweep output directory")
        except (argparse.ArgumentError, ValueError, OSError) as exc:
            raise ValueError(f"{run_dir.name}: {exc}") from exc
        runs.append((run_dir, flags, config))
    return runs


def ensure_models_available(runs, *, pull_missing):
    models = dict.fromkeys(config[key] for _, _, config in runs for key in ("model", "embedding_model"))
    host = benchmark.OLLAMA_HOST
    missing = []
    with Client(host=host, timeout=60) as ollama:
        for model in models:
            try:
                ollama.show(model)
                continue
            except (ConnectionError, RequestError, ResponseError, ValueError) as exc:
                if not isinstance(exc, ResponseError) or exc.status_code != 404:
                    raise ValueError(f"Could not check model {model!r} on Ollama at {host}: {exc}") from exc

            if pull_missing:
                # Check each name after prior pulls so aliases can resolve on the server.
                print(f"Pulling Ollama model {model!r} on {host}", flush=True)
                try:
                    completed = any(progress.status == "success" for progress in ollama.pull(model, stream=True))
                except (ConnectionError, RequestError, ResponseError, ValueError) as exc:
                    raise ValueError(f"Could not pull model {model!r} on Ollama at {host}: {exc}") from exc
                if not completed:
                    raise ValueError(f"Pull for model {model!r} on Ollama at {host} ended without success")
            else:
                missing.append(model)

    if missing:
        names = ", ".join(missing)
        raise ValueError(f"Missing Ollama models on {host}: {names}. Rerun with --pull-missing to download them.")


def read_artifact(run_dir, name):
    path = run_dir / name
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data


def execute_run(run_dir, flags, config):
    row = {**config, "run": run_dir.name, "status": "failed"}
    start = perf_counter()
    try:
        run_dir.mkdir()
        with (run_dir / "benchmark.log").open("x", encoding="utf-8") as log:
            result = subprocess.run(
                [sys.executable, "-m", "scripts.benchmark", *flags],
                stdout=log, stderr=subprocess.STDOUT, check=False,
            )
        row["returncode"] = result.returncode
        row["duration_seconds"] = round(perf_counter() - start, 6)
        if result.returncode:
            row["error"] = f"Benchmark exited with code {result.returncode}. See {run_dir.name}/benchmark.log."
            return row
        saved_config = read_artifact(run_dir, "config.json")
        row.update({name: saved_config[name] for name in config})
        metrics = read_artifact(run_dir, "metrics.json")
        retrieval = metrics["retrieval"]
        row.update(
            {name: metrics[name] for name in METRIC_COLUMNS},
            hit_at_1=retrieval["hit_at_1"],
            hit_at_k=retrieval[f"hit_at_{row['k']}"],
            metrics_json=json.dumps(metrics, ensure_ascii=False),
            status="success",
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        row.setdefault("duration_seconds", round(perf_counter() - start, 6))
        row["error"] = str(exc)
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="YAML experiment preset")
    parser.add_argument("--out", required=True, type=Path, help="New directory for sweep results")
    parser.add_argument("--dry-run", action="store_true", help="Preview resolved runs without writing files")
    parser.add_argument(
        "--pull-missing", action="store_true", help="Download missing models on the configured Ollama server",
    )
    args = parser.parse_args(argv)

    try:
        source_path = args.config.resolve()
        source = source_path.read_bytes()
        parameters, fixed = load_experiment(source.decode("utf-8"))
        out = validate_output_directory(args.out, input_paths=[source_path])
        if out.exists() or args.out.is_symlink():
            raise ValueError(f"Choose a new sweep output directory: {out}")
        runs = plan_runs(parameters, fixed, out, source_path)
        if args.dry_run:
            for run_dir, _, config in runs:
                print(f"{benchmark.display_path(run_dir)}: {json.dumps(config, ensure_ascii=False)}")
            return 0

        ensure_models_available(runs, pull_missing=args.pull_missing)
        out.mkdir(parents=True)
        with (out / "sweep_config.yaml").open("xb") as snapshot:
            snapshot.write(source)
        config_columns = dict.fromkeys(name for _, _, config in runs for name in config)
        columns = [
            "run", "status", "returncode", "duration_seconds", "error", *config_columns,
            *METRIC_COLUMNS, "hit_at_1", "hit_at_k", "metrics_json",
        ]
        failures = 0
        with (out / "summary.csv").open("x", encoding="utf-8", newline="") as summary:
            writer = csv.DictWriter(summary, fieldnames=columns)
            writer.writeheader()
            summary.flush()
            for run_dir, flags, config in runs:
                print(f"{run_dir.name}: {config['pipeline']} / {config['model']}", flush=True)
                row = execute_run(run_dir, flags, config)
                writer.writerow(row)
                summary.flush()
                if row["status"] == "failed":
                    failures += 1
                    print(f"{run_dir.name}: {row['error']}", file=sys.stderr, flush=True)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))

    summary_path = benchmark.display_path(out / "summary.csv")
    print(f"{len(runs) - failures}/{len(runs)} benchmark runs succeeded. Summary: {summary_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
