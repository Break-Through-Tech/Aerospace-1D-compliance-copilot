import os
from collections import ChainMap
from math import isfinite
from pathlib import Path

from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parent.parent

_settings = ChainMap(os.environ, dotenv_values(PROJECT_ROOT / ".env"))


def _positive_int_setting(name: str, default: int) -> int:
    message = f"{name} must be a positive integer"
    try:
        value = int(_settings.get(name, default))
    except (TypeError, ValueError):
        raise ValueError(message) from None
    if value < 1:
        raise ValueError(message)
    return value


def _nonnegative_float_setting(name: str, default: float) -> float:
    message = f"{name} must be a finite nonnegative number"
    try:
        value = float(_settings.get(name, default))
    except (TypeError, ValueError):
        raise ValueError(message) from None
    if not isfinite(value) or value < 0:
        raise ValueError(message)
    return value


DATA_PATH = PROJECT_ROOT / "data" / "npr-7150-2d-requirements_fixed.csv"
BENCHMARK_PATH = PROJECT_ROOT / "data" / "npr7150_ground_truth_benchmark.csv"
VECTOR_STORE_PATH = PROJECT_ROOT / _settings["VECTOR_STORE_PATH"]

OLLAMA_HOST = _settings["OLLAMA_HOST"]
GENERATION_MODEL = _settings.get("GENERATION_MODEL")
EMBEDDING_MODEL = _settings["EMBEDDING_MODEL"]
COLLECTION_NAME = _settings["COLLECTION_NAME"]
AGENT_MAX_TOKENS = _positive_int_setting("AGENT_MAX_TOKENS", 2048)
AUDIT_MAX_TOKENS = _positive_int_setting("AUDIT_MAX_TOKENS", 600)
DEFAULT_RETRIEVAL_K = 5
MAX_RETRIEVAL_K = _positive_int_setting("MAX_RETRIEVAL_K", 10)
DEFAULT_AGENT_K = min(DEFAULT_RETRIEVAL_K, MAX_RETRIEVAL_K)
GENERATION_TEMPERATURE = _nonnegative_float_setting("GENERATION_TEMPERATURE", 0)
