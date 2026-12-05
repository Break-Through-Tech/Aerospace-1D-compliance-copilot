import os
from collections import ChainMap
from pathlib import Path
from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parent.parent

_settings = ChainMap(os.environ, dotenv_values(PROJECT_ROOT / ".env"))

DATA_PATH = PROJECT_ROOT / "data" / "npr-7150-2d-requirements_fixed.csv"
BENCHMARK_PATH = PROJECT_ROOT / "data" / "npr7150_ground_truth_benchmark.csv"
VECTOR_STORE_PATH = PROJECT_ROOT / _settings["VECTOR_STORE_PATH"]

OLLAMA_HOST = _settings["OLLAMA_HOST"]
GENERATION_MODEL = _settings.get("GENERATION_MODEL")
EMBEDDING_MODEL = _settings["EMBEDDING_MODEL"]
COLLECTION_NAME = _settings["COLLECTION_NAME"]
