"""Convert a benchmark sweep summary into the frontend's bundled run data."""

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "results" / "runs" / "model-comparison-20261205" / "summary.csv"
TARGET = ROOT / "frontend" / "public" / "data" / "evaluation_runs.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", nargs="?", type=Path, default=SOURCE)
    args = parser.parse_args()
    runs = []
    with args.summary.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["status"] != "success":
                continue
            metrics = json.loads(row["metrics_json"])
            runs.append({
                "run": row["run"],
                "model": row["model"],
                "pipeline": row["pipeline"],
                "duration_seconds": round(float(row["duration_seconds"]), 1),
                "n": metrics["n"],
                "k": metrics["k"],
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "schema_valid_rate": metrics["schema_valid_rate"],
                "citation_groundedness": metrics["citation_groundedness_all_records"],
                "cited_gold_clause_rate": metrics["cited_gold_clause_rate"],
                "hit_at_1": metrics["retrieval"]["hit_at_1"],
                "hit_at_5": metrics["retrieval"]["hit_at_5"],
                "per_class": metrics["per_class"],
                "gap_detection": metrics["gap_detection"],
                "noncompliance": metrics["noncompliance_detection_gap_or_partial"],
                "confusion_matrix": metrics["confusion_matrix"],
            })
    if not runs:
        parser.error(f"{args.summary} contains no successful benchmark runs")
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(json.dumps({"runs": runs}, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(runs)} runs to {TARGET}")


if __name__ == "__main__":
    main()
