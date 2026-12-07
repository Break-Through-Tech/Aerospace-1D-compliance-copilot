"""Analyze saved model-comparison runs without calling Ollama or loading Chroma."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.error_analysis import analyze_saved_runs, write_analysis


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default="results/runs/model-comparison-20261205")
    parser.add_argument("--benchmark", default="data/npr7150_ground_truth_benchmark.csv")
    parser.add_argument("--clauses", default="data/npr-7150-2d-requirements_fixed.csv")
    parser.add_argument("--notes", help="Optional source-hash-bound qualitative review notes JSON")
    parser.add_argument("--out", required=True, help="New output directory; existing files are never overwritten")
    args = parser.parse_args(argv)
    try:
        cases, comparison, summary = analyze_saved_runs(args.runs, args.benchmark, args.clauses, args.notes)
        write_analysis(args.out, cases, comparison, summary)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Analyzed {len(cases)} records across {len(summary['runs'])} runs; "
          f"{sum(bool(c['flags']) for c in cases)} cases flagged for review. Outputs: {args.out}")
    return cases, comparison, summary


if __name__ == "__main__":
    main()
