#!/usr/bin/env bash
# Run the full decision-model router suite for one provider (resumable: cached answers are skipped).
# Usage: bash scripts/run_decision_suite.sh openai|gemini
set -euo pipefail
PROVIDER="${1:?provider: openai or gemini}"
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/Scripts/python.exe}"
run() { "$PY" -m scripts.decision_benchmark --provider "$PROVIDER" "$@"; }

# Main runs on all 3,722 labelled HotpotQA queries (thresholds are tuned on the train part later)
for cond in query diagnostics fewshot evidence; do
  run --condition "$cond" --dataset hotpot5k
done

# Cross-dataset generalisation (Table IV sets, n=200 each)
for ds in cross_hotpotqa cross_2wikimultihopqa cross_musique; do
  for cond in query evidence; do
    run --condition "$cond" --dataset "$ds"
  done
done

# Stability: two repeat runs of the query condition on 200 validation queries
for r in 1 2; do
  run --condition query --dataset hotpot5k --split val --limit 200 --run "$r"
done

# Latency: 300 sequential requests per condition (no concurrency)
for cond in query evidence; do
  run --condition "$cond" --dataset hotpot5k --split val --limit 300 --run 100 --sequential
done
echo "SUITE DONE ($PROVIDER)"
