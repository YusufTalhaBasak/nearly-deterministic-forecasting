#!/usr/bin/env bash
# All reports, tables and figures of the paper from the stored forecasts (CPU, a few minutes).
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=src:scripts
mkdir -p paper/tables paper/figs
run() { echo "== $*"; python "$@" > /dev/null; }

for r in confirm confirm2; do
    run scripts/foundation_confirm.py --report --out "experiments/foundation/$r.npz"
    mv "experiments/foundation/$r.json" results/
done
run scripts/foundation_report.py
run scripts/speech_context_only.py report
run scripts/foundation_more.py --contexts experiments/foundation_more/contexts.npz
run scripts/paper_numbers.py --windows experiments/real_windows/real_windows.npz
run scripts/scaling_report.py
run scripts/physical_report.py
run scripts/resolution_gate.py
run scripts/gate_test.py
run scripts/bayes_report.py --bayes2 results/bayes_check_seed99.npz
run scripts/feedback_report.py
run scripts/paper_tables.py
run scripts/paper_figures.py
python scripts/check_paper_numbers.py paper/main.tex
