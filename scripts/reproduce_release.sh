#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH=src:scripts
: "${PYTHON:=python}"
checkdir="$(mktemp -d)"
trap 'rm -rf "$checkdir"' EXIT HUP INT TERM
check() {
    expected="$1"
    shift
    "$PYTHON" "$@" --output "$checkdir/rebuilt.json" > /dev/null
    cmp "$expected" "$checkdir/rebuilt.json"
}
check mutation-analysis.json analyze_mutation_review.py --normalized mutation-normalized.json
check mutation-refit.json refit_mutation_review.py --normalized mutation-normalized.json
check cutoff-sensitivity.json analyze_cutoff_sensitivity.py --normalized mutation-normalized.json
check heldout-rescores-analysis.json analyze_heldout_rescores.py --normalized heldout-rescores.json
check ordinary-agent-comparison.json compare_ordinary_agents.py --claude ordinary-submissions.json --nemotron nemotron-submissions.json --mutation mutation-analysis.json
check sample-size.json analyze_sample_size.py --normalized mutation-normalized.json --mutation mutation-analysis.json --claude ordinary-submissions.json --nemotron nemotron-submissions.json
check final-followups-analysis.json analyze_final_followups.py --normalized final-followups-normalized.json
"$PYTHON" verify_results.py
"$PYTHON" scripts/regenerate_mutation_controls.py
"$PYTHON" scripts/regenerate_followup_controls.py
"$PYTHON" -m unittest discover -s tests
cp -R latex "$checkdir/latex"
"$PYTHON" scripts/build_heldout_latex.py
"$PYTHON" scripts/build_mutation_latex.py
diff -rq -x __pycache__ -x build "$checkdir/latex" latex
echo "All offline results and all regenerated LaTeX inputs match."
