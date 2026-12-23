#!/bin/bash
# The gate, one step at a time, each step's output in OUT/: pyflakes, the serial suite (TMPDIR unset, the
# environment checked at module boundaries, the order seeded from the commit), the parallel suite, the
# comparison of the two runs' outcomes test by test, and the full mutation run.
#
#   bash tests/run_gate.sh OUT TMPDIR_FOR_THE_PARALLEL_AND_MUTATION_RUNS [PYFLAKES_PYTHON]
#
# Each step's verdict is in its file; this script's exit is the first step that failed, or 0.
set -u
out=$1 tmp=$2 lint=${3:-python3}
[ -d "$out" ] && [ -d "$tmp" ] || { echo "usage: bash tests/run_gate.sh OUT TMPDIR [PYFLAKES_PYTHON]" >&2; exit 2; }
cd "$(dirname "$0")/.."
sha=$(git rev-parse HEAD)
step() {  # step NAME CMD...: the command's output in OUT/NAME.txt, between the commit and the times
  local f=$out/$1.txt rc; shift
  { date -Iseconds; echo "$sha"; } > "$f"
  "$@" >> "$f" 2>&1; rc=$?
  { echo "exit=$rc"; date -Iseconds; } >> "$f"
  return $rc
}
step pyflakes "$lint" -m pyflakes analysis bench tests || exit 1
step serial env -u TMPDIR PYTHONDONTWRITEBYTECODE=1 QWEN4_ENV_CHECK=1 QWEN4_TEST_ORDER=commit \
  QWEN4_TEST_RESULTS="$out/serial.json" python3 -m unittest discover -q -s tests -t . || exit 2
step parallel env TMPDIR="$tmp" PYTHONDONTWRITEBYTECODE=1 QWEN4_TEST_RESULTS="$out/parallel.json" \
  python3 tests/run_parallel.py || exit 3
step compare python3 tests/compare_gates.py "$out/serial.json" "$out/parallel.json" || exit 4
step mutate env TMPDIR="$tmp" PYTHONDONTWRITEBYTECODE=1 python3 tests/mutate.py || exit 5
exit 0
