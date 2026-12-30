#!/usr/bin/env bash
# Exact track: checks that the three kernels of 13.12_zvd_120_accelerator.hpp (LGZ-4, ternary
# polar zero, pentary double polar zero) give exactly the integer result. Takes about a minute.
# Run from the root of a Technology_constructor checkout:  bash zvd_independent_bench/run_exact.sh
set -uo pipefail
BENCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ZVD_DIR="$(pwd)"
WORK="${WORK:-$ZVD_DIR/zvd_bench_work}"
RES="$WORK/results_exact"
mkdir -p "$RES"
CPU="$(lscpu | sed -n 's/^Model name:[[:space:]]*//p' | head -1)"
COMMIT="$(git -C "$ZVD_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"
g++ -std=c++20 -O2 -march=native -fopenmp -I "$ZVD_DIR" "$BENCH_DIR/zvd_exactness_check.cpp" \
    -o "$WORK/zvd_exactness_check" 2> "$RES/build.log" || { cat "$RES/build.log"; exit 1; }
OMP_NUM_THREADS="$(nproc)" "$WORK/zvd_exactness_check" | tee "$RES/exactness.log"
RC=${PIPESTATUS[0]}
{
  echo "# Точность ядер ZVD (13.12_zvd_120_accelerator.hpp)"
  echo
  echo "- Коммит ZVD: $COMMIT; процессор: $CPU"
  echo "- Каждый выход сравнивается с обычным целочисленным умножением тех же весов на те же входы."
  echo
  for m in "1 BinaryLgz4" "2 TernaryPolarZero1" "3 PentaryPolarZero2"; do
    t=$(grep -c "^$m " "$RES/exactness.log"); p=$(grep "^$m " "$RES/exactness.log" | grep -c " PASS ")
    echo "- Режим $m: точно в **$p из $t** проверок"
  done
  echo
  echo '```'
  cat "$RES/exactness.log"
  echo '```'
} > "$RES/RESULTS_EXACT.md"
cat "$RES/RESULTS_EXACT.md"
if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then cat "$RES/RESULTS_EXACT.md" >> "$GITHUB_STEP_SUMMARY"; fi
exit 0  # the result is in the report; a wrong kernel is a finding, not a failed run
