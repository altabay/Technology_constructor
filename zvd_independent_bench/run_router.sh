#!/usr/bin/env bash
# =============================================================================
# Router track: checks Vladimir's "cognitive theatre" duel (13.12_zvd_cognitive_duel.cpp).
#
#   1. rebuilds the duel's prompt bank (cognitive_prompts_1024.bin) with the same code and sources
#   2. replays the duel's planner with the unchanged theatre header: step budget per request,
#      the steps actually run per 64-agent chunk, and the "captain window" (half of the rows)
#   3. robustness: the same prompts with one trailing space, and without the dataset hint gl_inv
#   4. a real language model answers every request with 128 steps (the Microsoft side of the duel)
#      and with ZVD's budgets; answers are scored against GSM8K / BoolQ ground truth
#
# Run from the root of a Technology_constructor checkout:
#   bash zvd_independent_bench/run_router.sh
#
# Settings: THREADS (default: all cores), LLAMA_TAG (default b13586), WORK (default ./zvd_bench_work),
#           ROUTER_REQUESTS (default 128, as in the duel of 30 Dec), ROUTER_LIMIT (evaluate only first N; 0 = all)
# =============================================================================
set -euo pipefail

BENCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ZVD_DIR="$(pwd)"
THREADS="${THREADS:-$(nproc)}"
LLAMA_TAG="${LLAMA_TAG:-b13586}"
WORK="${WORK:-$ZVD_DIR/zvd_bench_work}"
ROUTER_REQUESTS="${ROUTER_REQUESTS:-128}"
ROUTER_LIMIT="${ROUTER_LIMIT:-0}"
MODEL_REPO="Qwen/Qwen2.5-1.5B-Instruct-GGUF"
MODEL_FILE="qwen2.5-1.5b-instruct-q8_0.gguf"
RES="$WORK/results_router"
LLAMA="$WORK/llama.cpp"
mkdir -p "$RES" "$WORK/models"
log() { printf '\n=== %s | %s\n' "$(date +%H:%M:%S)" "$*"; }

if [ ! -f "$ZVD_DIR/13.12_zvd_cognitive_theatre_v33.hpp" ]; then
  echo "Run this script from the root of the Technology_constructor repository." >&2
  exit 1
fi
{
  echo "track=router"
  echo "zvd_commit=$(git -C "$ZVD_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"
  echo "threads=$THREADS"
  echo "model=$MODEL_REPO/$MODEL_FILE"
  echo "requests=$ROUTER_REQUESTS"
  echo "cpu=$(lscpu | sed -n 's/^Model name:[[:space:]]*//p' | head -1)"
  echo "date=$(date -u +%Y-%m-%dT%H:%MZ)"
} > "$RES/env.txt"
cat "$RES/env.txt"

log "1/5 Prompt bank, built exactly like zvd-cognitive-duel.yml"
python3 -c "import numpy, huggingface_hub" 2>/dev/null || \
  python3 -m pip install -q --disable-pip-version-check numpy huggingface_hub
python3 "$BENCH_DIR/router_prompts.py" --out-dir "$RES"

log "2/5 Replay the duel's planner with the unchanged theatre header"
g++ -std=c++20 -O2 -march=native -I "$ZVD_DIR" "$BENCH_DIR/zvd_router_budgets.cpp" \
    -o "$WORK/zvd_router_budgets" 2> "$RES/router_build.log"
for v in as_is space no_hint; do
  "$WORK/zvd_router_budgets" "$RES/cognitive_prompts_1024.bin" "$ROUTER_REQUESTS" 64 "$v" > "$RES/budgets_$v.tsv"
done

log "3/5 llama.cpp $LLAMA_TAG (llama-completion) and $MODEL_FILE"
if [ ! -x "$LLAMA/build/bin/llama-completion" ]; then
  [ -d "$LLAMA/.git" ] || git clone --depth 1 --branch "$LLAMA_TAG" https://github.com/ggml-org/llama.cpp "$LLAMA"
  cmake -S "$LLAMA" -B "$LLAMA/build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF \
        -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=OFF > "$RES/cmake.log" 2>&1
  cmake --build "$LLAMA/build" -j"$(nproc)" --target llama-completion > "$RES/build.log" 2>&1
fi
python3 - "$WORK/models" "$MODEL_REPO" "$MODEL_FILE" <<'EOF'
import sys
from huggingface_hub import hf_hub_download
hf_hub_download(sys.argv[2], sys.argv[3], local_dir=sys.argv[1])
EOF

log "4/5 Answers with 128 steps (Microsoft side) and with ZVD's budgets"
python3 "$BENCH_DIR/router_eval.py" --prompts "$RES/router_prompts.json" --budgets "$RES/budgets_as_is.tsv" \
    --completion "$LLAMA/build/bin/llama-completion" --model "$WORK/models/$MODEL_FILE" \
    --threads "$THREADS" --limit "$ROUTER_LIMIT" --out "$RES/answers.jsonl"

log "5/5 Summary"
python3 "$BENCH_DIR/summarize_router.py" --results "$RES" --out "$RES/RESULTS_ROUTER.md"
cat "$RES/RESULTS_ROUTER.md"
if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then cat "$RES/RESULTS_ROUTER.md" >> "$GITHUB_STEP_SUMMARY"; fi
