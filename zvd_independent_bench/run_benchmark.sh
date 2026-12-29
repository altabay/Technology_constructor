#!/usr/bin/env bash
# =============================================================================
# Independent ZVD-120D benchmark: quality, size and speed vs. llama.cpp formats.
#
# Run from the root of a Technology_constructor checkout:
#   bash zvd_independent_bench/run_benchmark.sh
#
# Settings (environment variables):
#   MODEL          Hugging Face model id          (default Qwen/Qwen2.5-1.5B)
#   PPL_CHUNKS     WikiText-2 chunks of 512 tokens for perplexity (default 40)
#   IMATRIX_CHUNKS chunks for the importance matrix used by Q2_K/IQ2_XXS (default 20)
#   THREADS        threads for the multi-thread runs (default: all cores)
#   LLAMA_TAG      llama.cpp release tag          (default b13586)
#   WORK           working directory              (default ./zvd_bench_work)
#   SKIP_ZVD_MODES space-separated modes to skip
#                  (int8_control blk64_max blk64_p995 tau60 row_mse twostage lloyd_s1)
#   DOWN_ONLY_MODES modes also run on ffn_down only, as in Vladimir's Qwen duel (default: blk64_max twostage)
# =============================================================================
set -euo pipefail

BENCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ZVD_DIR="$(pwd)"
MODEL="${MODEL:-Qwen/Qwen2.5-1.5B}"
PPL_CHUNKS="${PPL_CHUNKS:-40}"
IMATRIX_CHUNKS="${IMATRIX_CHUNKS:-20}"
THREADS="${THREADS:-$(nproc)}"
LLAMA_TAG="${LLAMA_TAG:-b13586}"
WORK="${WORK:-$ZVD_DIR/zvd_bench_work}"
SKIP_ZVD_MODES="${SKIP_ZVD_MODES:-}"
ZVD_MODES="int8_control blk64_max blk64_p995 tau60 row_mse twostage lloyd_s1"
DOWN_ONLY_MODES="${DOWN_ONLY_MODES-blk64_max twostage}"

mkdir -p "$WORK/models" "$WORK/results"
RES="$WORK/results"
LLAMA="$WORK/llama.cpp"
BIN="$LLAMA/build/bin"
MNAME="$(basename "$MODEL")"
F16="$WORK/models/$MNAME-F16.gguf"

log() { printf '\n=== %s | %s\n' "$(date +%H:%M:%S)" "$*"; }

if [ ! -f "$ZVD_DIR/13.12_zvd_120_accelerator.hpp" ]; then
  echo "Run this script from the root of the Technology_constructor repository." >&2
  exit 1
fi

{
  echo "model=$MODEL"
  echo "llama_tag=$LLAMA_TAG"
  echo "zvd_commit=$(git -C "$ZVD_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"
  echo "threads=$THREADS"
  echo "ppl_chunks=$PPL_CHUNKS"
  echo "cpu=$(lscpu | sed -n 's/^Model name:[[:space:]]*//p' | head -1)"
  echo "date=$(date -u +%Y-%m-%dT%H:%MZ)"
} > "$RES/env.txt"
cat "$RES/env.txt"

# ---------------------------------------------------------------------------
log "1/8 llama.cpp $LLAMA_TAG"
if [ ! -x "$BIN/llama-perplexity" ]; then
  [ -d "$LLAMA" ] || git clone --depth 1 --branch "$LLAMA_TAG" https://github.com/ggml-org/llama.cpp.git "$LLAMA"
  cmake -S "$LLAMA" -B "$LLAMA/build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
        -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DBUILD_SHARED_LIBS=OFF > "$RES/cmake.log"
  cmake --build "$LLAMA/build" -j"$(nproc)" \
        --target llama-perplexity llama-bench llama-quantize llama-imatrix > "$RES/build.log"
fi

# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
log "2/8 Download $MODEL and convert to F16 GGUF"
if [ ! -f "$F16" ]; then
  python3 -m pip install -q --disable-pip-version-check \
    -r "$LLAMA/requirements/requirements-convert_hf_to_gguf.txt" huggingface_hub
  python3 - "$MODEL" "$WORK/hf" <<'EOF'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], local_dir=sys.argv[2],
                  allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "tokenizer*"])
EOF
  python3 "$LLAMA/convert_hf_to_gguf.py" "$WORK/hf" --outtype f16 --outfile "$F16" > "$RES/convert.log" 2>&1
  rm -rf "$WORK/hf"
fi

# ---------------------------------------------------------------------------
python3 -c "import numpy" 2>/dev/null || python3 -m pip install -q --disable-pip-version-check numpy

# ---------------------------------------------------------------------------
log "3/8 WikiText-2"
if [ ! -f "$WORK/wikitext-2-raw/wiki.test.raw" ]; then
  curl -sSL -o "$WORK/wikitext-2-raw-v1.zip" \
    https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip
  (cd "$WORK" && unzip -oq wikitext-2-raw-v1.zip)
fi
TEST="$WORK/wikitext-2-raw/wiki.test.raw"
TRAIN="$WORK/wikitext-2-raw/wiki.train.raw"

# ---------------------------------------------------------------------------
log "4/8 llama.cpp formats (Q8_0, Q4_K_M, Q2_K, IQ2_XXS)"
IMAT="$WORK/models/imatrix.gguf"
[ -f "$IMAT" ] || "$BIN/llama-imatrix" -m "$F16" -f "$TRAIN" --chunks "$IMATRIX_CHUNKS" -c 512 \
                     -t "$THREADS" -o "$IMAT" > "$RES/imatrix.log" 2>&1
q() {  # q TYPE [imatrix]
  local out="$WORK/models/$MNAME-$1.gguf"
  [ -f "$out" ] && return 0
  if [ "${2:-}" = imatrix ]; then
    "$BIN/llama-quantize" --imatrix "$IMAT" "$F16" "$out" "$1" "$THREADS" > "$RES/quantize_$1.log" 2>&1
  else
    "$BIN/llama-quantize" "$F16" "$out" "$1" "$THREADS" > "$RES/quantize_$1.log" 2>&1
  fi
}
q Q8_0; q Q4_K_M; q Q2_K imatrix; q IQ2_XXS imatrix

# ---------------------------------------------------------------------------
log "5/8 Perplexity (WikiText-2, ctx 512, $PPL_CHUNKS chunks)"
: > "$RES/perplexity.tsv"
ppl() {  # ppl NAME FILE
  local logf="$RES/ppl_$1.log"
  "$BIN/llama-perplexity" -m "$2" -f "$TEST" -c 512 -b 512 --chunks "$PPL_CHUNKS" -t "$THREADS" > "$logf" 2>&1
  local line; line="$(grep -o 'Final estimate: PPL = [0-9.]* +/- [0-9.]*' "$logf" | tail -1)"
  [ -n "$line" ] || { echo "perplexity failed for $1, see $logf" >&2; exit 1; }
  printf '%s\t%s\t%s\t%s\n' "$1" "$(echo "$line" | awk '{print $5}')" "$(echo "$line" | awk '{print $7}')" "$2" \
    | tee -a "$RES/perplexity.tsv"
}
ppl F16 "$F16"
for t in Q8_0 Q4_K_M Q2_K IQ2_XXS; do ppl "$t" "$WORK/models/$MNAME-$t.gguf"; done

for mode in $ZVD_MODES; do
  case " $SKIP_ZVD_MODES " in *" $mode "*) continue ;; esac
  zf="$WORK/models/$MNAME-ZVD-$mode.gguf"
  python3 "$BENCH_DIR/zvd_fakequant_gguf.py" --llama-dir "$LLAMA" --src "$F16" --dst "$zf" \
          --mode "$mode" --stats "$RES/zvd_stats_$mode.json"
  ppl "ZVD_$mode" "$zf"
  rm -f "$zf"   # F16-sized file, delete to save disk
done

# Vladimir's Qwen duel (13.12_zvd_qwen25_honest_duel.cpp) quantizes only ffn_down.
for mode in $DOWN_ONLY_MODES; do
  zf="$WORK/models/$MNAME-ZVD-$mode-down.gguf"
  python3 "$BENCH_DIR/zvd_fakequant_gguf.py" --llama-dir "$LLAMA" --src "$F16" --dst "$zf" \
          --mode "$mode" --only 'ffn_down' --stats "$RES/zvd_stats_${mode}_down.json"
  ppl "ZVD_${mode}_down" "$zf"
  rm -f "$zf"
done

# ---------------------------------------------------------------------------
log "6/8 llama-bench (end-to-end llama.cpp speed)"
LB_ARGS=()
for t in F16 Q8_0 Q4_K_M Q2_K IQ2_XXS; do
  f="$F16"; [ "$t" = F16 ] || f="$WORK/models/$MNAME-$t.gguf"
  LB_ARGS+=(-m "$f")
done
"$BIN/llama-bench" "${LB_ARGS[@]}" -p 512 -n 128 -t "$THREADS" -r 3 -o json > "$RES/llama_bench.json" 2> "$RES/llama_bench.log"

# ---------------------------------------------------------------------------
log "7/8 Linear-layer kernels: ZVD vs ggml"
GGML_LIBS="$(find "$LLAMA/build" -name 'libggml*.a' | sort | tr '\n' ' ')"
g++ -std=c++20 -O3 -march=native -fopenmp \
    -I "$ZVD_DIR" -I "$LLAMA/ggml/include" \
    "$BENCH_DIR/zvd_kernel_vs_ggml.cpp" \
    -Wl,--start-group $GGML_LIBS -Wl,--end-group -lpthread -lm -ldl \
    -o "$WORK/zvd_kernel_vs_ggml" 2> "$RES/kernel_build.log"
KT="1"; [ "$THREADS" -gt 1 ] && KT="1,$THREADS"
KARGS=(--zvd "$F16" --threads "$KT" --tg-reps 5 --pp 512 --pp-reps 2 --json "$RES/kernels.jsonl")
for t in Q8_0 Q4_K_M Q2_K IQ2_XXS; do KARGS+=(--ggml "$t=$WORK/models/$MNAME-$t.gguf"); done
# exit code 3 = the ZVD kernel gave a wrong result; keep going so the summary still gets written
"$WORK/zvd_kernel_vs_ggml" "${KARGS[@]}" 2>&1 | tee "$RES/kernels.log" || \
  echo "WARNING: ZVD kernel check failed (see kernels.log); speed is reported but its result is wrong"

# ---------------------------------------------------------------------------
log "8/8 Summary"
python3 "$BENCH_DIR/summarize.py" --results "$RES" --llama-dir "$LLAMA" --out "$RES/RESULTS.md"
cat "$RES/RESULTS.md"
if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then cat "$RES/RESULTS.md" >> "$GITHUB_STEP_SUMMARY"; fi
